use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use kdam::par_tqdm;
use polars::prelude::*;
use rayon::prelude::*;
use regex::{Captures, Regex};

use crate::preprocessing::file_op::{get_keystroke_file_names, traverse_until_data_found};
use crate::{TLPError, TripletLossPreprocessingError};

pub mod file_op;
pub mod split;
pub mod transform_function;

struct FunctionWrapper<F>(*mut F)
where
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync;

unsafe impl<F> Send for FunctionWrapper<F> where
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync
{
}

unsafe impl<F> Sync for FunctionWrapper<F> where
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync
{
}

pub fn preprocess_dataset<F, P>(
    source_dir: P,
    target_file: P,
    transform_fn: F,
) -> Result<(), TLPError>
where
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync,
    P: AsRef<Path>,
{
    let origin_folder = traverse_until_data_found(&source_dir)?;
    let dir = std::fs::read_dir(origin_folder)?;
    let keystroke_file_names = get_keystroke_file_names(dir).unwrap();

    let result_schema = Arc::new(Schema::from_iter(
        [
            Field::new("user", DataType::UInt32),
            Field::new("test", DataType::UInt32),
            Field::new("sequence_len", DataType::UInt16),
            Field::new("features", DataType::List(Box::from(DataType::Binary))),
        ]
        .into_iter(),
    ));

    // LazyFrame.apply needs a function with a static lifetime.
    // We use unsafe to achieve this with functions that are chosen at runtime
    let tfn = Arc::new(FunctionWrapper(Box::into_raw(Box::new(transform_fn))));

    let lfs = par_tqdm!(
        keystroke_file_names.par_iter(),
        desc = "parse and clean dataset"
    )
    .map(|p| {
        let mut file = OpenOptions::new().read(true).open(p)?;
        let mut buf = vec![];
        file.read_to_end(&mut buf)?;
        let contents = String::from_utf8_lossy(&buf);
        let lf = parse_with_regex(&contents)?;
        let pointer_wrapper = Arc::clone(&tfn);
        let raw_pointer = unsafe { &*pointer_wrapper.0 };
        Ok(lf
            .group_by([col("TEST_SECTION_ID")])
            .apply(raw_pointer, Arc::clone(&result_schema))) // basically a no-op since apply does the same, but necessary for sinking
    })
    .collect::<Result<Vec<LazyFrame>, TripletLossPreprocessingError>>()?;

    println!("Applying preprocessing, this might take a while");
    let start = std::time::Instant::now();

    let mut big_df = concat(lfs, Default::default())?.collect()?;
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(target_file)?;
    ParquetWriter::new(&mut file).finish(&mut big_df)?;

    let end = std::time::Instant::now();
    let duration = end - start;
    println!(
        "Finished preprocessing and writing result to file in {}s.",
        duration.as_secs()
    );

    // we can now drop safely, since the LazyFrame is already collected
    drop(unsafe { Box::from_raw(tfn.0) });

    Ok(())
}

static ENTRY_REGEX: OnceLock<Regex> = OnceLock::new();
static VALIDITY_REGEX: OnceLock<Regex> = OnceLock::new();

pub fn parse_with_regex(string: &str) -> Result<LazyFrame, TLPError> {
    let re_entry = ENTRY_REGEX.get_or_init(|| {
        // https://regex101.com/
        // This regex extracts the relevant columns from the dataset and takes following problems into account:
        // Scientific notation for large, round numbers (in JavaScript style)
        // Unescaped newlines and tabs in the KEYCODE column
        // These problems make the dataset unsuitable for parsing with polars' csv reader
        Regex::new(
            r"(?<PARTICIPANT_ID>[0-9e+-.]+)\t(?<TEST_SECTION_ID>[0-9e+-.]+)\t.+\t.+\t[0-9e+-.]+\t(?<PRESS_TIME>[0-9e+-.]+)\t(?<RELEASE_TIME>[0-9e+-.]+)\t(.*|\n)\t(?<KEYCODE>[0-9]+)\n"
        ).unwrap()
    });

    let re_count = VALIDITY_REGEX.get_or_init(|| Regex::new(r"[0-9]\n[0-9]").unwrap());

    let num_rows = re_count.find_iter(string).count() + 1; // last entry isn't accounted for

    let mut participant_ids: Vec<u32> = Vec::with_capacity(num_rows);
    let mut test_section_ids: Vec<u32> = Vec::with_capacity(num_rows);
    let mut press_times: Vec<u64> = Vec::with_capacity(num_rows);
    let mut release_times: Vec<u64> = Vec::with_capacity(num_rows);
    let mut keycodes: Vec<u32> = Vec::with_capacity(num_rows);
    for cap in re_entry.captures_iter(string) {
        participant_ids.push(regex_cast(cap_to_str(&cap, "PARTICIPANT_ID")?)?.parse()?);
        test_section_ids.push(regex_cast(cap_to_str(&cap, "TEST_SECTION_ID")?)?.parse()?);
        press_times.push(regex_cast(cap_to_str(&cap, "PRESS_TIME")?)?.parse()?);
        release_times.push(regex_cast(cap_to_str(&cap, "RELEASE_TIME")?)?.parse()?);
        keycodes.push(cap_to_str(&cap, "KEYCODE")?.parse()?);
    }

    if participant_ids.len() != num_rows {
        return Err(TripletLossPreprocessingError::RowExtractError(format!(
            "Failed to extract all rows. Expected: {}, got: {}",
            num_rows,
            participant_ids.len()
        )));
    }

    Ok(DataFrame::new(vec![
        Series::new("PARTICIPANT_ID", participant_ids),
        Series::new("TEST_SECTION_ID", test_section_ids),
        Series::new("PRESS_TIME", press_times),
        Series::new("RELEASE_TIME", release_times),
        Series::new("KEYCODE", keycodes),
    ])?
    .lazy())
}

fn cap_to_str<'a>(cap: &'a Captures, group: &str) -> Result<&'a str, TLPError> {
    cap.name(group)
        .map(|m| m.as_str())
        .ok_or(TripletLossPreprocessingError::RowExtractError(format!(
            "Failed to extract {}",
            group
        )))
}

fn regex_cast(cap: &str) -> Result<Cow<str>, TLPError> {
    cast_scientific_notation_to_int(Some(cap)).ok_or(
        TripletLossPreprocessingError::RowExtractError(format!("Failed to cast {}", cap)),
    )
}

pub fn cast_scientific_notation_to_int(input: Option<&str>) -> Option<Cow<str>> {
    if let Some(input) = input {
        if input.contains("e") {
            let op = if input.contains("+") {
                std::ops::Mul::mul
            } else {
                std::ops::Div::div
            };
            let input = input.split("e").collect::<Vec<_>>();
            let mantissa = input[0];
            let exponent = &input[1][1..];
            let mantissa = mantissa.parse::<f64>().unwrap();
            let exponent = exponent.parse::<i32>().unwrap();
            let res = op(mantissa, 10f64.powi(exponent)).round();
            Some(Cow::Owned(format!("{:.0}", res)))
        } else {
            Some(Cow::Borrowed(input))
        }
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cast_scientific_notation_to_int() {
        let str_p = "123e+5";
        let res = cast_scientific_notation_to_int(Some(str_p)).unwrap();
        assert_eq!(res, "12300000");
        let str_n = "123e-1";
        let res = cast_scientific_notation_to_int(Some(str_n)).unwrap();
        assert_eq!(res, "12");
        let str_d = "12.3e+6";
        let res = cast_scientific_notation_to_int(Some(str_d)).unwrap();
        assert_eq!(res, "12300000");
    }
}
