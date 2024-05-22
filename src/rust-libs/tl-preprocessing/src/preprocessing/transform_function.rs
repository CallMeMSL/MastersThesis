use ndarray::prelude::*;
use ndarray::stack;
use ndarray_npy::WriteNpyExt;
use polars::prelude::*;

fn extract_dataset(df: DataFrame) -> PolarsResult<(u32, u32, u16, Array2<u64>)> {
    let df = df.sort(["PRESS_TIME"], false, false)?;
    let user = df
        .column("PARTICIPANT_ID")?
        .u32()?
        .get(0)
        .ok_or(PolarsError::NoData("User is null".into()))?;
    let test = df
        .column("TEST_SECTION_ID")?
        .u32()?
        .get(0)
        .ok_or(PolarsError::NoData("Test is null".into()))?;
    let sequence_len = df.height() as u16;
    let features = df
        .select(["KEYCODE", "PRESS_TIME", "RELEASE_TIME"])?
        .to_ndarray::<UInt64Type>(Default::default())?
        .t()
        .to_owned();
    Ok((user, test, sequence_len, features))
}

pub fn one_keycode_with_two_key_timings(df: DataFrame) -> PolarsResult<DataFrame> {
    let (user, test, sequence_len, features) = extract_dataset(df)?;
    let start_time = *features.slice(s![1, 0]).into_scalar(); // make number smaller, so that they actually fit into f64
    let timings = features
        .slice(s![1.., ..])
        .mapv(|v| (v - start_time) as f64 / 1000.0); // ms to s
    let keycodes = features.slice(s![0, ..-1]).mapv(|v| v as f64 / 256.0); // normalize keycodes, remove last one

    let a_press = timings.slice(s![0, ..-1]);
    let a_release = timings.slice(s![1, ..-1]);
    let b_press = timings.slice(s![0, 1..]);
    let b_release = timings.slice(s![1, 1..]);

    // https://images.app.goo.gl/T1mL1zZp8TQTkdiL7
    let hl = &a_release - &a_press;
    let il = &b_press - &a_release;
    let pl = &b_press - &a_press;
    let rl = &b_release - &a_release;

    let new_features = stack![Axis(0), keycodes, hl, il, pl, rl]
        .mapv(|v| v as f32)
        .reversed_axes(); // [sequence_len - 1, 5]

    let mut buffer = Vec::new();
    new_features.write_npy(&mut buffer).unwrap();

    DataFrame::new(vec![
        Series::new("user", &[user]),
        Series::new("test", &[test]),
        Series::new("sequence_len", &[sequence_len - 1]),
        Series::new("features", &[buffer]),
    ])
}

// https://github.com/rust-lang/rust-clippy/issues/5808
#[allow(clippy::reversed_empty_ranges)]
pub fn one_keycode_with_three_key_timings(df: DataFrame) -> PolarsResult<DataFrame> {
    let (user, test, sequence_len, features) = extract_dataset(df)?;
    let start_time = *features.slice(s![1, 0]).into_scalar();
    let timings = features
        .slice(s![1.., ..])
        .mapv(|v| (v - start_time) as f64 / 1000.0); // ms to s
    let keycodes = features.slice(s![0, ..-2]).mapv(|v| v as f64 / 256.0); // normalize keycodes, remove last two

    let fst_press = timings.slice(s![0, ..-2]);
    let fst_release = timings.slice(s![1, ..-2]);
    let snd_press = timings.slice(s![0, 1..-1]);
    let snd_release = timings.slice(s![1, 1..-1]);
    let trd_press = timings.slice(s![0, 2..]);
    let trd_release = timings.slice(s![1, 2..]);

    // figure 2 in https://arxiv.org/pdf/2307.11000
    let hl = &fst_release - &fst_press;
    let du_di = &snd_release - &fst_press;
    let ud_di = &snd_press - &fst_release;
    let dd_di = &snd_press - &fst_press;
    let uu_di = &snd_release - &fst_release;
    let du_tri = &trd_release - &fst_press;
    let ud_tri = &trd_press - &fst_release;
    let dd_tri = &trd_press - &fst_press;
    let uu_tri = &trd_release - &fst_release;

    let new_features =
        stack![Axis(0), keycodes, hl, du_di, ud_di, dd_di, uu_di, du_tri, ud_tri, dd_tri, uu_tri]
            .mapv(|v| v as f32)
            .reversed_axes(); // [sequence_len - 2, 10]

    let mut buffer = Vec::new();
    new_features.write_npy(&mut buffer).unwrap();

    DataFrame::new(vec![
        Series::new("user", &[user]),
        Series::new("test", &[test]),
        Series::new("sequence_len", &[sequence_len - 2]),
        Series::new("features", &[buffer]),
    ])
}

#[cfg(test)]
mod tests {
    use crate::preprocessing::transform_function::{one_keycode_with_three_key_timings, one_keycode_with_two_key_timings};
    use ndarray::Array2;
    use ndarray_npy::ReadNpyExt;
    use polars::prelude::*;
    use std::path::PathBuf;

    #[test]
    fn test_preprocess() {
        let sample_file = PathBuf::from(format!(
            "{}/test_res/517906_keystrokes.txt",
            env!("CARGO_MANIFEST_DIR")
        ));
        let df = CsvReader::from_path(sample_file)
            .unwrap()
            .with_separator(b'\t')
            .has_header(true)
            .finish()
            .unwrap()
            .lazy();
        let df = df
            .select([
                col("PARTICIPANT_ID").cast(DataType::UInt32),
                col("TEST_SECTION_ID").cast(DataType::UInt32),
                col("PRESS_TIME").cast(DataType::UInt64),
                col("RELEASE_TIME").cast(DataType::UInt64),
                col("KEYCODE").cast(DataType::UInt32),
            ])
            .collect()
            .unwrap();

        let res_df = one_keycode_with_two_key_timings(df.clone()).unwrap();
        let array_data = res_df
            .column("features")
            .unwrap()
            .binary()
            .unwrap()
            .get(0)
            .unwrap();
        let array = Array2::<f32>::read_npy(array_data).unwrap();
        // file has 688 lines, first one is header and last one is only a b press
        // we have so many keystrokes' bec. we don't group by enrollment session
        assert_eq!(array.shape(), [688 - 2, 5]);


        let res_df = one_keycode_with_three_key_timings(df).unwrap();
        let array_data = res_df
            .column("features")
            .unwrap()
            .binary()
            .unwrap()
            .get(0)
            .unwrap();
        let array = Array2::<f32>::read_npy(array_data).unwrap();
        // one lost to header, 2 to encoding
        assert_eq!(array.shape(), [688 - 3, 10]);
    }
}
