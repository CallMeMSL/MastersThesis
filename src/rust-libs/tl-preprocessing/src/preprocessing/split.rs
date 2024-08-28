use std::fs::OpenOptions;
use std::path::Path;

use polars::prelude::*;

use crate::TripletLossPreprocessingError;

pub struct SplitDataset {
    pub train: LazyFrame,
    pub val: LazyFrame,
    pub test: LazyFrame,
}

pub type SplitFunction =
    Box<dyn Fn(LazyFrame) -> Result<SplitDataset, TripletLossPreprocessingError>>;

pub fn split_dataset<P>(
    source_file: P,
    train_file: P,
    val_file: P,
    test_file: P,
    split_fn: SplitFunction,
) -> Result<(), TripletLossPreprocessingError>
where
    P: AsRef<Path>,
{
    println!("splitting dataset");
    let lf = LazyFrame::scan_parquet(source_file, Default::default())?;
    let SplitDataset { train, val, test } = split_fn(lf)?;
    let it = [(train_file, train), (val_file, val), (test_file, test)];
    for (target_path, lf) in it.into_iter() {
        let mut df = lf.collect()?;
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(target_path)?;
        ParquetWriter::new(&mut file).finish(&mut df)?;
    }
    println!("splitting done");
    Ok(())
}

pub fn split_by_user_ratio(
    train_ratio: f32,
    val_ratio: f32,
    sample_seed: Option<u64>,
) -> Result<SplitFunction, TripletLossPreprocessingError> {
    if train_ratio + val_ratio > 1.0 {
        return Err(TripletLossPreprocessingError::SplitError(
            "Ratios can't add up to more than 1".into(),
        ));
    }
    let val_ratio = val_ratio / (1.0 - train_ratio);
    Ok(Box::new(move |lf: LazyFrame| {
        let lf = lf.collect()?.lazy(); // we need all the data in memory anyway
        let unique_users = lf
            .clone()
            .select(&[col("user")])
            .unique_stable(None, Default::default())
            .collect()?;

        let train_ratio = Series::new("train_ratio", [train_ratio]);
        let train_users = unique_users
            .sample_frac(&train_ratio, false, false, sample_seed)?
            .lazy();

        let val_test_users =
            unique_users
                .lazy()
                .anti_join(train_users.clone(), col("user"), col("user"));

        let val_ratio = Series::new("val_ratio", [val_ratio]);
        let val_users = val_test_users
            .clone()
            .collect()?
            .sample_frac(&val_ratio, false, false, sample_seed)?
            .lazy();

        let test_users = val_test_users.anti_join(val_users.clone(), col("user"), col("user"));

        let train = train_users.left_join(lf.clone(), col("user"), col("user"));
        let val = val_users
            .lazy()
            .left_join(lf.clone(), col("user"), col("user"));
        let test = test_users.lazy().left_join(lf, col("user"), col("user"));

        Ok::<SplitDataset, TripletLossPreprocessingError>(SplitDataset { train, val, test })
    }))
}

pub fn type_net_split(
    train_min_seq_len: u32,
    train_users: u32,
    num_fitting_inputs_for_train: u32,
    val_enrollment_samples: u32,
    sample_seed: Option<u64>,
) -> Result<SplitFunction, TripletLossPreprocessingError> {
    Ok(Box::new(move |lf: LazyFrame| {
        let df = lf.clone();
        let train_users = lf
            .clone()
            .group_by([col("user")])
            .agg([col("sequence_len")
                .gt_eq(lit(train_min_seq_len))
                .sum()
                .gt_eq(lit(num_fitting_inputs_for_train))
                .alias("candidate")])
            .filter(col("candidate"))
            .select([col("user")])
            .collect()?
            .sample_n(&Series::new("num", [train_users]), false, true, sample_seed)?
            .lazy();

        let val_test_users = df
            .clone()
            .select(&[col("user")])
            .unique_stable(None, Default::default())
            .anti_join(train_users.clone(), col("user"), col("user"))
            .collect()?;

        let val_test_enrollments = df
            .clone()
            .select(&[col("user"), col("test")])
            .lazy()
            .anti_join(val_test_users.lazy(), col("user"), col("user"))
            .collect()?;

        let val_take = Series::new("num", [val_enrollment_samples]);
        let mut val_data = Vec::new();
        let mut test_data = Vec::new();
        for df in val_test_enrollments.partition_by(&["user"], true)? {
            let val_sample = df.sample_n(&val_take, false, true, sample_seed)?.lazy();
            let test_sample = df
                .clone()
                .lazy()
                .anti_join(val_sample.clone(), col("test"), col("test"));
            test_data.push(test_sample);
            val_data.push(val_sample);
        }
        let val = concat(val_data, Default::default())?;
        let test = concat(test_data, Default::default())?;

        let train = train_users.left_join(df.clone(), col("user"), col("user"));
        let val = val.left_join(df.clone(), col("user"), col("user"));
        let test = test.left_join(df.clone(), col("user"), col("user"));

        Ok::<SplitDataset, TripletLossPreprocessingError>(SplitDataset { train, val, test })
    }))
}

pub fn split_by_enrollment_session(
    train_ratio: f32,
    val_ratio: f32,
    sample_seed: Option<u64>,
) -> Result<SplitFunction, TripletLossPreprocessingError> {
    if train_ratio + val_ratio > 1.0 {
        return Err(TripletLossPreprocessingError::SplitError(
            "Ratios can't add up to more than 1".into(),
        ));
    }
    let val_remaining_ratio = val_ratio / (1.0 - train_ratio);
    let test_ratio = 1.0 - train_ratio - val_ratio;
    let test_remaining_ratio = test_ratio / (1.0 - train_ratio);
    let sample_frac = sample_seed.map(|s| (s, Series::new("sample_frac", [1.0])));
    Ok(Box::new(move |lf: LazyFrame| {
        let mut df = lf.collect()?;
        if let Some((seed, series)) = &sample_frac {
            df = df.sample_frac(series, false, true, Some(*seed))?
        }
        let mut train_data = Vec::with_capacity((df.height() as f32 * train_ratio).ceil() as usize);
        let mut val_data = Vec::with_capacity((df.height() as f32 * val_ratio).ceil() as usize);
        let mut test_data = Vec::with_capacity((df.height() as f32 * test_ratio).ceil() as usize);
        for user_df in df.partition_by(["user"], true)?.into_iter() {
            let val_train = user_df.tail(Some(
                (user_df.height() as f32 * (1.0 - train_ratio)).floor() as usize,
            ));
            let train_chunk =
                user_df.head(Some((user_df.height() as f32 * train_ratio).ceil() as usize));
            let val_chunk = val_train.head(Some(
                (val_train.height() as f32 * val_remaining_ratio).ceil() as usize,
            ));
            let test_chunk = val_train.tail(Some(
                (val_train.height() as f32 * test_remaining_ratio).floor() as usize,
            ));
            train_data.push(train_chunk.lazy());
            val_data.push(val_chunk.lazy());
            test_data.push(test_chunk.lazy());
        }

        let train = concat(train_data, Default::default())?;
        let val = concat(val_data, Default::default())?;
        let test = concat(test_data, Default::default())?;

        Ok::<SplitDataset, TripletLossPreprocessingError>(SplitDataset { train, val, test })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_by_user_ratio() {
        let train_ratio = 0.6;
        let val_ratio = 0.2;
        let sample_seed = Some(42);
        let lf =
            LazyFrame::scan_parquet("../tl-dataloader/test_res/ut.parquet", Default::default())
                .unwrap();
        let split_fn = split_by_user_ratio(train_ratio, val_ratio, sample_seed).unwrap();
        let SplitDataset { train, val, test } = split_fn(lf).unwrap();
        let train = train
            .select(&[col("user")])
            .unique(None, Default::default())
            .collect()
            .unwrap();
        let val = val
            .select(&[col("user")])
            .unique(None, Default::default())
            .collect()
            .unwrap();
        let test = test
            .select(&[col("user")])
            .unique(None, Default::default())
            .collect()
            .unwrap();
        let train_count = train.height();
        let val_count = val.height();
        let test_count = test.height();
        assert_eq!(train_count, val_count + test_count);
    }

    fn check_not_in(df: DataFrame, l: u32) {
        df.lazy()
            .with_column(lit(l).is_in(col("test")).alias("a"))
            .select(&[col("a")])
            .collect()
            .unwrap()
            .column("a")
            .unwrap()
            .bool()
            .unwrap()
            .for_each(|b| assert!(!b.unwrap()));
    }

    #[test]
    fn test_split_by_enrollment_session() {
        let train_ratio = 0.66;
        let val_ratio = 0.18;
        let sample_seed = Some(42);
        let lf =
            LazyFrame::scan_parquet("../tl-dataloader/test_res/ut.parquet", Default::default())
                .unwrap();
        let split_fn = split_by_enrollment_session(train_ratio, val_ratio, sample_seed).unwrap();
        let SplitDataset { train, val, test } = split_fn(lf).unwrap();
        let train = train.collect().unwrap();
        let val = val.collect().unwrap();
        let test = test.collect().unwrap();
        for value in train.column("test").unwrap().u32().unwrap() {
            let value = value.unwrap();
            check_not_in(val.clone(), value);
            check_not_in(test.clone(), value);
        }
        for value in val.column("test").unwrap().u32().unwrap() {
            let value = value.unwrap();
            check_not_in(train.clone(), value);
            check_not_in(test.clone(), value);
        }
        for value in test.column("test").unwrap().u32().unwrap() {
            let value = value.unwrap();
            check_not_in(train.clone(), value);
            check_not_in(val.clone(), value);
        }
    }
}
