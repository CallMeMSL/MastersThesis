use crate::TripletLossPreprocessingError;
use polars::prelude::*;
use std::fs::OpenOptions;
use std::path::Path;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_by_user_ratio() {
        let train_ratio = 0.6;
        let val_ratio = 0.2;
        let sample_seed = Some(42);
        let lf =
            LazyFrame::scan_parquet("../../../test_res/ut.parquet", Default::default()).unwrap();
        let lf_items_count = lf.clone().collect().unwrap().height();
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
}
