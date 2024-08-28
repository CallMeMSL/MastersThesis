use std::path::Path;

use polars::prelude::PolarsError;
use reqwest::IntoUrl;

use crate::preprocessing::split::split_dataset;
use crate::preprocessing::{file_op, preprocess_dataset, split};

pub use polars::prelude::{DataFrame, PolarsResult};

pub mod preprocessing;

pub type TLPError = TripletLossPreprocessingError;

#[derive(thiserror::Error, Debug)]
pub enum TripletLossPreprocessingError {
    #[error("Polars error: {0}")]
    PolarsError(#[from] PolarsError),
    #[error("Row Error: {0}")]
    RowExtractError(String),
    #[error("Col Error: {0}")]
    ColExtractError(String),
    #[error("IO Error: {0}")]
    IOError(#[from] std::io::Error),
    #[error("Error downloading dataset")]
    DownloadDatasetError(#[from] reqwest::Error),
    #[error("Error extracting zip")]
    ZipExtractionError(#[from] zip::result::ZipError),
    #[error("Error finding suitable files for processing")]
    FindingFilesError,
    #[error("Error reading csv: {0}")]
    CsvError(String),
    #[error("Split Error: {0}")]
    SplitError(String),
    #[error("Error parsing int: {0}")]
    ParseIntError(#[from] std::num::ParseIntError),
}

pub enum DatasetProperties<P, U>
where
    P: AsRef<Path>,
    U: IntoUrl,
{
    ExtractedZipFolder {
        extracted_source: P,
    },
    ZipFile {
        source: P,
        extract_location: P,
    },
    RemoteUrl {
        url_source: U,
        download_location: P,
        extract_location: P,
    },
    DataFrameSource,
}

pub struct PreprocessingProperties<F, P>
where
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync,
    P: AsRef<Path>,
{
    pub transform_fn: F,
    pub processed_dataset_path: P,
    pub train_path: P,
    pub val_path: P,
    pub test_path: P,
}

pub enum SplitStrategy {
    ByUser {
        train_ratio: f32,
        val_ratio: f32,
        sample_seed: Option<u64>,
    },
    ByEnrollmentSession {
        train_ratio: f32,
        val_ratio: f32,
        sample_seed: Option<u64>,
    },
    TypeNet {
        train_min_seq_len: u32,
        train_users: u32,
        num_fitting_inputs_for_train: u32,
        val_enrollment_samples: u32,
        sample_seed: Option<u64>,
    },
}

pub fn run_preprocessing_pipline<P, U, F>(
    dataset_properties: DatasetProperties<P, U>,
    preprocessing_properties: PreprocessingProperties<F, P>,
    split_strategy: SplitStrategy,
) -> Result<(), TLPError>
where
    P: AsRef<Path>,
    U: IntoUrl,
    F: 'static + Fn(DataFrame) -> PolarsResult<DataFrame> + Send + Sync,
{
    let extracted_zip_source_path = match dataset_properties {
        DatasetProperties::ExtractedZipFolder {
            extracted_source: source,
        } => Some(source.as_ref().to_path_buf()),
        DatasetProperties::ZipFile {
            source,
            extract_location,
        } => {
            file_op::extract_zip(source, &extract_location)?;
            Some(extract_location.as_ref().to_path_buf())
        }
        DatasetProperties::RemoteUrl {
            url_source: source,
            download_location,
            extract_location,
        } => {
            file_op::download_zip(source, &download_location)?;
            file_op::extract_zip(download_location, &extract_location)?;
            Some(extract_location.as_ref().to_path_buf())
        }
        DatasetProperties::DataFrameSource => None,
    };

    let PreprocessingProperties {
        transform_fn,
        processed_dataset_path,
        train_path,
        val_path,
        test_path,
    } = preprocessing_properties;

    if let Some(p) = extracted_zip_source_path {
        preprocess_dataset(
            &p,
            &processed_dataset_path.as_ref().to_path_buf(),
            transform_fn,
        )?;
    }

    let split_fn = match split_strategy {
        SplitStrategy::ByUser {
            train_ratio,
            val_ratio,
            sample_seed,
        } => split::split_by_user_ratio(train_ratio, val_ratio, sample_seed)?,
        SplitStrategy::ByEnrollmentSession {
            train_ratio,
            val_ratio,
            sample_seed,
        } => split::split_by_enrollment_session(train_ratio, val_ratio, sample_seed)?,
        SplitStrategy::TypeNet {
            train_min_seq_len,
            train_users,
            num_fitting_inputs_for_train,
            val_enrollment_samples,
            sample_seed,
        } => split::type_net_split(
            train_min_seq_len,
            train_users,
            num_fitting_inputs_for_train,
            val_enrollment_samples,
            sample_seed,
        )?,
    };
    split_dataset(
        &processed_dataset_path,
        &train_path,
        &val_path,
        &test_path,
        split_fn,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn test_pipeline() {
        let ds = DatasetProperties::RemoteUrl {
            url_source: "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip",
            download_location: ".data/Keystrokes.zip",
            extract_location: ".data",
        };
        let processing = PreprocessingProperties {
            transform_fn: preprocessing::transform_function::one_keycode_with_two_key_timings,
            processed_dataset_path: ".data/all.parquet",
            train_path: ".data/train.parquet",
            val_path: ".data/val.parquet",
            test_path: ".data/test.parquet",
        };
        let split = SplitStrategy::ByUser {
            train_ratio: 0.8,
            val_ratio: 0.1,
            sample_seed: None,
        };
        run_preprocessing_pipline(ds, processing, split).unwrap();
    }
}
