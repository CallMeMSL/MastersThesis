use std::path::Path;

use pyo3::conversion::FromPyObjectBound;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use tl_preprocessing::preprocessing::transform_function::{one_keycode_with_three_key_timings, one_keycode_with_two_key_timings};
use tl_preprocessing::{
    run_preprocessing_pipline as run_preprocessing_pipeline_rust, DataFrame,
    DatasetProperties as RustDatasetProperties, PolarsResult, PreprocessingProperties,
    SplitStrategy,
};

use crate::RustBindingError;

fn get_extract_checked<'py, T>(kwargs: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObjectBound<'a, 'py>,
{
    kwargs
        .get_item(key)?
        .ok_or(RustBindingError::new_err(format!(
            "'{}' not given in kwargs",
            key
        )))?
        .extract()
}

fn extract_dataset_props(
    variant: &str,
    kwargs: &Bound<PyDict>,
) -> PyResult<RustDatasetProperties<String, String>> {
    match variant {
        v @ "ExtractedZipFolder" | v @ "ZipFile" | v @ "RemoteUrl" => match v {
            "ExtractedZipFolder" => {
                let extracted_source = get_extract_checked(kwargs, "extracted_source")?;
                Ok(RustDatasetProperties::ExtractedZipFolder { extracted_source })
            }
            "ZipFile" => {
                let source = get_extract_checked(kwargs, "source")?;
                let extract_location = get_extract_checked(kwargs, "extract_location")?;
                Ok(RustDatasetProperties::ZipFile {
                    source,
                    extract_location,
                })
            }
            "RemoteUrl" => {
                let url_source = get_extract_checked(kwargs, "url_source")?;
                let download_location = get_extract_checked(kwargs, "download_location")?;
                let extract_location = get_extract_checked(kwargs, "extract_location")?;
                Ok(RustDatasetProperties::RemoteUrl {
                    url_source,
                    download_location,
                    extract_location,
                })
            }
            _ => Err(RustBindingError::new_err(format!(
                "Dataset Variant recognized, but not handled: '{v}'"
            ))),
        },
        "DataFrameSource" => Ok(RustDatasetProperties::DataFrameSource {}),
        v => Err(RustBindingError::new_err(format!(
            "Invalid Dataset Property Variant: '{v}'"
        ))),
    }
}

#[allow(clippy::type_complexity)]
fn extract_preprocessing_props<P>(
    transform_fn: &str,
    processed_dataset_path: P,
    train_path: P,
    val_path: P,
    test_path: P,
) -> PyResult<PreprocessingProperties<fn(DataFrame) -> PolarsResult<DataFrame>, String>>
where
    P: AsRef<Path> + Into<String>,
{
    let transform_fn = match transform_fn {
        "one_keycode_with_two_key_timings" => one_keycode_with_two_key_timings,
        "one_keycode_with_three_key_timings" => one_keycode_with_three_key_timings,
        f => {
            return Err(RustBindingError::new_err(format!(
                "Unknown transform function: '{f}'"
            )))
        }
    };
    let processed_dataset_path = processed_dataset_path.into();
    let train_path = train_path.into();
    let val_path = val_path.into();
    let test_path = test_path.into();
    Ok(PreprocessingProperties {
        transform_fn,
        processed_dataset_path,
        train_path,
        val_path,
        test_path,
    })
}

fn extract_split_props(variant: &str, kwargs: &Bound<PyDict>) -> PyResult<SplitStrategy> {
    match variant {
        "ByUser" => {
            let train_ratio = get_extract_checked(kwargs, "train_ratio")?;
            let val_ratio = get_extract_checked(kwargs, "val_ratio")?;
            let sample_seed = get_extract_checked(kwargs, "sample_seed").ok();
            Ok(SplitStrategy::ByUser {
                train_ratio,
                val_ratio,
                sample_seed,
            })
        },
        "ByEnrollmentSession" => {
            let train_ratio = get_extract_checked(kwargs, "train_ratio")?;
            let val_ratio = get_extract_checked(kwargs, "val_ratio")?;
            let sample_seed = get_extract_checked(kwargs, "sample_seed").ok();
            Ok(SplitStrategy::ByEnrollmentSession {
                train_ratio,
                val_ratio,
                sample_seed,
            })
        },
        "TypeNet" => {
            let train_min_seq_len = get_extract_checked(kwargs, "train_min_seq_len")?;
            let train_users = get_extract_checked(kwargs, "train_users")?;
            let num_fitting_inputs_for_train = get_extract_checked(kwargs, "num_fitting_inputs_for_train")?;
            let val_enrollment_samples = get_extract_checked(kwargs, "val_enrollment_samples")?;
            let sample_seed = get_extract_checked(kwargs, "sample_seed").ok();
            Ok(SplitStrategy::TypeNet {
                train_min_seq_len,
                train_users,
                num_fitting_inputs_for_train,
                val_enrollment_samples,
                sample_seed,
            })
        },
        _ => Err(RustBindingError::new_err(format!(
            "Invalid Split Property Variant: '{variant}'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction(signature = (dataset_variant, split_variant, transform_fn, processed_dataset_path, train_path, val_path, test_path, **kwargs))]
/// Run the preprocessing pipeline
/// params:
/// dataset_variant: str (required) either "ExtractedZipFolder", "ZipFile", "RemoteUrl" or "DataFrameSource"
/// - extracted_source: str (required if dataset_variant is "ExtractedZipFolder")
/// - source: str (required if dataset_variant is "ZipFile")
/// - extract_location: str (required if dataset_variant is "ZipFile" or "RemoteUrl")
/// - url_source: str (required if dataset_variant is "RemoteUrl")
/// - download_location: str (required if dataset_variant is "RemoteUrl")
/// split_variant: str (required) either "ByUser", "ByEnrollmentSession" or "TypeNet"
/// - train_min_seq_len: i64 (required if split_variant is "TypeNet")
/// - train_users: i64 (required if split_variant is "TypeNet")
/// - num_fitting_inputs_for_train: i64 (required if split_variant is "TypeNet")
/// - val_enrollment_samples: i64 (required if split_variant is "TypeNet")
/// - train_ratio: f64 (required if split_variant is "ByUser" or "ByEnrollmentSession")
/// - val_ratio: f64 (required if split_variant is "ByUser" or "ByEnrollmentSession")
/// - sample_seed: Option<u64> (optional if split_variant is "ByUser" or "ByEnrollmentSession")
/// transform_fn: str (required) either "one_keycode_with_two_key_timings" or "one_keycode_with_three_key_timings"
/// processed_dataset_path: str (required)
/// train_path: str (required)
/// val_path: str (required)
/// test_path: str (required)
///
/// Provide these values as kwargs
pub fn run_preprocessing_pipeline(
    dataset_variant: &str,
    split_variant: &str,
    transform_fn: &str,
    processed_dataset_path: &str,
    train_path: &str,
    val_path: &str,
    test_path: &str,
    kwargs: Option<&Bound<PyDict>>,
) -> PyResult<()> {
    let kwargs = kwargs.ok_or(RustBindingError::new_err("kwargs not given"))?;
    let dataset_props = extract_dataset_props(dataset_variant, kwargs)?;
    let preprocessing_props = extract_preprocessing_props(
        transform_fn,
        processed_dataset_path,
        train_path,
        val_path,
        test_path,
    )?;
    let split_props = extract_split_props(split_variant, kwargs)?;
    run_preprocessing_pipeline_rust(dataset_props, preprocessing_props, split_props)
        .map_err(|e| RustBindingError::new_err(format!("Error running preprocessing: {e}")))?;
    Ok(())
}
