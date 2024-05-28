use tl_preprocessing::{
    preprocessing, run_preprocessing_pipline, DatasetProperties, PreprocessingProperties,
    SplitStrategy,
};

fn main() {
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
    let split = SplitStrategy::ByEnrollmentSession {
        train_ratio: 0.66,
        val_ratio: 0.13,
        sample_seed: None,
    };
    run_preprocessing_pipline(ds, processing, split).unwrap();
}
