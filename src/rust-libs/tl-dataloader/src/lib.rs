use std::sync::PoisonError;

use polars::prelude::PolarsError;
use rand::Rng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

#[cfg(test)]
use crate::dataset::TlDataset;

pub mod dataloader;
pub mod dataset;
mod slicer;

#[derive(thiserror::Error, Debug)]
pub enum TlDataloaderError {
    #[error("Polars error: {0}")]
    PolarsError(#[from] PolarsError),
    #[error("Row Error: {0}")]
    RowExtractError(String),
    #[error("Col Error: {0}")]
    ColExtractError(String),
    #[error("Tch Error: {0}")]
    TchError(#[from] tch::TchError),
    #[error("slice ({0}, {1}) failed on tensor with dimensions {2:?}")]
    SliceError(i64, i64, Vec<i64>),
    #[error("IO Error: {0}")]
    IOError(#[from] std::io::Error),
    #[error("Invalid batch size")]
    InvalidBatchSize,
    #[error("Couldn't read npy data")]
    ReadNpyError(#[from] ndarray_npy::ReadNpyError),
    #[error("Couldn't build array by shape")]
    BuildArrayError(#[from] ndarray::ShapeError),
    #[error("no sufficient data for user {0}")]
    InsufficientDataError(u64),
    #[error("Poison Error")]
    PoisonError,
}

impl<T> From<PoisonError<T>> for TlDataloaderError {
    fn from(_err: PoisonError<T>) -> Self {
        Self::PoisonError
    }
}

pub struct ArrayIndexTestIdPair {
    pub index: usize,
    pub test: u32,
}

pub struct IndexTestPairs {
    pub entries: Vec<ArrayIndexTestIdPair>,
}

impl IndexTestPairs {
    /// for negative search
    #[inline]
    pub fn get_random_index(&self, rng: &mut ChaCha8Rng) -> usize {
        self.entries.choose(rng).unwrap().index
    }

    /// for positive search
    #[inline]
    pub fn get_random_index_for_different_test(
        &self,
        reference_test: u32,
        rng: &mut ChaCha8Rng,
    ) -> usize {
        let mut index = rng.gen_range(0..self.entries.len());
        while self.entries[index].test == reference_test {
            index = rng.gen_range(0..self.entries.len());
        }
        self.entries[index].index
    }
}

#[cfg(test)]
fn get_ds_path() -> String {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    format!("{}/test_res/ut.parquet", manifest_dir)
}

#[cfg(test)]
fn get_dataset() -> Result<TlDataset, TlDataloaderError> {
    use crate::dataset::HandleShortSequenceStrategy;
    TlDataset::from_parquet(
        get_ds_path(),
        30,
        5,
        true,
        true,
        HandleShortSequenceStrategy::Drop,
        None
    )
}
