use polars::prelude::PolarsError;
use rand::Rng;
use rand::rngs::ThreadRng;
use rand::seq::SliceRandom;

#[cfg(test)]
use crate::core::dataset::AaltoDataset;

pub mod dataset;
mod slicer;
pub(crate) mod dataloader;

#[derive(thiserror::Error, Debug)]
pub enum AaltoError {
    #[error("Polars error: {0}")]
    PolarsError(#[from] PolarsError),
    #[error("Python Error: {0}")]
    PyErr(String),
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
    pub fn get_random_index(&self, rng: &mut ThreadRng) -> usize {
        self.entries.choose(rng).unwrap().index
    }

    /// for positive search
    #[inline]
    pub fn get_random_index_for_different_test(&self, reference_test: u32, rng: &mut ThreadRng) -> usize {
        let mut index = rng.gen_range(0..self.entries.len());
        while self.entries[index].test == reference_test {
            index = rng.gen_range(0..self.entries.len());
        }
        self.entries[index].index
    }
}

#[cfg(test)]
fn get_dataset() -> Result<AaltoDataset, AaltoError> {
    AaltoDataset::from_parquet("../../test_res/ci_aalto.pq", 30, 5, true, true)
}