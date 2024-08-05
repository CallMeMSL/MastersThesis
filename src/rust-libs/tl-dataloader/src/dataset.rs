use intmap::IntMap;
use kdam::{tqdm, TqdmParallelIterator};
use ndarray::{Array2, Axis};
use ndarray_npy::ReadNpyExt;
use polars::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use tch::Tensor;

use crate::{ArrayIndexTestIdPair, IndexTestPairs, TlDataloaderError};
use crate::slicer::{deterministic_slice, random_slice};

#[derive(Debug)]
pub struct SampleInformation {
    pub user: u64,
    pub test: u32,
}

pub enum HandleShortSequenceStrategy {
    PadZero,
    Drop,
}

pub struct TlDataset {
    partitioned_df: IntMap<IndexTestPairs>,
    index_sample_map: Vec<SampleInformation>,
    sequence_len: i64,
    num_features: usize,
    tensors: Vec<Tensor>,
    is_fit: bool,
    use_random_slice: bool,
}

// https://discuss.pytorch.org/t/is-inference-thread-safe/88583
// we only read from tensors and create views, so it should be safe
unsafe impl Sync for TlDataset {}

impl TlDataset {
    pub fn from_parquet(
        path: impl AsRef<std::path::Path>,
        return_sequence_len: impl Into<i64>,
        num_features: usize,
        is_fit: bool,
        use_random_slice: bool,
        handle_short_sequence_strategy: HandleShortSequenceStrategy,
    ) -> Result<Self, TlDataloaderError> {
        let sequence_len = return_sequence_len.into();

        let df = LazyFrame::scan_parquet(path, Default::default())?
            .filter(
                col("sequence_len").gt_eq(match handle_short_sequence_strategy {
                    HandleShortSequenceStrategy::Drop => sequence_len,
                    HandleShortSequenceStrategy::PadZero => 0,
                }),
            )
            .select(&[col("user"), col("test"), col("features")])
            .with_row_count("index", None)
            .collect()?;
        let mut partitioned_df = IntMap::with_capacity(df.column("user")?.unique()?.len());
        for user_df in df
            .drop("features")?
            .partition_by(["user"], true)?
            .into_iter()
        {
            let uid = user_df.column("user")?.u32()?.get(0).unwrap().into();
            if is_fit && user_df.height() < 2 {
                return Err(TlDataloaderError::InsufficientDataError(uid));
            }
            let mut entries = Vec::with_capacity(user_df.height());
            for i in 0..user_df.height() {
                entries.insert(
                    i,
                    ArrayIndexTestIdPair {
                        test: user_df.column("test")?.u32()?.get(i).unwrap(),
                        index: user_df.column("index")?.u32()?.get(i).unwrap() as usize,
                    },
                );
            }
            partitioned_df.insert(uid, IndexTestPairs { entries });
        }
        let columns = df.columns(["features", "user", "test"])?;
        let [entries, u_ids, test_ids] = columns.as_slice() else {
            return Err(TlDataloaderError::ColExtractError(
                "Error extracting Polars columns".to_string(),
            ));
        };
        let u_ids = u_ids.u32()?.into_iter();
        let test_ids = test_ids.u32()?.into_iter();
        let index_sample_map: Vec<SampleInformation> = u_ids
            .zip(test_ids)
            .filter_map(|(user, test)| {
                Some(SampleInformation {
                    user: user? as u64,
                    test: test?,
                })
            })
            .collect();

        if index_sample_map.len() != df.height() {
            return Err(TlDataloaderError::RowExtractError(
                "Some samples where invalid when extracting Dataframe information".to_string(),
            ));
        }

        let tensors = entries
            .binary()?
            .into_iter()
            .collect::<Vec<_>>() // cant par iter over series
            .into_par_iter()
            .tqdm_with_bar(tqdm!(desc = "Loading tensors"))
            .map(|entry| {
                let blob = entry.unwrap();
                let fortran_array = Array2::<f32>::read_npy(blob)?;
                // convert memory layout
                let mut array = Array2::<f32>::from_shape_vec(
                    fortran_array.raw_dim(),
                    fortran_array.into_iter().collect(),
                )?;
                if (array.shape()[0] as i64) < sequence_len {
                    let pad_len = sequence_len as usize - array.shape()[0];
                    array.append(Axis(0), Array2::zeros((pad_len, num_features)).view())?;
                };
                Ok(Tensor::try_from(array)?)
            })
            .collect::<Result<Vec<_>, TlDataloaderError>>()?;


        Ok(TlDataset {
            partitioned_df,
            index_sample_map,
            sequence_len,
            tensors,
            num_features,
            is_fit,
            use_random_slice,
        })
    }

    pub fn get_len(&self) -> usize {
        self.index_sample_map.len()
    }


    pub fn get_item(&self, index: usize, rng: &mut ChaCha8Rng) -> TlDataloaderResult {
        if self.is_fit {
            self.get_item_fit(index, rng)
        } else {
            self.get_item_test(index, rng)
        }
    }


    fn get_item_fit(&self, anchor_index: usize, rng: &mut ChaCha8Rng) -> TlDataloaderResult {
        let (positive_index, negative_index) = self.get_positive_negative_indices(anchor_index, rng);
        let (anchor, positive, negative) = if self.use_random_slice {
            (random_slice(&self.tensors[anchor_index], self.sequence_len, rng)?,
             random_slice(&self.tensors[positive_index], self.sequence_len, rng)?,
             random_slice(&self.tensors[negative_index], self.sequence_len, rng)?)
        } else {
            (deterministic_slice(&self.tensors[anchor_index], self.sequence_len)?,
             deterministic_slice(&self.tensors[positive_index], self.sequence_len)?,
             deterministic_slice(&self.tensors[negative_index], self.sequence_len)?)
        };


        Ok(TlTensors::Fit {
            anchor,
            positive,
            negative,
        })
    }

    fn get_positive_negative_indices(&self, anchor_index: usize, rng: &mut ChaCha8Rng) -> (usize, usize) {
        let anchor_sample = &self.index_sample_map[anchor_index];
        let anchor_user = anchor_sample.user;
        let anchor_test = anchor_sample.test;

        let positive_index = self
            .partitioned_df
            .get(anchor_user)
            .unwrap()
            .get_random_index_for_different_test(anchor_test, rng);

        let mut negative_index_user = rng.gen_range(0..self.index_sample_map.len());
        while self.index_sample_map[negative_index_user].user == anchor_user {
            negative_index_user = rng.gen_range(0..self.index_sample_map.len());
        }
        let negative_index = self
            .partitioned_df
            .get(self.index_sample_map[negative_index_user].user)
            .unwrap()
            .get_random_index(rng);
        (positive_index, negative_index)
    }

    fn get_item_test(&self, index: usize, rng: &mut ChaCha8Rng) -> TlDataloaderResult {
        Ok(TlTensors::Test(
            if self.use_random_slice {
                random_slice(&self.tensors[index], self.sequence_len, rng)?
            } else {
                deterministic_slice(&self.tensors[index], self.sequence_len)?
            },
        ))
    }

    pub fn get_is_fit(&self) -> bool {
        self.is_fit
    }

    pub fn get_use_random_slice(&self) -> bool {
        self.use_random_slice
    }

    pub fn get_sequence_len(&self) -> i64 {
        self.sequence_len
    }

    pub fn get_num_features(&self) -> usize {
        self.num_features
    }
}

pub type TlDataloaderResult = Result<TlTensors, TlDataloaderError>;

pub enum TlTensors {
    Fit {
        anchor: Tensor,
        positive: Tensor,
        negative: Tensor,
    },
    Test(Tensor),
}

#[cfg(test)]
mod tests {
    use rand_chacha::rand_core::SeedableRng;
    use crate::{get_dataset, get_ds_path};

    use super::*;

    #[test]
    fn test_init() {
        let ds = get_dataset().unwrap();
        let _tensors = &ds.tensors;
    }

    #[test]
    fn test_get_fit() {
        let ds = get_dataset().unwrap();
        let mut rng = &mut ChaCha8Rng::from_entropy();
        let res = ds.get_item_fit(0, &mut rng).unwrap();
        assert!(matches!(res, TlTensors::Fit { .. }));
        let res = ds.get_item_test(1, &mut rng).unwrap();
        assert!(matches!(res, TlTensors::Test { .. }));
    }

    #[test]
    fn pad_short_sequence() {
        let df_path = get_ds_path();
        let seq_len = 800;
        let mut rng = &mut ChaCha8Rng::from_entropy();
        let ds = TlDataset::from_parquet(
            df_path,
            seq_len,
            5,
            true,
            false,
            HandleShortSequenceStrategy::PadZero,
        )
            .unwrap();
        for i in 0..ds.get_len() {
            let res = ds.get_item_fit(i, &mut rng).unwrap();
            if let TlTensors::Fit {
                anchor,
                positive,
                negative,
            } = res
            {
                assert_eq!(seq_len, anchor.size()[0]);
                assert_eq!(seq_len, positive.size()[0]);
                assert_eq!(seq_len, negative.size()[0]);
            }
        }
    }

    #[test]
    fn drop_short_sequence() {
        let df_path = get_ds_path();
        let seq_len = 30;
        let mut rng = &mut ChaCha8Rng::from_entropy();
        let ds = TlDataset::from_parquet(
            df_path,
            seq_len,
            5,
            true,
            false,
            HandleShortSequenceStrategy::Drop,
        )
            .unwrap();
        for i in 0..ds.get_len() {
            let res = ds.get_item_fit(i, &mut rng).unwrap();
            if let TlTensors::Fit {
                anchor,
                positive,
                negative,
            } = res
            {
                assert!(seq_len <= anchor.size()[0]);
                assert!(seq_len <= positive.size()[0]);
                assert!(seq_len <= negative.size()[0]);
            }
        }
    }
}
