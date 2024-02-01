use intmap::IntMap;
use kdam::{BarExt, tqdm};
use numpy::PyArray2;
use polars::prelude::*;
use pyo3::{intern, PyDowncastError};
use pyo3::prelude::*;
use rand::Rng;
use tch::Tensor;

use crate::core::{AaltoError, ArrayIndexTestIdPair, IndexTestPairs};
use crate::core::slicer::Slicer;

pub struct SampleInformation {
    pub user: u64,
    pub test: u32,
}


pub struct AaltoDataset {
    partitioned_df: IntMap<IndexTestPairs>,
    index_sample_map: Vec<SampleInformation>,
    sequence_len: i64,
    num_features: usize,
    tensors: Vec<Tensor>,
    is_fit: bool,
    use_random_slice: bool,
    slicer: Slicer,
}

// https://discuss.pytorch.org/t/is-inference-thread-safe/88583
// we only read from tensors and create views, so it should be safe
unsafe impl Sync for AaltoDataset {}


const PYTHON_CODE: &str = include_str!("py_code.py");

impl AaltoDataset {
    pub fn from_parquet(path: impl AsRef<std::path::Path>,
                        sequence_len: impl Into<i64>,
                        num_features: usize,
                        is_fit: bool,
                        use_random_slice: bool) -> Result<Self, AaltoError> {
        let sequence_len = sequence_len.into();

        let df = LazyFrame::scan_parquet(path, Default::default())?
            .filter(col("sequence_len").gt_eq(sequence_len))
            .select(&[
                col("user"),
                col("test"),
                col("features")])
            .with_row_count("index", None)
            .collect()?;
        let mut partitioned_df = IntMap::with_capacity(df.column("user")?.unique()?.len());
        for user_df in df.drop("features")?.partition_by(&["user"], true)?.into_iter() {
            let uid = user_df.column("user")?.u32()?.get(0).unwrap().into();
            let mut entries = Vec::with_capacity(user_df.height());
            for i in 0..user_df.height() {
                entries.insert(i, ArrayIndexTestIdPair {
                    test: user_df.column("test")?.u32()?.get(i).unwrap(),
                    index: user_df.column("index")?.u32()?.get(i).unwrap() as usize,
                });
            }
            partitioned_df.insert(uid, IndexTestPairs { entries });
        }
        let columns = df.columns(["features", "user", "test"])?;
        let [entries, u_ids, test_ids] = columns.as_slice() else {
            return Err(AaltoError::ColExtractError("Error extracting Polars columns".to_string()));
        };
        let entries = entries.str()?.into_iter();
        let u_ids = u_ids.u32()?.into_iter();
        let test_ids = test_ids.u32()?.into_iter();
        let index_sample_map: Vec<SampleInformation> = u_ids
            .zip(test_ids)
            .filter_map(|(user, test)| Some(SampleInformation { user: user? as u64, test: test? }))
            .collect();

        if index_sample_map.len() != df.height() {
            return Err(AaltoError::RowExtractError("Some samples where invalid when extracting Dataframe information".to_string()));
        }

        let mut pb = tqdm!(total = df.height() * 2);
        pb.set_description("Loading features");
        let mut arrays = Vec::with_capacity(df.height());
        // this could be done in pure rust, but would require a lot of research.
        // numpy actually serializes the entire Python object, not just the internal C array.
        // extracting the array is a lot easier in Python
        // and we don't care that much about init performance anyway.
        Python::with_gil(|p| {
            let snipped_module = PyModule::from_code(p, PYTHON_CODE, "py_code.py", "py_code")?;
            let hex_string_to_array = snipped_module.getattr(intern!(p, "hex_string_to_array"))?;
            for entry in entries {
                let hex_string = entry.ok_or(AaltoError::RowExtractError("Error extracting Polars value".to_string()))?;
                let py_array = hex_string_to_array.call((hex_string, num_features), None)?.downcast::<PyArray2<f32>>()?;
                let array = py_array.to_owned_array();
                arrays.push(array);
                pb.update(1)?;
            }
            Ok::<(), AaltoError>(())
        })?;
        pb.set_description("Creating tensors");
        let mut tensors = Vec::with_capacity(arrays.len());
        for array in arrays { // loop again without gil, faster than single loop
            let tensor = Tensor::try_from(&array)?;
            tensors.push(tensor);//.to_device(Device::cuda_if_available()));
            pb.update(1)?;
        }
        let slicer = if use_random_slice { Slicer::Random } else { Slicer::Deterministic };

        Ok(AaltoDataset {
            partitioned_df,
            index_sample_map,
            sequence_len,
            tensors,
            num_features,
            is_fit,
            use_random_slice,
            slicer,
        })
    }

    pub fn get_len(&self) -> usize {
        self.index_sample_map.len()
    }

    pub fn get_item(&self, anchor_index: usize) -> AaltoResult {
        if self.is_fit {
            self.get_item_fit(anchor_index)
        } else {
            self.get_item_test(anchor_index)
        }
    }

    fn get_item_fit(&self, anchor_index: usize) -> AaltoResult {
        let (positive_index, negative_index) = self.get_positive_negative_indices(anchor_index);

        let anchor = self.slicer.slice(&self.tensors[anchor_index], self.sequence_len)?;
        let positive = self.slicer.slice(&self.tensors[positive_index], self.sequence_len)?;
        let negative = self.slicer.slice(&self.tensors[negative_index], self.sequence_len)?;

        Ok(AaltoTensors::Fit {
            anchor,
            positive,
            negative,
        })
    }

    fn get_positive_negative_indices(&self, anchor_index: usize) -> (usize, usize) {
        let rng = &mut rand::thread_rng();
        let anchor_sample = &self.index_sample_map[anchor_index];
        let anchor_user = anchor_sample.user;
        let anchor_test = anchor_sample.test;

        let positive_index = self.partitioned_df
            .get(anchor_user).unwrap()
            .get_random_index_for_different_test(anchor_test, rng);

        let mut negative_index_user = rng.gen_range(0..self.index_sample_map.len());
        while self.index_sample_map[negative_index_user].user == anchor_user {
            negative_index_user = rng.gen_range(0..self.index_sample_map.len());
        }
        let negative_index = self.partitioned_df
            .get(self.index_sample_map[negative_index_user].user).unwrap()
            .get_random_index(rng);
        (positive_index, negative_index)
    }

    fn get_item_test(&self, index: usize) -> AaltoResult {
        let x = self.slicer.slice(&self.tensors[index], self.sequence_len)?;
        Ok(AaltoTensors::Test(x))
    }

    pub(crate) fn get_is_fit(&self) -> bool {
        self.is_fit
    }

    pub(crate) fn get_use_random_slice(&self) -> bool {
        self.use_random_slice
    }

    pub(crate) fn get_sequence_len(&self) -> i64 {
        self.sequence_len
    }

    pub(crate) fn get_num_features(&self) -> usize {
        self.num_features
    }
}

pub type AaltoResult = Result<AaltoTensors, AaltoError>;

pub enum AaltoTensors {
    Fit {
        anchor: Tensor,
        positive: Tensor,
        negative: Tensor,
    },
    Test(Tensor),
}


impl From<PyErr> for AaltoError {
    fn from(e: PyErr) -> Self {
        AaltoError::PyErr(e.to_string())
    }
}

impl<'a> From<PyDowncastError<'a>> for AaltoError {
    fn from(e: PyDowncastError) -> Self {
        AaltoError::PyErr(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use crate::core::get_dataset;

    use super::*;

    #[test]
    fn test_init() {
        let df = get_dataset().unwrap();
        let _tensors = &df.tensors;
    }

    #[test]
    fn test_get_fit() {
        let df = get_dataset().unwrap();
        let res = df.get_item_fit(0).unwrap();
        assert!(matches!(res, AaltoTensors::Fit { .. }));
        let res = df.get_item_test(1).unwrap();
        assert!(matches!(res, AaltoTensors::Test { .. }));
    }


    #[test]
    fn test_get_fit_indices() {
        let ds = get_dataset().unwrap();
        for _ in 0..100 { // try this a few times to make sure it's not just a lucky coincidence
            let (positive_index, negative_index) = ds.get_positive_negative_indices(0);
            assert_eq!(positive_index, 1);
            assert!(negative_index != 0 && negative_index != 1 && negative_index < ds.get_len());
        }
    }
}