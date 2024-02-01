use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3_tch::PyTensor;
use crate::AaltoRustError;
use crate::core::dataset::{AaltoDataset, AaltoTensors};


#[pyclass(frozen, sequence)]
pub struct AaltoRustDataset {
    inner: Arc<AaltoDataset>,
}

impl AaltoRustDataset {
    pub fn get_inner(&self) -> Arc<AaltoDataset> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl AaltoRustDataset {
    #[new]
    #[pyo3(signature = (path, sequence_len, num_features, is_fit, use_random_slice, * * _kwargs))]
    fn new(path: PathBuf, sequence_len: i64, num_features: usize, is_fit: bool, use_random_slice: bool, _kwargs: Option<&PyDict>) -> PyResult<Self> {
        let inner = Arc::new(AaltoDataset::from_parquet(path, sequence_len, num_features, is_fit, use_random_slice)
            .map_err(|a| AaltoRustError::new_err(a.to_string()))?);
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.get_len()
    }

    fn __getitem__<'p>(&self, index: usize, py: Python<'p>) -> PyResult<Py<PyAny>> {
        let res = self.inner.get_item(index)
            .map_err(|a| AaltoRustError::new_err(a.to_string()))?;
        Ok(res.into_py(py))
    }

    #[getter]
    fn get_is_fit(&self) -> bool {
        self.inner.get_is_fit()
    }

    #[getter]
    fn get_use_random_slice(&self) -> bool {
        self.inner.get_use_random_slice()
    }

    #[getter]
    fn get_sequence_len(&self) -> i64 {
        self.inner.get_sequence_len()
    }

    #[getter]
    fn get_num_features(&self) -> usize {
        self.inner.get_num_features()
    }
}

impl AaltoTensors {
    pub fn into_py(self, py: Python) -> Py<PyAny> {
        match self {
            AaltoTensors::Fit { anchor, positive, negative } => {
                let py_a = PyTensor(anchor).into_py(py);
                let py_p = PyTensor(positive).into_py(py);
                let py_n = PyTensor(negative).into_py(py);
                PyTuple::new(py, &[py_a, py_p, py_n]).into_py(py)
            }
            AaltoTensors::Test(y) => {
                PyTensor(y).into_py(py)
            }
        }
    }
}
