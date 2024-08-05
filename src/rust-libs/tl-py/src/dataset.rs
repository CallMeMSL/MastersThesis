use std::path::PathBuf;
use std::sync::Arc;

use crate::RustBindingError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use tch::python::PyTensor;
use tl_dataloader::dataset::{HandleShortSequenceStrategy, TlDataset, TlTensors};

#[pyclass(frozen, sequence)]
pub struct TlRustDataset {
    inner: Arc<TlDataset>,
}

impl TlRustDataset {
    pub fn get_inner(&self) -> Arc<TlDataset> {
        Arc::clone(&self.inner)
    }
}

fn string_strategy_to_enum(strategy: &str) -> PyResult<HandleShortSequenceStrategy> {
    match strategy {
        "pad_zero" => Ok(HandleShortSequenceStrategy::PadZero),
        "drop" => Ok(HandleShortSequenceStrategy::Drop),
        _ => Err(RustBindingError::new_err(format!(
            "Unknown strategy for short sequence Handling: {}. Use 'pad_zero' or 'drop'.",
            strategy
        ))),
    }
}

#[pymethods]
impl TlRustDataset {
    #[new]
    #[pyo3(signature = (path, return_sequence_len, num_features, is_fit, use_random_slice, short_sequence_strategy = "drop", * * _kwargs))]
    fn new(
        path: PathBuf,
        return_sequence_len: i64,
        num_features: usize,
        is_fit: bool,
        use_random_slice: bool,
        short_sequence_strategy: &str,
        _kwargs: Option<&Bound<PyDict>>,
    ) -> PyResult<Self> {
        let short_sequence_strategy = string_strategy_to_enum(short_sequence_strategy)?;
        let inner = Arc::new(
            TlDataset::from_parquet(
                path,
                return_sequence_len,
                num_features,
                is_fit,
                use_random_slice,
                short_sequence_strategy,
            )
            .map_err(|a| RustBindingError::new_err(a.to_string()))?,
        );
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.get_len()
    }

    fn __getitem__(&self, index: usize, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let res = self
            .inner
            .get_item(index, &mut ChaCha8Rng::from_entropy())
            .map_err(|a| RustBindingError::new_err(a.to_string()))?;
        Ok(tl_tensor_into_py(res, py))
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

fn tl_tensor_into_py(t: TlTensors, py: Python) -> Py<PyAny> {
    match t {
        TlTensors::Fit {
            anchor,
            positive,
            negative,
        } => {
            let py_a = PyTensor(anchor).into_py(py);
            let py_p = PyTensor(positive).into_py(py);
            let py_n = PyTensor(negative).into_py(py);
            PyTuple::new_bound(py, &[py_a, py_p, py_n]).into_py(py)
        }
        TlTensors::Test(y) => PyTensor(y).into_py(py),
    }
}
