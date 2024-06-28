use crate::dataset::TlRustDataset;
use crate::RustBindingError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tch::python::PyTensor;
use tl_dataloader::dataloader::TlDataLoader;

#[pyclass]
pub struct TlRustDataLoader {
    inner: TlDataLoader,
}

#[pymethods]
impl TlRustDataLoader {
    #[new]
    #[pyo3(signature = (dataset, batch_size, num_workers, shuffle, prefetch_factor, seed = None, * * _kwargs))]
    fn new(
        dataset: &TlRustDataset,
        batch_size: usize,
        num_workers: usize,
        shuffle: bool,
        prefetch_factor: usize,
        seed: Option<u64>,
        _kwargs: Option<&Bound<PyDict>>,
    ) -> PyResult<Self> {
        let dataset_inner = dataset.get_inner();
        let inner = TlDataLoader::new(
            dataset_inner,
            batch_size,
            num_workers,
            shuffle,
            prefetch_factor,
            seed
        )
        .map_err(|a| RustBindingError::new_err(a.to_string()))?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.get_len()
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<PyObject> {
        let tensor = slf.inner.next()?.0;
        Some(PyTensor(tensor).into_py(slf.py()))
    }

    #[getter]
    fn get_batch_size(&self) -> usize {
        self.inner.get_batch_size()
    }

    #[getter]
    fn get_num_workers(&self) -> usize {
        self.inner.get_num_workers()
    }

    #[getter]
    fn get_prefetch_factor(&self) -> usize {
        self.inner.get_prefetch_factor()
    }
}
