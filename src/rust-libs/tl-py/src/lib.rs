use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

use crate::dataloader::TlRustDataLoader;
use crate::dataset::TlRustDataset;
use crate::preprocessing::run_preprocessing_pipeline;

mod dataloader;
mod dataset;
pub mod preprocessing;

create_exception!(
    tl_py,
    RustBindingError,
    PyException,
    "Errors thrown by Rust Code"
);

/// Python Bindings for the Rust written ML code
#[pymodule]
fn tl_py(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    _py.import_bound("torch")?;
    m.add("RustBindingError", _py.get_type_bound::<RustBindingError>())?;
    m.add_class::<TlRustDataset>()?;
    m.add_class::<TlRustDataLoader>()?;
    m.add_function(wrap_pyfunction!(run_preprocessing_pipeline, m)?)?;
    Ok(())
}
