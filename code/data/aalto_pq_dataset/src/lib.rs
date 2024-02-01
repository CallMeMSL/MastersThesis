pub mod core;
pub mod wrapper;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use crate::wrapper::dataloader::AaltoRustDataLoader;
use crate::wrapper::dataset::AaltoRustDataset;

create_exception!(aalto_pq_dataset, AaltoRustError, PyException, "Errors thrown by Rust-side Aalto dataset");

/// Aalto Dataset implemented in Rust.
#[pymodule]
fn aalto_pq_dataset(_py: Python, m: &PyModule) -> PyResult<()> {
    _py.import("torch")?;
    m.add("AaltoRustError", _py.get_type::<AaltoRustError>())?;
    m.add_class::<AaltoRustDataset>()?;
    m.add_class::<AaltoRustDataLoader>()?;
    Ok(())
}
