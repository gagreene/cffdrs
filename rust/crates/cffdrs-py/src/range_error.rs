//! Translate native FBP input diagnostics after the detached computation returns.

use cffdrs_fire::cffbps::input_range::{InputRangeError, RangeValue};
use cffdrs_fire::grid::GridError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

fn exception(py: Python<'_>, error: &InputRangeError, shape: &[usize]) -> PyResult<PyErr> {
    let class = py
        .import("cffdrs.cffbps.common.input_ranges")?
        .getattr("InputRangeError")?;
    let mut indices = Vec::with_capacity(error.sample.len());
    let mut values = Vec::with_capacity(error.sample.len());
    for &(mut offset, value) in &error.sample {
        let mut cell = vec![0; shape.len()];
        // Every sample identifies a real cell, so every dimension is nonzero.
        for (coordinate, &size) in cell.iter_mut().zip(shape).rev() {
            *coordinate = offset % size;
            offset /= size;
        }
        indices.push(PyTuple::new(py, cell)?);
        values.push(value.get());
    }
    let instance = class.call1((
        error.input_name,
        (error.minimum.get(), error.maximum.map(RangeValue::get)),
        error.count,
        PyTuple::new(py, indices)?,
        PyTuple::new(py, values)?,
        PyTuple::new(py, error.likely_nodata.iter().copied().map(RangeValue::get))?,
    ))?;
    Ok(PyErr::from_value(instance))
}

pub(super) fn grid_error(py: Python<'_>, error: &GridError, shape: &[usize]) -> PyErr {
    if let GridError::InputRange(details) = error {
        input_range_error(py, details, shape)
    } else {
        PyValueError::new_err(error.to_string())
    }
}

pub(super) fn input_range_error(py: Python<'_>, error: &InputRangeError, shape: &[usize]) -> PyErr {
    exception(py, error, shape).unwrap_or_else(std::convert::identity)
}
