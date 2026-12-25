//! Conversions between Python arguments, NumPy arrays, and the Rust types.

use networky::CentralityError;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::HashSet;
use std::fmt::Display;

pub type Floats<'py> = Bound<'py, PyArray1<f64>>;
pub type Ids<'py> = Bound<'py, PyArray1<u32>>;
pub type Points<'py> = Bound<'py, PyArray2<f64>>;
pub type Pairs<'py> = Bound<'py, PyArray2<u32>>;

pub fn value_error(error: impl Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Failed convergence is a runtime condition. Everything else is a bad argument.
pub fn score_error(error: CentralityError) -> PyErr {
    match error {
        CentralityError::NoConvergence { .. } => PyRuntimeError::new_err(error.to_string()),
        other => value_error(other),
    }
}

/// Coerce any array-like or iterable to an array, checking that it holds integers.
fn integer_array<'py>(values: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let py = values.py();
    let numpy = py.import("numpy")?;
    let values = if values.hasattr("__array__")?
        || values.is_instance_of::<PyList>()
        || values.is_instance_of::<PyTuple>()
    {
        values.clone()
    } else {
        PyList::new(py, values.try_iter()?.collect::<PyResult<Vec<_>>>()?)?.into_any()
    };
    let array = numpy.call_method1("asarray", (values,))?;
    if array.getattr("size")?.extract::<usize>()? > 0 {
        let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind != "i" && kind != "u" {
            return Err(PyTypeError::new_err(format!("{name} must hold integers")));
        }
    }
    let options = PyDict::new(py);
    options.set_item("order", "C")?;
    array.call_method("astype", ("int64",), Some(&options))
}

fn to_u32(value: i64, name: &str) -> PyResult<u32> {
    u32::try_from(value).map_err(|_| value_error(format!("{name} holds {value}, out of range")))
}

/// Edge list as an `(m, 2)` integer array or an iterable of pairs.
pub fn edge_pairs(edges: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32)>> {
    let array = integer_array(edges, "edges")?;
    if array.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(Vec::new());
    }
    let shape_error = || value_error("edges must have shape (m, 2)");
    let array: PyReadonlyArray2<'_, i64> = array.extract().map_err(|_| shape_error())?;
    if array.shape()[1] != 2 {
        return Err(shape_error());
    }
    array
        .as_slice()?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[u, v]| Ok((to_u32(u, "edges")?, to_u32(v, "edges")?)))
        .collect()
}

/// One-dimensional vector of non-negative integers.
pub fn integers(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u32>> {
    let array = integer_array(values, name)?;
    let array: PyReadonlyArray1<'_, i64> = array
        .extract()
        .map_err(|_| value_error(format!("{name} must be one-dimensional")))?;
    array.as_slice()?.iter().map(|&x| to_u32(x, name)).collect()
}

pub fn check_length(found: usize, expected: usize, name: &str) -> PyResult<()> {
    if found == expected {
        return Ok(());
    }
    Err(value_error(format!(
        "{name} needs {expected} values, got {found}"
    )))
}

/// One-dimensional vector of `expected` finite floats.
pub fn floats(values: &Bound<'_, PyAny>, expected: usize, name: &str) -> PyResult<Vec<f64>> {
    let numpy = values.py().import("numpy")?;
    let array = numpy.call_method1("ascontiguousarray", (values, "float64"))?;
    let array: PyReadonlyArray1<'_, f64> = array
        .extract()
        .map_err(|_| value_error(format!("{name} must be one-dimensional")))?;
    let values = array.as_slice()?.to_vec();
    check_length(values.len(), expected, name)?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err(value_error(format!("{name} must be finite")));
    }
    Ok(values)
}

/// Row-major coordinates of an `(n, 2)` array.
pub fn coordinates(values: &Bound<'_, PyAny>, expected: usize, name: &str) -> PyResult<Vec<f64>> {
    let numpy = values.py().import("numpy")?;
    let array = numpy.call_method1("ascontiguousarray", (values, "float64"))?;
    let shape_error = || value_error(format!("{name} must have shape ({expected}, 2)"));
    let array: PyReadonlyArray2<'_, f64> = array.extract().map_err(|_| shape_error())?;
    if array.shape() != [expected, 2] {
        return Err(shape_error());
    }
    let values = array.as_slice()?.to_vec();
    if values.iter().any(|x| !x.is_finite()) {
        return Err(value_error(format!("{name} must be finite")));
    }
    Ok(values)
}

/// Labels must be unique, because file formats identify nodes by label.
pub fn check_labels(labels: Option<&Vec<String>>, nodes: usize) -> PyResult<()> {
    let Some(labels) = labels else {
        return Ok(());
    };
    check_length(labels.len(), nodes, "labels")?;
    let mut seen = HashSet::with_capacity(nodes);
    match labels.iter().find(|label| !seen.insert(label.as_str())) {
        Some(label) => Err(value_error(format!("duplicate label {label:?}"))),
        None => Ok(()),
    }
}

pub fn check_node(node: u32, nodes: usize) -> PyResult<()> {
    if (node as usize) < nodes {
        return Ok(());
    }
    Err(PyIndexError::new_err(format!("unknown node {node}")))
}

pub fn array<T: numpy::Element>(py: Python<'_>, values: Vec<T>) -> Bound<'_, PyArray1<T>> {
    values.into_pyarray(py)
}

pub fn score_array(
    py: Python<'_>,
    values: Result<Vec<f64>, CentralityError>,
) -> PyResult<Floats<'_>> {
    Ok(array(py, values.map_err(score_error)?))
}

/// Reshape row-major values into a matrix with `columns` columns.
pub fn matrix<T: numpy::Element>(
    py: Python<'_>,
    values: Vec<T>,
    columns: usize,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    let rows = values.len() / columns;
    array(py, values).reshape([rows, columns])
}

pub fn pair_array<'py>(py: Python<'py>, pairs: &[(u32, u32)]) -> PyResult<Pairs<'py>> {
    matrix(py, pairs.iter().flat_map(|&(u, v)| [u, v]).collect(), 2)
}
