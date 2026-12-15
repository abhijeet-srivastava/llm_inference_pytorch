use pyo3::prelude::*;

/// Sum of squares, a stand-in for a hot loop you want out of Python.
#[pyfunction]
fn sum_squares(xs: Vec<f64>) -> f64 {
    xs.iter().map(|x| x * x).sum()
}

#[pymodule]
fn fastops(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sum_squares, m)?)?;
    Ok(())
}