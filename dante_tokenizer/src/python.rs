//! Python wrapper: `import dante_tokenizer`.
//!
//!     tok = dante_tokenizer.Tokenizer.from_file("tokenizer/tokenizer.json")
//!     ids = tok.encode("Hello")            # with <BOS> and <EOS>
//!     text = tok.decode(ids)
//!     merges = dante_tokenizer.train_bpe(texts, 65536)

use crate::{Pair, Tokenizer as Core, DEFAULT_PATTERN};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

#[pyclass(module = "dante_tokenizer")]
struct Tokenizer {
    inner: Core,
}

#[pymethods]
impl Tokenizer {
    #[new]
    #[pyo3(signature = (merges, special_tokens, pattern=None))]
    fn new(merges: Vec<(Pair, u32)>, special_tokens: HashMap<String, u32>, pattern: Option<String>) -> Self {
        let pattern = pattern.unwrap_or_else(|| DEFAULT_PATTERN.to_string());
        Tokenizer { inner: Core::new(merges, special_tokens, &pattern) }
    }

    /// Loads tokenizer.json. Pass the pattern stored in the file (tokenizer/io.py does this).
    #[staticmethod]
    #[pyo3(signature = (path, pattern=None))]
    fn from_file(path: &str, pattern: Option<String>) -> PyResult<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let pattern = pattern.unwrap_or_else(|| DEFAULT_PATTERN.to_string());
        let inner = Core::from_json(&json, &pattern).map_err(PyValueError::new_err)?;
        Ok(Tokenizer { inner })
    }

    fn save(&self, path: &str) -> PyResult<()> {
        std::fs::write(path, self.inner.to_json()).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (text, add_special=true))]
    fn encode(&self, py: Python<'_>, text: &str, add_special: bool) -> Vec<u32> {
        // detach = release the GIL while computing: other Python threads do not wait
        py.detach(|| self.inner.encode(text, add_special))
    }

    /// In parallel on all cores. Used to prepare datasets.
    #[pyo3(signature = (texts, add_special=true))]
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>, add_special: bool) -> Vec<Vec<u32>> {
        py.detach(|| self.inner.encode_batch(&texts, add_special))
    }

    fn decode(&self, ids: Vec<u32>) -> String {
        self.inner.decode(&ids)
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.inner.token_bytes(id).map(|b| b.to_vec())
    }

    #[getter]
    fn vocab_size(&self) -> u32 {
        self.inner.vocab_size()
    }

    #[getter]
    fn special_tokens(&self) -> HashMap<String, u32> {
        self.inner.special_tokens.clone()
    }
}

/// BPE training. Returns [((a, b), id), ...] in training order.
#[pyfunction]
#[pyo3(signature = (texts, vocab_size, pattern=None))]
fn train_bpe(py: Python<'_>, texts: Vec<String>, vocab_size: u32, pattern: Option<String>) -> Vec<(Pair, u32)> {
    let pattern = pattern.unwrap_or_else(|| DEFAULT_PATTERN.to_string());
    py.detach(|| crate::train(&texts, vocab_size, &pattern))
}

#[pymodule]
fn dante_tokenizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    m.add_function(wrap_pyfunction!(train_bpe, m)?)?;
    m.add("DEFAULT_PATTERN", DEFAULT_PATTERN)?;
    Ok(())
}
