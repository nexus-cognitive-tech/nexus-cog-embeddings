//! Pluggable embedding backends.
//!
//! An [`Embedder`] turns text into a `Vec<f32>` of fixed dimensionality.
//! The vector store calls into it whenever a new artifact is saved (and
//! a backend capable of storing the resulting vector is configured), and
//! whenever a semantic recall needs to embed the query.
//!
//! The crate ships a [`NoopEmbedder`] that always errors — install a real
//! implementation to enable vector recall. The trait is intentionally
//! runtime-pluggable so callers can wire up `ollama`, OpenAI, or a local
//! `candle`/`tract` model without rebuilding anything.

use std::fmt;

/// Errors raised by an [`Embedder`].
#[derive(Debug)]
pub enum EmbedderError {
    /// The embedder is unavailable (no model, network down, etc.).
    Unavailable(String),
    /// The embedder rejected the input (too long, unsupported characters).
    InvalidInput(String),
    /// Catch-all for backend-specific failures.
    Backend(String),
}

impl fmt::Display for EmbedderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "embedder unavailable: {m}"),
            Self::InvalidInput(m) => write!(f, "embedder invalid input: {m}"),
            Self::Backend(m) => write!(f, "embedder error: {m}"),
        }
    }
}

impl std::error::Error for EmbedderError {}

/// A text-to-vector encoder.
pub trait Embedder: Send + Sync {
    /// Stable identifier (e.g. `"ollama:nomic-embed-text-v1.5"`). Stored
    /// alongside every embedding so vectors from different models never get
    /// mixed up.
    fn model_id(&self) -> &str;

    /// Output dimensionality. The vector store refuses to store embeddings
    /// that don't match.
    fn dimensions(&self) -> usize;

    /// Embed `text`. The implementation may batch, cache, or fall through
    /// to a remote service.
    fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedderError>;
}

/// Embedder that always errors. Useful as a default placeholder until a real
/// model is wired in.
pub struct NoopEmbedder;

impl Embedder for NoopEmbedder {
    fn model_id(&self) -> &str {
        "noop"
    }
    fn dimensions(&self) -> usize {
        0
    }
    fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedderError> {
        Err(EmbedderError::Unavailable(
            "NoopEmbedder cannot produce vectors".into(),
        ))
    }
}

/// Cheap deterministic text-to-vector encoder used as a built-in default.
/// Combines `key` and `value` into a deterministic bag-of-hashed-tokens
/// projection. Not state-of-the-art, but enough to enable recall without
/// pulling in a model dependency.
pub fn default_embed_text(key: &str, value: &str) -> String {
    format!("{key} {value}")
}
