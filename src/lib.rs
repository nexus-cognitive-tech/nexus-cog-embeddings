//! Vector embeddings — pluggable text encoders backed by a SQLite vector store.
//!
//! This crate is the home of two formerly-palace-internal concepts:
//!
//! - [`Embedder`] — a trait that turns text into `Vec<f32>`. Multiple
//!   implementations can be plugged in (ollama, OpenAI, candle, …).
//! - [`EmbeddingStore`] — a SQLite-backed vector store. Vectors live in the
//!   `embeddings` table and are paired with an item / artifact id and a
//!   model identifier so different models never get cross-pollinated.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod embedder;
pub mod store;

pub use embedder::{default_embed_text, Embedder, EmbedderError, NoopEmbedder};
pub use store::{EmbeddingStore, StoredEmbedding};
