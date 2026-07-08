//! SQLite-backed vector store.
//!
//! Schema:
//!
//! ```sql
//! CREATE TABLE embeddings (
//!     artifact    TEXT NOT NULL,
//!     model       TEXT NOT NULL,
//!     vector      BLOB NOT NULL,           -- little-endian f32[]
//!     dimensions  INTEGER NOT NULL,
//!     created_at  INTEGER NOT NULL,
//!     PRIMARY KEY (artifact, model)
//! );
//! ```
//!
//! Vectors are stored as little-endian `f32` blobs. Cosine similarity is
//! computed in Rust — no SQLite extension is required.

use std::sync::Arc;

use chrono::{DateTime, Utc};
use nexus_cog_storage::{PersistenceBackend, SqlValue, StorageResult};
use parking_lot::Mutex;

/// One stored embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredEmbedding {
    /// Artifact identifier (free-form, e.g. `"palace/room-1/item-3"`).
    pub artifact: String,
    /// Model that produced the vector.
    pub model: String,
    /// Dimensionality of the stored vector.
    pub dimensions: usize,
    /// The raw vector.
    pub vector: Vec<f32>,
    /// When the embedding was first stored.
    pub created_at: DateTime<Utc>,
}

/// Migration owner used in `engine_migrations`.
const OWNER: &str = "nexus_cog_embeddings";
/// Current schema version.
const SCHEMA_VERSION: i32 = 1;

/// Canonical schema SQL.
const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS embeddings (
    artifact    TEXT    NOT NULL,
    model       TEXT    NOT NULL,
    vector      BLOB    NOT NULL,
    dimensions  INTEGER NOT NULL,
    created_at  INTEGER NOT NULL,
    PRIMARY KEY (artifact, model)
);

CREATE INDEX IF NOT EXISTS embeddings_model_idx ON embeddings(model);
"#;

/// SQLite-backed embedding store.
#[derive(Clone)]
pub struct EmbeddingStore {
    backend: Arc<dyn PersistenceBackend>,
    write_lock: Arc<Mutex<()>>,
}

impl std::fmt::Debug for EmbeddingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingStore")
            .field("backend", &self.backend.describe())
            .finish()
    }
}

impl EmbeddingStore {
    /// Construct a store backed by `backend`. The schema is applied
    /// idempotently on every construction.
    pub fn with_backend(backend: Arc<dyn PersistenceBackend>) -> Self {
        backend
            .apply_migrations(OWNER, SCHEMA_VERSION, SCHEMA_SQL)
            .expect("embeddings migration");
        Self {
            backend,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    fn pack_le(vec: &[f32]) -> Vec<u8> {
        vec.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn unpack_le(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Upsert `vector` for `(artifact, model)`.
    pub fn upsert(&self, artifact: &str, model: &str, vector: &[f32]) {
        let _guard = self.write_lock.lock();
        let now = Utc::now().timestamp();
        let dims = vector.len();
        let bytes = Self::pack_le(vector);
        let _ = self.backend.exec(
            "INSERT INTO embeddings (artifact, model, vector, dimensions, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5) \
             ON CONFLICT(artifact, model) DO UPDATE SET \
                 vector = excluded.vector, \
                 dimensions = excluded.dimensions",
            &[
                SqlValue::text(artifact),
                SqlValue::text(model),
                SqlValue::blob(bytes),
                SqlValue::int(dims as i64),
                SqlValue::int(now),
            ],
        );
    }

    /// Drop the embedding for `(artifact, model)`.
    pub fn delete(&self, artifact: &str, model: &str) {
        let _ = self.backend.exec(
            "DELETE FROM embeddings WHERE artifact = ?1 AND model = ?2",
            &[SqlValue::text(artifact), SqlValue::text(model)],
        );
    }

    /// Drop every embedding for `artifact` (any model).
    pub fn delete_for_artifact(&self, artifact: &str) {
        let _ = self.backend.exec(
            "DELETE FROM embeddings WHERE artifact = ?1",
            &[SqlValue::text(artifact)],
        );
    }

    /// Fetch the embedding for `(artifact, model)`.
    pub fn get(&self, artifact: &str, model: &str) -> Option<StoredEmbedding> {
        let rows = self
            .backend
            .fetch_all(
                "SELECT artifact, model, vector, dimensions, created_at \
                 FROM embeddings WHERE artifact = ?1 AND model = ?2",
                &[SqlValue::text(artifact), SqlValue::text(model)],
            )
            .ok()?;
        let row = rows.into_iter().next()?;
        let bytes = row.get(2).and_then(|v| match v {
            SqlValue::Blob(b) => Some(b.as_slice()),
            _ => None,
        })?;
        Some(StoredEmbedding {
            artifact: row.first().and_then(|v| v.as_str()).unwrap_or("").to_string(),
            model: row.get(1).and_then(|v| v.as_str()).unwrap_or("").to_string(),
            dimensions: row.get(3).and_then(|v| v.as_i64()).unwrap_or(0).max(0) as usize,
            vector: Self::unpack_le(bytes),
            created_at: DateTime::<Utc>::from_timestamp(
                row.get(4).and_then(|v| v.as_i64()).unwrap_or(0),
                0,
            )
            .unwrap_or_else(Utc::now),
        })
    }

    /// Top-`limit` vectors in `model` ranked by descending cosine similarity
    /// to `query`. Returns `(artifact, score)` pairs.
    pub fn search(&self, model: &str, query: &[f32], limit: usize) -> Vec<(String, f32)> {
        let rows = match self.backend.fetch_all(
            "SELECT artifact, vector, dimensions FROM embeddings WHERE model = ?1",
            &[SqlValue::text(model)],
        ) {
            Ok(r) => r,
            Err(_) => return Vec::new(),
        };
        let mut scored: Vec<(String, f32)> = rows
            .into_iter()
            .filter_map(|r| {
                let artifact = r.first().and_then(|v| v.as_str())?.to_string();
                let bytes = match r.get(1)? {
                    SqlValue::Blob(b) => b.as_slice(),
                    _ => return None,
                };
                let vec = Self::unpack_le(bytes);
                Some((artifact, cosine_similarity(query, &vec)))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        scored
    }

    /// Number of stored embeddings.
    pub fn len(&self) -> usize {
        self.backend
            .fetch_all("SELECT COUNT(*) FROM embeddings", &[])
            .ok()
            .and_then(|r| r.into_iter().next())
            .and_then(|r| r.into_iter().next())
            .and_then(|v| v.as_i64())
            .map(|n| n.max(0) as usize)
            .unwrap_or(0)
    }

    /// Returns `true` when no embeddings are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Cosine similarity between two vectors. Returns `0.0` when either vector
/// is zero-length or the dimensions disagree.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexus_cog_storage::SqliteBackend;

    fn store() -> EmbeddingStore {
        EmbeddingStore::with_backend(Arc::new(SqliteBackend::open_in_memory().unwrap()))
    }

    #[test]
    fn upsert_and_get_roundtrip() {
        let s = store();
        s.upsert("art", "model-a", &[0.1, 0.2, 0.3]);
        let got = s.get("art", "model-a").expect("present");
        assert_eq!(got.vector, vec![0.1, 0.2, 0.3]);
        assert_eq!(got.dimensions, 3);
    }

    #[test]
    fn upsert_replaces_existing() {
        let s = store();
        s.upsert("art", "m", &[1.0, 0.0]);
        s.upsert("art", "m", &[0.0, 1.0]);
        let got = s.get("art", "m").expect("present");
        assert_eq!(got.vector, vec![0.0, 1.0]);
    }

    #[test]
    fn delete_drops_embedding() {
        let s = store();
        s.upsert("art", "m", &[1.0]);
        s.delete("art", "m");
        assert!(s.get("art", "m").is_none());
    }

    #[test]
    fn delete_for_artifact_removes_all_models() {
        let s = store();
        s.upsert("art", "m1", &[1.0]);
        s.upsert("art", "m2", &[2.0]);
        s.delete_for_artifact("art");
        assert!(s.get("art", "m1").is_none());
        assert!(s.get("art", "m2").is_none());
    }

    #[test]
    fn search_ranks_by_cosine_similarity() {
        let s = store();
        s.upsert("a", "m", &[1.0, 0.0, 0.0]);
        s.upsert("b", "m", &[0.0, 1.0, 0.0]);
        s.upsert("c", "m", &[0.7, 0.7, 0.0]);
        let hits = s.search("m", &[1.0, 0.0, 0.0], 3);
        assert_eq!(hits[0].0, "a");
        assert!(hits[0].1 > hits[1].1);
        assert!(hits[1].1 > hits[2].1);
    }

    #[test]
    fn search_skips_other_models() {
        let s = store();
        s.upsert("a", "m1", &[1.0, 0.0]);
        s.upsert("a", "m2", &[0.0, 1.0]);
        let hits = s.search("m1", &[1.0, 0.0], 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "a");
    }

    #[test]
    fn cosine_returns_zero_for_mismatched_dims() {
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0, 0.0]), 0.0);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
    }
}
