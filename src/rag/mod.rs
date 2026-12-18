use std::fmt;
use std::future::Future;
use std::pin::Pin;

use uuid::Uuid;

pub mod chunk;
pub mod document;
pub mod embedding;
pub mod service;
pub mod store;

pub use chunk::{ChunkOptions, DocumentChunk, chunk_document};
pub use document::{
    DocumentFormat, MAX_DOCUMENT_BYTES, MAX_TITLE_CHARS, ValidatedDocument, validate_document,
};
pub use embedding::{Embedder, RigEmbedder};
pub use service::PgRagService;

pub type RagFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RagErrorKind {
    InvalidDocument,
    UnsupportedDocumentType,
    DocumentTooLarge,
    EmbeddingProvider,
    Database,
    Storage,
}

impl RagErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidDocument => "invalid_document",
            Self::UnsupportedDocumentType => "unsupported_document_type",
            Self::DocumentTooLarge => "document_too_large",
            Self::EmbeddingProvider => "embedding_error",
            Self::Database => "database_error",
            Self::Storage => "storage_error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RagError {
    kind: RagErrorKind,
    message: String,
}

impl RagError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            kind: RagErrorKind::InvalidDocument,
            message: message.into(),
        }
    }

    pub fn unsupported_document_type() -> Self {
        Self {
            kind: RagErrorKind::UnsupportedDocumentType,
            message: "document type must be .md, .markdown, or .txt".to_owned(),
        }
    }

    pub fn document_too_large() -> Self {
        Self {
            kind: RagErrorKind::DocumentTooLarge,
            message: format!("document must be at most {MAX_DOCUMENT_BYTES} bytes"),
        }
    }

    pub fn embedding() -> Self {
        Self {
            kind: RagErrorKind::EmbeddingProvider,
            message: "the embedding provider failed; please try again later".to_owned(),
        }
    }

    pub fn database() -> Self {
        Self {
            kind: RagErrorKind::Database,
            message: "the document store failed".to_owned(),
        }
    }

    pub fn storage() -> Self {
        Self {
            kind: RagErrorKind::Storage,
            message: "the document file store failed".to_owned(),
        }
    }

    pub fn kind(&self) -> RagErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for RagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RagError {}

#[derive(Debug, Clone)]
pub struct UploadedDocument {
    pub filename: String,
    pub title: Option<String>,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DocumentMetadata {
    pub id: Uuid,
    pub title: String,
    pub source_filename: String,
    pub chunk_count: usize,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedChunk {
    pub document_id: Uuid,
    pub title: String,
    pub source_filename: String,
    pub chunk_index: usize,
    pub heading: Option<String>,
    pub content: String,
    pub similarity: f64,
}

pub trait RagService: Send + Sync + 'static {
    fn ingest(
        &self,
        document: UploadedDocument,
    ) -> RagFuture<'_, Result<DocumentMetadata, RagError>>;

    fn list_documents(&self) -> RagFuture<'_, Result<Vec<DocumentMetadata>, RagError>>;

    fn delete_document(&self, id: Uuid) -> RagFuture<'_, Result<bool, RagError>>;

    fn retrieve(
        &self,
        query: String,
        limit: usize,
    ) -> RagFuture<'_, Result<Vec<RetrievedChunk>, RagError>>;
}
