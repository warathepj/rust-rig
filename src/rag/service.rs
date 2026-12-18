use std::path::{Path, PathBuf};

use sqlx::PgPool;
use uuid::Uuid;

use super::chunk::{ChunkOptions, DocumentChunk, chunk_document};
use super::document::validate_document;
use super::embedding::Embedder;
use super::store::{NewChunkRecord, NewDocumentRecord, PgStore};
use super::{DocumentMetadata, RagError, RagFuture, RagService, RetrievedChunk, UploadedDocument};

pub struct PgRagService<E: Embedder> {
    store: PgStore,
    embedder: E,
    documents_dir: PathBuf,
    chunk_options: ChunkOptions,
    min_similarity: f64,
}

impl<E: Embedder> PgRagService<E> {
    pub fn new(
        pool: PgPool,
        embedder: E,
        documents_dir: PathBuf,
        chunk_size: usize,
        chunk_overlap: usize,
        min_similarity: f64,
    ) -> Self {
        Self {
            store: PgStore::new(pool),
            embedder,
            documents_dir,
            chunk_options: ChunkOptions::new(chunk_size, chunk_overlap),
            min_similarity,
        }
    }

    pub async fn verify_embedding_dimensions(&self, expected: usize) -> anyhow::Result<()> {
        let Some(actual) = self
            .store
            .embedding_dimensions()
            .await
            .map_err(|_| anyhow::anyhow!("failed to read the pgvector schema dimensions"))?
        else {
            anyhow::bail!("rag_chunks.embedding must be a pgvector vector column");
        };

        if actual != expected {
            anyhow::bail!(
                "EMBEDDING_DIMENSIONS is {expected}, but the database schema uses vector({actual})"
            );
        }

        Ok(())
    }

    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    async fn persist_original(
        &self,
        document_id: Uuid,
        extension: &str,
        bytes: &[u8],
    ) -> Result<PathBuf, RagError> {
        tokio::fs::create_dir_all(&self.documents_dir)
            .await
            .map_err(|_| RagError::storage())?;

        let final_path = self
            .documents_dir
            .join(format!("{document_id}.{extension}"));
        let temp_path = self
            .documents_dir
            .join(format!("{document_id}.{extension}.tmp"));

        if tokio::fs::write(&temp_path, bytes).await.is_err() {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return Err(RagError::storage());
        }

        if tokio::fs::rename(&temp_path, &final_path).await.is_err() {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return Err(RagError::storage());
        }

        Ok(final_path)
    }
}

impl<E: Embedder> RagService for PgRagService<E> {
    fn ingest(
        &self,
        document: UploadedDocument,
    ) -> RagFuture<'_, Result<DocumentMetadata, RagError>> {
        Box::pin(async move {
            let validated = validate_document(
                &document.filename,
                document.title.as_deref(),
                &document.bytes,
            )?;
            let chunks = chunk_document(
                &validated.content,
                validated.format.is_markdown(),
                self.chunk_options,
            );

            if chunks.is_empty() {
                return Err(RagError::invalid("document has no indexable content"));
            }

            let embedding_inputs: Vec<String> = chunks
                .iter()
                .map(|chunk| embedding_input(&validated.title, chunk))
                .collect();
            let embeddings = self.embedder.embed(embedding_inputs).await?;

            if embeddings.len() != chunks.len()
                || embeddings
                    .iter()
                    .any(|vector| vector.len() != self.embedder.dimensions())
            {
                tracing::warn!(
                    expected = chunks.len(),
                    actual = embeddings.len(),
                    "embedding batch did not match the document chunks"
                );
                return Err(RagError::embedding());
            }

            let document_id = Uuid::new_v4();
            let stored_path = self
                .persist_original(document_id, validated.format.extension(), &document.bytes)
                .await?;
            let stored_path_text = stored_path.to_string_lossy().into_owned();

            let record_chunks: Vec<NewChunkRecord<'_>> = chunks
                .iter()
                .zip(&embeddings)
                .map(|(chunk, embedding)| NewChunkRecord {
                    heading: chunk.heading.as_deref(),
                    content: &chunk.content,
                    embedding,
                })
                .collect();

            let created_at = match self
                .store
                .insert_document(
                    NewDocumentRecord {
                        id: document_id,
                        title: &validated.title,
                        source_filename: &validated.source_filename,
                        stored_path: &stored_path_text,
                    },
                    &record_chunks,
                )
                .await
            {
                Ok(created_at) => created_at,
                Err(_) => {
                    if let Err(error) = tokio::fs::remove_file(&stored_path).await
                        && error.kind() != std::io::ErrorKind::NotFound
                    {
                        tracing::warn!(
                            "failed to clean up a stored document after a database error"
                        );
                    }
                    return Err(RagError::database());
                }
            };

            tracing::info!(
                document_id = %document_id,
                chunk_count = chunks.len(),
                outcome = "ok",
                "document indexed"
            );

            Ok(DocumentMetadata {
                id: document_id,
                title: validated.title,
                source_filename: validated.source_filename,
                chunk_count: chunks.len(),
                created_at,
            })
        })
    }

    fn list_documents(&self) -> RagFuture<'_, Result<Vec<DocumentMetadata>, RagError>> {
        Box::pin(async move {
            self.store
                .list_documents()
                .await
                .map_err(|_| RagError::database())
        })
    }

    fn delete_document(&self, id: Uuid) -> RagFuture<'_, Result<bool, RagError>> {
        Box::pin(async move {
            let Some(stored_path) = self
                .store
                .delete_document(id)
                .await
                .map_err(|_| RagError::database())?
            else {
                return Ok(false);
            };

            match tokio::fs::remove_file(Path::new(&stored_path)).await {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => {
                    tracing::warn!("failed to remove a stored document file");
                }
            }

            Ok(true)
        })
    }

    fn retrieve(
        &self,
        query: String,
        limit: usize,
    ) -> RagFuture<'_, Result<Vec<RetrievedChunk>, RagError>> {
        Box::pin(async move {
            if limit == 0 {
                return Ok(Vec::new());
            }

            if !self
                .store
                .has_chunks()
                .await
                .map_err(|_| RagError::database())?
            {
                return Ok(Vec::new());
            }

            let embeddings = self.embedder.embed(vec![query]).await?;
            let Some(query_embedding) = embeddings.into_iter().next() else {
                return Err(RagError::embedding());
            };

            if query_embedding.len() != self.embedder.dimensions() {
                tracing::warn!("query embedding had an unexpected dimension");
                return Err(RagError::embedding());
            }

            self.store
                .search(&query_embedding, self.min_similarity, limit)
                .await
                .map_err(|_| RagError::database())
        })
    }
}

fn embedding_input(title: &str, chunk: &DocumentChunk) -> String {
    let mut parts = vec![title];
    if let Some(heading) = chunk.heading.as_deref().filter(|value| !value.is_empty()) {
        parts.push(heading);
    }
    parts.push(&chunk.content);
    parts.join("\n")
}
