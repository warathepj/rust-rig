use chrono::{DateTime, Utc};
use pgvector::Vector;
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use super::{DocumentMetadata, RetrievedChunk};

pub struct PgStore {
    pool: PgPool,
}

pub struct NewDocumentRecord<'a> {
    pub id: Uuid,
    pub title: &'a str,
    pub source_filename: &'a str,
    pub stored_path: &'a str,
}

pub struct NewChunkRecord<'a> {
    pub heading: Option<&'a str>,
    pub content: &'a str,
    pub embedding: &'a [f32],
}

#[derive(Debug, FromRow)]
struct DocumentRow {
    id: Uuid,
    title: String,
    source_filename: String,
    chunk_count: i32,
    created_at: DateTime<Utc>,
}

#[derive(Debug, FromRow)]
struct SearchRow {
    document_id: Uuid,
    title: String,
    source_filename: String,
    chunk_index: i32,
    heading: Option<String>,
    content: String,
    similarity: f64,
}

impl PgStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub async fn insert_document(
        &self,
        document: NewDocumentRecord<'_>,
        chunks: &[NewChunkRecord<'_>],
    ) -> Result<DateTime<Utc>, sqlx::Error> {
        let mut transaction = self.pool.begin().await?;

        let created_at: DateTime<Utc> = sqlx::query_scalar(
            "INSERT INTO rag_documents \
             (id, title, source_filename, stored_path, chunk_count) \
             VALUES ($1, $2, $3, $4, $5) \
             RETURNING created_at",
        )
        .bind(document.id)
        .bind(document.title)
        .bind(document.source_filename)
        .bind(document.stored_path)
        .bind(chunks.len() as i32)
        .fetch_one(&mut *transaction)
        .await?;

        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let embedding = Vector::from(chunk.embedding.to_vec());
            sqlx::query(
                "INSERT INTO rag_chunks \
                 (id, document_id, chunk_index, heading, content, embedding) \
                 VALUES ($1, $2, $3, $4, $5, $6)",
            )
            .bind(Uuid::new_v4())
            .bind(document.id)
            .bind(chunk_index as i32)
            .bind(chunk.heading)
            .bind(chunk.content)
            .bind(embedding)
            .execute(&mut *transaction)
            .await?;
        }

        transaction.commit().await?;
        Ok(created_at)
    }

    pub async fn list_documents(&self) -> Result<Vec<DocumentMetadata>, sqlx::Error> {
        let rows = sqlx::query_as::<_, DocumentRow>(
            "SELECT id, title, source_filename, chunk_count, created_at \
             FROM rag_documents \
             ORDER BY created_at DESC, id DESC",
        )
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.into_iter().map(metadata_from_row).collect())
    }

    pub async fn delete_document(&self, id: Uuid) -> Result<Option<String>, sqlx::Error> {
        let mut transaction = self.pool.begin().await?;
        let stored_path: Option<String> =
            sqlx::query_scalar("DELETE FROM rag_documents WHERE id = $1 RETURNING stored_path")
                .bind(id)
                .fetch_optional(&mut *transaction)
                .await?;
        transaction.commit().await?;
        Ok(stored_path)
    }

    pub async fn has_chunks(&self) -> Result<bool, sqlx::Error> {
        sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM rag_chunks LIMIT 1)")
            .fetch_one(&self.pool)
            .await
    }

    pub async fn search(
        &self,
        query_embedding: &[f32],
        min_similarity: f64,
        limit: usize,
    ) -> Result<Vec<RetrievedChunk>, sqlx::Error> {
        let embedding = Vector::from(query_embedding.to_vec());
        let rows = sqlx::query_as::<_, SearchRow>(
            "SELECT c.document_id, d.title, d.source_filename, c.chunk_index, \
                    c.heading, c.content, \
                    1.0 - (c.embedding <=> $1) AS similarity \
             FROM rag_chunks c \
             JOIN rag_documents d ON d.id = c.document_id \
             WHERE 1.0 - (c.embedding <=> $1) >= $2 \
             ORDER BY c.embedding <=> $1 \
             LIMIT $3",
        )
        .bind(embedding)
        .bind(min_similarity)
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|row| RetrievedChunk {
                document_id: row.document_id,
                title: row.title,
                source_filename: row.source_filename,
                chunk_index: row.chunk_index.max(0) as usize,
                heading: row.heading,
                content: row.content,
                similarity: row.similarity,
            })
            .collect())
    }

    pub async fn embedding_dimensions(&self) -> Result<Option<usize>, sqlx::Error> {
        let column_type: Option<String> = sqlx::query_scalar(
            "SELECT format_type(a.atttypid, a.atttypmod) \
             FROM pg_attribute a \
             JOIN pg_class c ON c.oid = a.attrelid \
             JOIN pg_namespace n ON n.oid = c.relnamespace \
             WHERE c.relname = 'rag_chunks' \
               AND a.attname = 'embedding' \
               AND a.attnum > 0 \
               AND NOT a.attisdropped \
               AND n.nspname = current_schema() \
             LIMIT 1",
        )
        .fetch_optional(&self.pool)
        .await?;

        Ok(column_type.as_deref().and_then(parse_vector_dimensions))
    }
}

fn metadata_from_row(row: DocumentRow) -> DocumentMetadata {
    DocumentMetadata {
        id: row.id,
        title: row.title,
        source_filename: row.source_filename,
        chunk_count: row.chunk_count.max(0) as usize,
        created_at: row.created_at,
    }
}

fn parse_vector_dimensions(column_type: &str) -> Option<usize> {
    column_type
        .strip_prefix("vector(")?
        .strip_suffix(')')?
        .trim()
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pgvector_column_dimensions() {
        assert_eq!(parse_vector_dimensions("vector(1536)"), Some(1536));
        assert_eq!(parse_vector_dimensions("vector(3)"), Some(3));
        assert_eq!(parse_vector_dimensions("vector"), None);
        assert_eq!(parse_vector_dimensions("text"), None);
    }
}
