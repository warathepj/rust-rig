use rig_learning_api::rag::{
    Embedder, PgRagService, RagError, RagFuture, RagService, UploadedDocument,
};
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;

const DIMENSIONS: usize = 1536;

struct FakeEmbedder;

impl Embedder for FakeEmbedder {
    fn dimensions(&self) -> usize {
        DIMENSIONS
    }

    fn embed(&self, texts: Vec<String>) -> RagFuture<'_, Result<Vec<Vec<f32>>, RagError>> {
        Box::pin(async move {
            Ok(texts
                .into_iter()
                .map(|text| {
                    let lower = text.to_ascii_lowercase();
                    let mut vector = vec![0.0_f32; DIMENSIONS];
                    let index = if lower.contains("borrow") {
                        1
                    } else if lower.contains("ownership") {
                        0
                    } else if lower.contains("cargo") {
                        2
                    } else {
                        3
                    };
                    vector[index] = 1.0;
                    vector
                })
                .collect())
        })
    }
}

#[tokio::test]
async fn postgres_rag_ingestion_retrieval_filtering_and_delete() {
    let Some(database_url) = std::env::var("TEST_DATABASE_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
    else {
        eprintln!("skipping PostgreSQL RAG integration test: TEST_DATABASE_URL is not set");
        return;
    };

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&database_url)
        .await
        .expect("connect to TEST_DATABASE_URL");
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .expect("run migrations");

    let documents_dir = std::env::temp_dir().join(format!("rig-rag-test-{}", Uuid::new_v4()));
    let service = PgRagService::new(
        pool.clone(),
        FakeEmbedder,
        documents_dir.clone(),
        200,
        20,
        0.3,
    );

    service
        .verify_embedding_dimensions(DIMENSIONS)
        .await
        .expect("schema dimensions match");
    assert!(service.verify_embedding_dimensions(3).await.is_err());

    let source_filename = format!("rust-guide-{}.md", Uuid::new_v4());
    let markdown = b"# Ownership\nOwnership prevents data races and keeps memory safe.\n\n## Borrowing\nBorrowing rules allow shared or mutable references.\n";
    let metadata = service
        .ingest(UploadedDocument {
            filename: source_filename.clone(),
            title: Some("Rust Guide".to_owned()),
            bytes: markdown.to_vec(),
        })
        .await
        .expect("ingest known Markdown document");

    assert_eq!(metadata.title, "Rust Guide");
    assert_eq!(metadata.source_filename, source_filename);
    assert_eq!(metadata.chunk_count, 2);

    let stored_file = documents_dir.join(format!("{}.md", metadata.id));
    assert!(
        stored_file.exists(),
        "original document file should be stored"
    );
    assert_eq!(
        tokio::fs::read(&stored_file).await.unwrap(),
        markdown,
        "stored file should match the uploaded bytes"
    );

    let ownership_results: Vec<_> = service
        .retrieve("Explain ownership".to_owned(), 4)
        .await
        .expect("retrieve ownership chunk")
        .into_iter()
        .filter(|chunk| chunk.document_id == metadata.id)
        .collect();
    assert_eq!(ownership_results.len(), 1);
    assert_eq!(ownership_results[0].title, "Rust Guide");
    assert_eq!(ownership_results[0].source_filename, source_filename);
    assert_eq!(ownership_results[0].heading.as_deref(), Some("Ownership"));
    assert!(
        ownership_results[0]
            .content
            .contains("Ownership prevents data races")
    );
    assert!(ownership_results[0].similarity > 0.99);

    let borrowing_results: Vec<_> = service
        .retrieve("borrowing rules".to_owned(), 4)
        .await
        .expect("retrieve borrowing chunk")
        .into_iter()
        .filter(|chunk| chunk.document_id == metadata.id)
        .collect();
    assert_eq!(borrowing_results.len(), 1);
    assert_eq!(
        borrowing_results[0].heading.as_deref(),
        Some("Ownership > Borrowing")
    );
    assert!(borrowing_results[0].content.contains("shared or mutable"));
    assert_eq!(borrowing_results[0].chunk_index, 1);

    let unrelated_results: Vec<_> = service
        .retrieve("unrelated question".to_owned(), 4)
        .await
        .expect("retrieve unrelated chunk")
        .into_iter()
        .filter(|chunk| chunk.document_id == metadata.id)
        .collect();
    assert!(
        unrelated_results.is_empty(),
        "chunks below the similarity threshold must be filtered out"
    );

    let documents = service.list_documents().await.expect("list documents");
    assert!(
        documents.iter().any(|document| document.id == metadata.id),
        "ingested document should be listed"
    );

    assert!(
        service
            .delete_document(metadata.id)
            .await
            .expect("delete document")
    );
    assert!(
        !stored_file.exists(),
        "deleting a document should remove its stored file"
    );
    assert!(
        service
            .list_documents()
            .await
            .unwrap()
            .iter()
            .all(|document| document.id != metadata.id),
        "deleted document should not be listed"
    );

    let remaining_chunks: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM rag_chunks WHERE document_id = $1")
            .bind(metadata.id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        remaining_chunks, 0,
        "deleting a document should cascade chunks"
    );

    assert!(
        !service
            .delete_document(metadata.id)
            .await
            .expect("second delete is a no-op")
    );

    let _ = tokio::fs::remove_dir_all(&documents_dir).await;
}

#[tokio::test]
async fn postgres_rag_missing_document_delete_returns_false() {
    let Some(database_url) = std::env::var("TEST_DATABASE_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
    else {
        eprintln!("skipping PostgreSQL RAG integration test: TEST_DATABASE_URL is not set");
        return;
    };

    let pool: PgPool = PgPoolOptions::new()
        .max_connections(2)
        .connect(&database_url)
        .await
        .expect("connect to TEST_DATABASE_URL");
    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .expect("run migrations");

    let documents_dir = std::env::temp_dir().join(format!("rig-rag-missing-{}", Uuid::new_v4()));
    let service = PgRagService::new(pool, FakeEmbedder, documents_dir, 1000, 150, 0.3);

    assert!(
        !service
            .delete_document(Uuid::new_v4())
            .await
            .expect("deleting a random id should succeed as not found")
    );
}
