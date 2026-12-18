use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::extract::multipart::{Multipart, MultipartError, MultipartRejection};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, StatusCode, header::CONTENT_TYPE};
use axum::routing::{delete, get, post};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::agent::Tutor;
use crate::config::DEFAULT_RAG_TOP_K;
pub use crate::config::MAX_RAG_TOP_K;
use crate::error::AppError;
use crate::rag::{
    DocumentMetadata, MAX_DOCUMENT_BYTES, RagError, RagService, RetrievedChunk, UploadedDocument,
};

pub const MAX_QUESTION_CHARS: usize = 4_000;
pub const MAX_BODY_BYTES: usize = 16 * 1024;
pub const MAX_MULTIPART_FIELDS: usize = 16;
pub const MAX_MULTIPART_BODY_BYTES: usize = MAX_DOCUMENT_BYTES + 64 * 1024;
pub const MAX_EXCERPT_CHARS: usize = 300;
pub const NO_RELEVANT_DOCUMENTS_ANSWER: &str = "No relevant documents found.";

pub struct AppState<T: Tutor> {
    tutor: Arc<T>,
    rag: Option<Arc<dyn RagService>>,
    timeout: Duration,
    rag_default_top_k: usize,
}

impl<T: Tutor> AppState<T> {
    pub fn new(tutor: Arc<T>, timeout: Duration) -> Self {
        Self {
            tutor,
            rag: None,
            timeout,
            rag_default_top_k: DEFAULT_RAG_TOP_K,
        }
    }

    pub fn with_rag(
        tutor: Arc<T>,
        rag: Arc<dyn RagService>,
        timeout: Duration,
        rag_default_top_k: usize,
    ) -> Self {
        Self {
            tutor,
            rag: Some(rag),
            timeout,
            rag_default_top_k,
        }
    }
}

impl<T: Tutor> Clone for AppState<T> {
    fn clone(&self) -> Self {
        Self {
            tutor: Arc::clone(&self.tutor),
            rag: self.rag.clone(),
            timeout: self.timeout,
            rag_default_top_k: self.rag_default_top_k,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct AskRequest {
    pub question: String,
}

#[derive(Debug, Serialize)]
pub struct AskResponse {
    pub answer: String,
}

#[derive(Debug, Deserialize)]
pub struct RagAskRequest {
    pub question: String,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct RagAskResponse {
    pub answer: String,
    pub citations: Vec<Citation>,
}

#[derive(Debug, Serialize)]
pub struct Citation {
    pub index: usize,
    pub document_id: Uuid,
    pub title: String,
    pub source: String,
    pub chunk_index: usize,
    pub similarity: f64,
    pub excerpt: String,
}

pub fn build_router<T: Tutor>(state: AppState<T>) -> Router {
    let json_routes = Router::new()
        .route("/ask", post(ask::<T>))
        .route("/rag/ask", post(rag_ask::<T>))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES));

    let document_routes = Router::new()
        .route(
            "/documents",
            get(list_documents::<T>).post(upload_document::<T>),
        )
        .route("/documents/{id}", delete(delete_document::<T>))
        .layer(DefaultBodyLimit::max(MAX_MULTIPART_BODY_BYTES));

    Router::new()
        .route("/health", get(health))
        .merge(json_routes)
        .merge(document_routes)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> &'static str {
    "ok"
}

async fn ask<T: Tutor>(
    State(state): State<AppState<T>>,
    payload: Result<Json<AskRequest>, JsonRejection>,
) -> Result<Json<AskResponse>, AppError> {
    let Json(payload) = payload.map_err(map_json_rejection)?;
    let question = validate_question(&payload.question)?;
    let question_chars = question.chars().count();
    let started = Instant::now();

    match tokio::time::timeout(state.timeout, state.tutor.answer(question)).await {
        Ok(Ok(answer)) => {
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                outcome = "ok",
                "ask request completed"
            );
            Ok(Json(AskResponse { answer }))
        }
        Ok(Err(error)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                failure_kind = error.kind().as_str(),
                outcome = "provider_failure",
                "ask request failed"
            );
            Err(AppError::from(error))
        }
        Err(_) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                failure_kind = "timeout",
                outcome = "timeout",
                "ask request failed"
            );
            Err(AppError::Timeout)
        }
    }
}

async fn rag_ask<T: Tutor>(
    State(state): State<AppState<T>>,
    payload: Result<Json<RagAskRequest>, JsonRejection>,
) -> Result<Json<RagAskResponse>, AppError> {
    let Json(payload) = payload.map_err(map_rag_json_rejection)?;
    let question = validate_question(&payload.question)?;
    let top_k = payload.top_k.unwrap_or(state.rag_default_top_k);
    validate_top_k(top_k)?;

    let rag = state.rag.as_ref().cloned().ok_or(AppError::Internal)?;
    let tutor = Arc::clone(&state.tutor);
    let timeout = state.timeout;
    let question_chars = question.chars().count();
    let started = Instant::now();

    let result = tokio::time::timeout(timeout, async move {
        let chunks = rag
            .retrieve(question.clone(), top_k)
            .await
            .map_err(AppError::from)?;

        if chunks.is_empty() {
            return Ok::<_, AppError>((chunks, None));
        }

        let context = build_rag_context(&chunks);
        let answer = tutor
            .answer_with_context(question, context)
            .await
            .map_err(AppError::from)?;
        Ok((chunks, Some(answer)))
    })
    .await;

    match result {
        Ok(Ok((chunks, Some(answer)))) => {
            let citations = build_citations(&chunks);
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                top_k,
                citation_count = citations.len(),
                outcome = "ok",
                "rag ask request completed"
            );
            Ok(Json(RagAskResponse { answer, citations }))
        }
        Ok(Ok((_, None))) => {
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                top_k,
                citation_count = 0,
                outcome = "no_results",
                "rag ask request completed"
            );
            Ok(Json(RagAskResponse {
                answer: NO_RELEVANT_DOCUMENTS_ANSWER.to_owned(),
                citations: Vec::new(),
            }))
        }
        Ok(Err(error)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                top_k,
                failure_kind = error.code(),
                outcome = "failure",
                "rag ask request failed"
            );
            Err(error)
        }
        Err(_) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                question_chars,
                top_k,
                failure_kind = "timeout",
                outcome = "timeout",
                "rag ask request failed"
            );
            Err(AppError::Timeout)
        }
    }
}

async fn upload_document<T: Tutor>(
    State(state): State<AppState<T>>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<(StatusCode, Json<DocumentMetadata>), AppError> {
    let rag = state.rag.as_ref().cloned().ok_or(AppError::Internal)?;
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    let mut multipart =
        multipart.map_err(|rejection| map_multipart_rejection(rejection, content_type))?;
    let document = parse_upload(&mut multipart).await?;
    let timeout = state.timeout;
    let started = Instant::now();

    match tokio::time::timeout(timeout, rag.ingest(document)).await {
        Ok(Ok(metadata)) => {
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_id = %metadata.id,
                chunk_count = metadata.chunk_count,
                outcome = "ok",
                "document upload completed"
            );
            Ok((StatusCode::CREATED, Json(metadata)))
        }
        Ok(Err(error)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                failure_kind = error.kind().as_str(),
                outcome = "failure",
                "document upload failed"
            );
            Err(AppError::from(error))
        }
        Err(_) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                failure_kind = "timeout",
                outcome = "timeout",
                "document upload failed"
            );
            Err(AppError::Timeout)
        }
    }
}

async fn list_documents<T: Tutor>(
    State(state): State<AppState<T>>,
) -> Result<Json<Vec<DocumentMetadata>>, AppError> {
    let rag = state.rag.as_ref().cloned().ok_or(AppError::Internal)?;
    let started = Instant::now();

    match tokio::time::timeout(state.timeout, rag.list_documents()).await {
        Ok(Ok(documents)) => {
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_count = documents.len(),
                outcome = "ok",
                "document list completed"
            );
            Ok(Json(documents))
        }
        Ok(Err(error)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                failure_kind = error.kind().as_str(),
                outcome = "failure",
                "document list failed"
            );
            Err(AppError::from(error))
        }
        Err(_) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                failure_kind = "timeout",
                outcome = "timeout",
                "document list failed"
            );
            Err(AppError::Timeout)
        }
    }
}

async fn delete_document<T: Tutor>(
    State(state): State<AppState<T>>,
    Path(id): Path<String>,
) -> Result<StatusCode, AppError> {
    let document_id = Uuid::parse_str(id.trim())
        .map_err(|_| AppError::InvalidRequest("document id must be a valid UUID".to_owned()))?;
    let rag = state.rag.as_ref().cloned().ok_or(AppError::Internal)?;
    let started = Instant::now();

    match tokio::time::timeout(state.timeout, rag.delete_document(document_id)).await {
        Ok(Ok(true)) => {
            tracing::info!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_id = %document_id,
                outcome = "ok",
                "document delete completed"
            );
            Ok(StatusCode::NO_CONTENT)
        }
        Ok(Ok(false)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_id = %document_id,
                failure_kind = "document_not_found",
                outcome = "not_found",
                "document delete failed"
            );
            Err(AppError::DocumentNotFound)
        }
        Ok(Err(error)) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_id = %document_id,
                failure_kind = error.kind().as_str(),
                outcome = "failure",
                "document delete failed"
            );
            Err(AppError::from(error))
        }
        Err(_) => {
            tracing::warn!(
                latency_ms = started.elapsed().as_millis() as u64,
                document_id = %document_id,
                failure_kind = "timeout",
                outcome = "timeout",
                "document delete failed"
            );
            Err(AppError::Timeout)
        }
    }
}

async fn parse_upload(multipart: &mut Multipart) -> Result<UploadedDocument, AppError> {
    let mut file: Option<(String, Vec<u8>)> = None;
    let mut title: Option<String> = None;
    let mut field_count = 0;

    while let Some(field) = multipart.next_field().await.map_err(map_multipart_error)? {
        field_count += 1;
        if field_count > MAX_MULTIPART_FIELDS {
            return Err(AppError::InvalidDocument(
                "multipart form contains too many fields".to_owned(),
            ));
        }

        let field_name = field.name().map(str::to_owned).unwrap_or_default();
        match field_name.as_str() {
            "file" => {
                if file.is_some() {
                    return Err(AppError::InvalidDocument(
                        "multipart form must contain exactly one file field".to_owned(),
                    ));
                }

                let filename = field.file_name().map(str::to_owned).ok_or_else(|| {
                    AppError::InvalidDocument("file field must include a filename".to_owned())
                })?;
                let bytes = field.bytes().await.map_err(map_multipart_error)?;

                if bytes.len() > MAX_DOCUMENT_BYTES {
                    return Err(AppError::from(RagError::document_too_large()));
                }

                file = Some((filename, bytes.to_vec()));
            }
            "title" => {
                let value = field.text().await.map_err(map_multipart_error)?;
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    title = Some(trimmed.to_owned());
                }
            }
            _ => {
                let _ = field.bytes().await.map_err(map_multipart_error)?;
            }
        }
    }

    let (filename, bytes) = file.ok_or_else(|| {
        AppError::InvalidDocument("multipart field \"file\" is required".to_owned())
    })?;

    Ok(UploadedDocument {
        filename,
        title,
        bytes,
    })
}

pub fn validate_question(question: &str) -> Result<String, AppError> {
    let trimmed = question.trim();

    if trimmed.is_empty() {
        return Err(AppError::InvalidQuestion(
            "question must not be empty".to_owned(),
        ));
    }

    if trimmed.chars().count() > MAX_QUESTION_CHARS {
        return Err(AppError::InvalidQuestion(format!(
            "question must be at most {MAX_QUESTION_CHARS} characters"
        )));
    }

    Ok(trimmed.to_owned())
}

pub fn validate_top_k(top_k: usize) -> Result<usize, AppError> {
    if !(1..=MAX_RAG_TOP_K).contains(&top_k) {
        return Err(AppError::InvalidRequest(format!(
            "top_k must be between 1 and {MAX_RAG_TOP_K}"
        )));
    }

    Ok(top_k)
}

pub fn build_rag_context(chunks: &[RetrievedChunk]) -> String {
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            let heading = chunk
                .heading
                .as_deref()
                .filter(|value| !value.is_empty())
                .map(|value| format!("\nHeading: {value}"))
                .unwrap_or_default();
            format!(
                "[{}] Title: {} | Source: {}{}\n{}",
                index + 1,
                chunk.title,
                chunk.source_filename,
                heading,
                chunk.content.trim()
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn build_citations(chunks: &[RetrievedChunk]) -> Vec<Citation> {
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| Citation {
            index: index + 1,
            document_id: chunk.document_id,
            title: chunk.title.clone(),
            source: chunk.source_filename.clone(),
            chunk_index: chunk.chunk_index,
            similarity: chunk.similarity,
            excerpt: excerpt(&chunk.content),
        })
        .collect()
}

fn excerpt(content: &str) -> String {
    let trimmed = content.trim();
    let char_count = trimmed.chars().count();
    if char_count <= MAX_EXCERPT_CHARS {
        return trimmed.to_owned();
    }

    let mut excerpt: String = trimmed.chars().take(MAX_EXCERPT_CHARS).collect();
    excerpt.push_str("...");
    excerpt
}

fn map_json_rejection(rejection: JsonRejection) -> AppError {
    map_json_rejection_with(
        rejection,
        "request body must be valid JSON with a string \"question\" field",
    )
}

fn map_rag_json_rejection(rejection: JsonRejection) -> AppError {
    map_json_rejection_with(
        rejection,
        "request body must be valid JSON with a string \"question\" field and optional integer \"top_k\"",
    )
}

fn map_json_rejection_with(rejection: JsonRejection, invalid_message: &str) -> AppError {
    match rejection.status() {
        StatusCode::PAYLOAD_TOO_LARGE => AppError::PayloadTooLarge,
        StatusCode::UNSUPPORTED_MEDIA_TYPE => {
            AppError::UnsupportedMediaType("Content-Type must be application/json".to_owned())
        }
        _ => AppError::InvalidJson(invalid_message.to_owned()),
    }
}

fn map_multipart_rejection(rejection: MultipartRejection, content_type: &str) -> AppError {
    if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return AppError::PayloadTooLarge;
    }

    let is_multipart = content_type
        .split(';')
        .next()
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("multipart/form-data"));
    if !is_multipart {
        return AppError::UnsupportedMediaType(
            "Content-Type must be multipart/form-data".to_owned(),
        );
    }

    AppError::InvalidDocument("request body must be valid multipart/form-data".to_owned())
}

fn map_multipart_error(error: MultipartError) -> AppError {
    match error.status() {
        StatusCode::PAYLOAD_TOO_LARGE => AppError::PayloadTooLarge,
        _ => AppError::InvalidDocument("malformed multipart form data".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::Mutex;

    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use axum::response::Response;
    use chrono::{DateTime, Utc};
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use crate::agent::{TutorError, TutorErrorKind};
    use crate::rag::{RagError, RagErrorKind, RagFuture};

    const TEST_BOUNDARY: &str = "RIGTESTBOUNDARY";

    #[derive(Clone)]
    struct MockTutor {
        result: Result<String, TutorError>,
        delay: Option<Duration>,
        seen_questions: Arc<Mutex<Vec<String>>>,
        seen_contexts: Arc<Mutex<Vec<String>>>,
    }

    impl MockTutor {
        fn success(answer: &str) -> Self {
            Self {
                result: Ok(answer.to_owned()),
                delay: None,
                seen_questions: Arc::new(Mutex::new(Vec::new())),
                seen_contexts: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn failure(kind: TutorErrorKind) -> Self {
            Self {
                result: Err(TutorError::new(kind)),
                delay: None,
                seen_questions: Arc::new(Mutex::new(Vec::new())),
                seen_contexts: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn delayed(mut self, delay: Duration) -> Self {
            self.delay = Some(delay);
            self
        }
    }

    impl Tutor for MockTutor {
        fn answer(
            &self,
            question: String,
        ) -> impl Future<Output = Result<String, TutorError>> + Send {
            let result = self.result.clone();
            let delay = self.delay;
            let seen_questions = Arc::clone(&self.seen_questions);

            async move {
                seen_questions.lock().unwrap().push(question);
                if let Some(delay) = delay {
                    tokio::time::sleep(delay).await;
                }
                result
            }
        }

        fn answer_with_context(
            &self,
            question: String,
            context: String,
        ) -> impl Future<Output = Result<String, TutorError>> + Send {
            let result = self.result.clone();
            let delay = self.delay;
            let seen_questions = Arc::clone(&self.seen_questions);
            let seen_contexts = Arc::clone(&self.seen_contexts);

            async move {
                seen_questions.lock().unwrap().push(question);
                seen_contexts.lock().unwrap().push(context);
                if let Some(delay) = delay {
                    tokio::time::sleep(delay).await;
                }
                result
            }
        }
    }

    #[derive(Clone)]
    struct MockRagService {
        ingest_result: Result<DocumentMetadata, RagError>,
        documents: Vec<DocumentMetadata>,
        delete_result: Result<bool, RagError>,
        retrieve_result: Result<Vec<RetrievedChunk>, RagError>,
        ingest_delay: Option<Duration>,
        retrieve_delay: Option<Duration>,
        seen_ingested: Arc<Mutex<Vec<UploadedDocument>>>,
        seen_queries: Arc<Mutex<Vec<(String, usize)>>>,
        seen_deletes: Arc<Mutex<Vec<Uuid>>>,
    }

    impl MockRagService {
        fn empty() -> Self {
            Self {
                ingest_result: Ok(sample_metadata()),
                documents: Vec::new(),
                delete_result: Ok(false),
                retrieve_result: Ok(Vec::new()),
                ingest_delay: None,
                retrieve_delay: None,
                seen_ingested: Arc::new(Mutex::new(Vec::new())),
                seen_queries: Arc::new(Mutex::new(Vec::new())),
                seen_deletes: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn with_documents(documents: Vec<DocumentMetadata>) -> Self {
            Self {
                documents,
                ..Self::empty()
            }
        }

        fn with_retrieved(chunks: Vec<RetrievedChunk>) -> Self {
            Self {
                retrieve_result: Ok(chunks),
                ..Self::empty()
            }
        }

        fn with_retrieve_error(error: RagError) -> Self {
            Self {
                retrieve_result: Err(error),
                ..Self::empty()
            }
        }

        fn with_ingest_result(result: Result<DocumentMetadata, RagError>) -> Self {
            Self {
                ingest_result: result,
                ..Self::empty()
            }
        }

        fn deleting(found: bool) -> Self {
            Self {
                delete_result: Ok(found),
                ..Self::empty()
            }
        }

        fn with_ingest_delay(mut self, delay: Duration) -> Self {
            self.ingest_delay = Some(delay);
            self
        }

        fn with_retrieve_delay(mut self, delay: Duration) -> Self {
            self.retrieve_delay = Some(delay);
            self
        }
    }

    impl RagService for MockRagService {
        fn ingest(
            &self,
            document: UploadedDocument,
        ) -> RagFuture<'_, Result<DocumentMetadata, RagError>> {
            let result = self.ingest_result.clone();
            let delay = self.ingest_delay;
            let seen = Arc::clone(&self.seen_ingested);

            Box::pin(async move {
                seen.lock().unwrap().push(document);
                if let Some(delay) = delay {
                    tokio::time::sleep(delay).await;
                }
                result
            })
        }

        fn list_documents(&self) -> RagFuture<'_, Result<Vec<DocumentMetadata>, RagError>> {
            let documents = self.documents.clone();
            Box::pin(async move { Ok(documents) })
        }

        fn delete_document(&self, id: Uuid) -> RagFuture<'_, Result<bool, RagError>> {
            let result = self.delete_result.clone();
            let seen = Arc::clone(&self.seen_deletes);
            Box::pin(async move {
                seen.lock().unwrap().push(id);
                result
            })
        }

        fn retrieve(
            &self,
            query: String,
            limit: usize,
        ) -> RagFuture<'_, Result<Vec<RetrievedChunk>, RagError>> {
            let result = self.retrieve_result.clone();
            let delay = self.retrieve_delay;
            let seen = Arc::clone(&self.seen_queries);
            Box::pin(async move {
                seen.lock().unwrap().push((query, limit));
                if let Some(delay) = delay {
                    tokio::time::sleep(delay).await;
                }
                result
            })
        }
    }

    fn sample_metadata() -> DocumentMetadata {
        DocumentMetadata {
            id: Uuid::from_u128(1),
            title: "Rust Notes".to_owned(),
            source_filename: "rust.md".to_owned(),
            chunk_count: 2,
            created_at: fixed_time(),
        }
    }

    fn fixed_time() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-01-02T03:04:05Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    fn sample_chunk() -> RetrievedChunk {
        RetrievedChunk {
            document_id: Uuid::from_u128(1),
            title: "Rust Notes".to_owned(),
            source_filename: "rust.md".to_owned(),
            chunk_index: 0,
            heading: Some("Rust > Ownership".to_owned()),
            content: "Ownership prevents data races and keeps memory safe.".to_owned(),
            similarity: 0.91,
        }
    }

    fn test_router(tutor: MockTutor, timeout: Duration) -> Router {
        build_router(AppState::new(Arc::new(tutor), timeout))
    }

    fn rag_test_router(tutor: MockTutor, rag: MockRagService, timeout: Duration) -> Router {
        let rag: Arc<dyn RagService> = Arc::new(rag);
        build_router(AppState::with_rag(
            Arc::new(tutor),
            rag,
            timeout,
            DEFAULT_RAG_TOP_K,
        ))
    }

    fn post_ask(body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/ask")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap()
    }

    fn post_json(uri: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap()
    }

    fn post_document(filename: &str, title: Option<&str>, content: &[u8]) -> Request<Body> {
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{TEST_BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");

        if let Some(title) = title {
            body.extend_from_slice(
                format!(
                    "--{TEST_BOUNDARY}\r\nContent-Disposition: form-data; name=\"title\"\r\n\r\n{title}\r\n"
                )
                .as_bytes(),
            );
        }

        body.extend_from_slice(format!("--{TEST_BOUNDARY}--\r\n").as_bytes());

        Request::builder()
            .method("POST")
            .uri("/documents")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={TEST_BOUNDARY}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    fn post_title_only(title: &str) -> Request<Body> {
        let body = format!(
            "--{TEST_BOUNDARY}\r\nContent-Disposition: form-data; name=\"title\"\r\n\r\n{title}\r\n--{TEST_BOUNDARY}--\r\n"
        );
        Request::builder()
            .method("POST")
            .uri("/documents")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={TEST_BOUNDARY}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    async fn send_json(app: Router, request: Request<Body>) -> (StatusCode, Value) {
        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value = serde_json::from_slice(&bytes).unwrap();
        (status, value)
    }

    async fn send_text(app: Router, request: Request<Body>) -> (StatusCode, String) {
        let response: Response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    async fn send_status(app: Router, request: Request<Body>) -> (StatusCode, Vec<u8>) {
        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, bytes.to_vec())
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));
        let request = Request::builder()
            .uri("/health")
            .body(Body::empty())
            .unwrap();

        let (status, body) = send_text(app, request).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "ok");
    }

    #[tokio::test]
    async fn ask_returns_answer_and_trims_question() {
        let tutor = MockTutor::success("Ownership prevents data races.");
        let seen_questions = Arc::clone(&tutor.seen_questions);
        let app = test_router(tutor, Duration::from_secs(2));

        let (status, body) = send_json(
            app,
            post_ask(&json!({"question": "  Explain ownership  "}).to_string()),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"answer": "Ownership prevents data races."}));
        assert_eq!(
            seen_questions.lock().unwrap().as_slice(),
            ["Explain ownership"]
        );
    }

    #[tokio::test]
    async fn malformed_json_returns_bad_request() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));

        let (status, body) = send_json(app, post_ask("{not json")).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_json");
    }

    #[tokio::test]
    async fn missing_content_type_returns_unsupported_media_type() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));
        let request = Request::builder()
            .method("POST")
            .uri("/ask")
            .body(Body::from(r#"{"question":"hello"}"#))
            .unwrap();

        let (status, body) = send_json(app, request).await;

        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], "unsupported_media_type");
    }

    #[tokio::test]
    async fn empty_question_returns_bad_request() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));

        let (status, body) =
            send_json(app, post_ask(&json!({"question": "   "}).to_string())).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_question");
    }

    #[tokio::test]
    async fn oversized_question_returns_bad_request() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));
        let question = "a".repeat(MAX_QUESTION_CHARS + 1);

        let (status, body) =
            send_json(app, post_ask(&json!({"question": question}).to_string())).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_question");
    }

    #[tokio::test]
    async fn oversized_body_returns_payload_too_large() {
        let app = test_router(MockTutor::success("unused"), Duration::from_secs(2));
        let question = "a".repeat(MAX_BODY_BYTES);

        let (status, body) =
            send_json(app, post_ask(&json!({"question": question}).to_string())).await;

        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
    }

    #[tokio::test]
    async fn provider_failure_returns_bad_gateway() {
        let app = test_router(
            MockTutor::failure(TutorErrorKind::Provider),
            Duration::from_secs(2),
        );

        let (status, body) = send_json(app, post_ask(r#"{"question":"hello"}"#)).await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "provider_error");
    }

    #[tokio::test]
    async fn slow_provider_returns_gateway_timeout() {
        let tutor = MockTutor::success("too late").delayed(Duration::from_millis(200));
        let app = test_router(tutor, Duration::from_millis(20));

        let (status, body) = send_json(app, post_ask(r#"{"question":"hello"}"#)).await;

        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(body["error"]["code"], "timeout");
    }

    #[tokio::test]
    async fn upload_document_returns_created_and_metadata() {
        let rag = MockRagService::empty();
        let seen_ingested = Arc::clone(&rag.seen_ingested);
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_secs(2));

        let (status, body) = send_json(
            app,
            post_document("rust.md", Some("  Rust Notes  "), b"# Ownership\nSafe."),
        )
        .await;

        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(body["id"], "00000000-0000-0000-0000-000000000001");
        assert_eq!(body["title"], "Rust Notes");
        assert_eq!(body["source_filename"], "rust.md");
        assert_eq!(body["chunk_count"], 2);
        assert_eq!(body["created_at"], "2026-01-02T03:04:05Z");

        let seen = seen_ingested.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].filename, "rust.md");
        assert_eq!(seen[0].title.as_deref(), Some("Rust Notes"));
        assert_eq!(seen[0].bytes, b"# Ownership\nSafe.");
    }

    #[tokio::test]
    async fn upload_without_file_returns_invalid_document() {
        let rag = MockRagService::empty();
        let seen_ingested = Arc::clone(&rag.seen_ingested);
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_secs(2));

        let (status, body) = send_json(app, post_title_only("Rust Notes")).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_document");
        assert!(seen_ingested.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn upload_with_non_multipart_content_type_returns_unsupported_media_type() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::empty(),
            Duration::from_secs(2),
        );
        let request = post_json("/documents", r#"{"file":"nope"}"#);

        let (status, body) = send_json(app, request).await;

        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], "unsupported_media_type");
    }

    #[tokio::test]
    async fn upload_validation_errors_map_to_api_errors() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::with_ingest_result(Err(RagError::unsupported_document_type())),
            Duration::from_secs(2),
        );
        let (status, body) = send_json(app, post_document("notes.pdf", None, b"hi")).await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], "unsupported_document_type");

        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::with_ingest_result(Err(RagError::document_too_large())),
            Duration::from_secs(2),
        );
        let (status, body) = send_json(app, post_document("notes.md", None, b"hi")).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "document_too_large");

        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::with_ingest_result(Err(RagError::embedding())),
            Duration::from_secs(2),
        );
        let (status, body) = send_json(app, post_document("notes.md", None, b"hi")).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "embedding_error");
    }

    #[tokio::test]
    async fn upload_file_over_the_limit_returns_document_too_large() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::empty(),
            Duration::from_secs(2),
        );
        let bytes = vec![b'a'; MAX_DOCUMENT_BYTES + 1];
        let (status, body) = send_json(app, post_document("big.txt", None, &bytes)).await;

        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "document_too_large");
    }

    #[tokio::test]
    async fn upload_body_over_the_multipart_limit_returns_payload_too_large() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::empty(),
            Duration::from_secs(2),
        );
        let bytes = vec![b'a'; MAX_MULTIPART_BODY_BYTES];
        let (status, body) = send_json(app, post_document("big.txt", None, &bytes)).await;

        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
    }

    #[tokio::test]
    async fn upload_timeout_returns_gateway_timeout() {
        let rag = MockRagService::empty().with_ingest_delay(Duration::from_millis(200));
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_millis(20));
        let (status, body) = send_json(app, post_document("notes.md", None, b"content")).await;

        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(body["error"]["code"], "timeout");
    }

    #[tokio::test]
    async fn list_documents_returns_metadata_array() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::with_documents(vec![sample_metadata()]),
            Duration::from_secs(2),
        );
        let request = Request::builder()
            .uri("/documents")
            .body(Body::empty())
            .unwrap();

        let (status, body) = send_json(app, request).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!([{
                "id": "00000000-0000-0000-0000-000000000001",
                "title": "Rust Notes",
                "source_filename": "rust.md",
                "chunk_count": 2,
                "created_at": "2026-01-02T03:04:05Z"
            }])
        );
    }

    #[tokio::test]
    async fn delete_document_returns_no_content() {
        let rag = MockRagService::deleting(true);
        let seen_deletes = Arc::clone(&rag.seen_deletes);
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_secs(2));
        let id = Uuid::from_u128(42);
        let request = Request::builder()
            .method("DELETE")
            .uri(format!("/documents/{id}"))
            .body(Body::empty())
            .unwrap();

        let (status, body) = send_status(app, request).await;

        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
        assert_eq!(seen_deletes.lock().unwrap().as_slice(), [id]);
    }

    #[tokio::test]
    async fn delete_missing_document_returns_not_found() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::deleting(false),
            Duration::from_secs(2),
        );
        let id = Uuid::from_u128(42);
        let request = Request::builder()
            .method("DELETE")
            .uri(format!("/documents/{id}"))
            .body(Body::empty())
            .unwrap();

        let (status, body) = send_json(app, request).await;

        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["error"]["code"], "document_not_found");
    }

    #[tokio::test]
    async fn delete_invalid_document_id_returns_bad_request() {
        let rag = MockRagService::deleting(true);
        let seen_deletes = Arc::clone(&rag.seen_deletes);
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_secs(2));
        let request = Request::builder()
            .method("DELETE")
            .uri("/documents/not-a-uuid")
            .body(Body::empty())
            .unwrap();

        let (status, body) = send_json(app, request).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_request");
        assert!(seen_deletes.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rag_ask_returns_answer_and_citations_with_context() {
        let tutor = MockTutor::success("Ownership is safe [1].");
        let seen_questions = Arc::clone(&tutor.seen_questions);
        let seen_contexts = Arc::clone(&tutor.seen_contexts);
        let rag = MockRagService::with_retrieved(vec![sample_chunk()]);
        let seen_queries = Arc::clone(&rag.seen_queries);
        let app = rag_test_router(tutor, rag, Duration::from_secs(2));

        let (status, body) = send_json(
            app,
            post_json(
                "/rag/ask",
                &json!({"question": "  Explain ownership  ", "top_k": 2}).to_string(),
            ),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["answer"], "Ownership is safe [1].");
        assert_eq!(
            body["citations"],
            json!([{
                "index": 1,
                "document_id": "00000000-0000-0000-0000-000000000001",
                "title": "Rust Notes",
                "source": "rust.md",
                "chunk_index": 0,
                "similarity": 0.91,
                "excerpt": "Ownership prevents data races and keeps memory safe."
            }])
        );
        assert_eq!(
            seen_queries.lock().unwrap().as_slice(),
            &[("Explain ownership".to_owned(), 2)]
        );
        assert_eq!(
            seen_questions.lock().unwrap().as_slice(),
            ["Explain ownership"]
        );
        let contexts = seen_contexts.lock().unwrap();
        assert_eq!(contexts.len(), 1);
        assert!(contexts[0].contains("[1] Title: Rust Notes | Source: rust.md"));
        assert!(contexts[0].contains("Heading: Rust > Ownership"));
        assert!(contexts[0].contains("Ownership prevents data races"));
    }

    #[tokio::test]
    async fn rag_ask_uses_default_top_k_and_returns_deterministic_no_results() {
        let tutor = MockTutor::success("should not be called");
        let seen_questions = Arc::clone(&tutor.seen_questions);
        let rag = MockRagService::empty();
        let seen_queries = Arc::clone(&rag.seen_queries);
        let app = rag_test_router(tutor, rag, Duration::from_secs(2));

        let (status, body) = send_json(
            app,
            post_json("/rag/ask", r#"{"question":"What is ownership?"}"#),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["answer"], NO_RELEVANT_DOCUMENTS_ANSWER);
        assert_eq!(body["citations"], json!([]));
        assert_eq!(
            seen_queries.lock().unwrap().as_slice(),
            &[("What is ownership?".to_owned(), DEFAULT_RAG_TOP_K)]
        );
        assert!(seen_questions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rag_ask_rejects_invalid_top_k() {
        for top_k in [0, MAX_RAG_TOP_K + 1] {
            let rag = MockRagService::with_retrieved(vec![sample_chunk()]);
            let seen_queries = Arc::clone(&rag.seen_queries);
            let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_secs(2));

            let (status, body) = send_json(
                app,
                post_json(
                    "/rag/ask",
                    &json!({"question": "Explain ownership", "top_k": top_k}).to_string(),
                ),
            )
            .await;

            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(body["error"]["code"], "invalid_request");
            assert!(seen_queries.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn rag_ask_malformed_json_and_oversized_body_are_rejected() {
        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::empty(),
            Duration::from_secs(2),
        );
        let (status, body) = send_json(app, post_json("/rag/ask", "{bad")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_json");

        let app = rag_test_router(
            MockTutor::success("unused"),
            MockRagService::empty(),
            Duration::from_secs(2),
        );
        let question = "a".repeat(MAX_BODY_BYTES);
        let (status, body) = send_json(
            app,
            post_json("/rag/ask", &json!({"question": question}).to_string()),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
    }

    #[tokio::test]
    async fn rag_ask_embedding_failure_returns_bad_gateway() {
        let tutor = MockTutor::success("unused");
        let seen_questions = Arc::clone(&tutor.seen_questions);
        let app = rag_test_router(
            tutor,
            MockRagService::with_retrieve_error(RagError::embedding()),
            Duration::from_secs(2),
        );

        let (status, body) = send_json(
            app,
            post_json("/rag/ask", r#"{"question":"Explain ownership"}"#),
        )
        .await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "embedding_error");
        assert!(seen_questions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rag_ask_provider_failure_returns_bad_gateway() {
        let app = rag_test_router(
            MockTutor::failure(TutorErrorKind::Provider),
            MockRagService::with_retrieved(vec![sample_chunk()]),
            Duration::from_secs(2),
        );

        let (status, body) = send_json(
            app,
            post_json("/rag/ask", r#"{"question":"Explain ownership"}"#),
        )
        .await;

        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "provider_error");
    }

    #[tokio::test]
    async fn rag_ask_timeout_returns_gateway_timeout() {
        let tutor = MockTutor::success("too late").delayed(Duration::from_millis(200));
        let app = rag_test_router(
            tutor,
            MockRagService::with_retrieved(vec![sample_chunk()]),
            Duration::from_millis(20),
        );

        let (status, body) = send_json(
            app,
            post_json("/rag/ask", r#"{"question":"Explain ownership"}"#),
        )
        .await;

        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(body["error"]["code"], "timeout");
    }

    #[tokio::test]
    async fn rag_ask_retrieval_timeout_returns_gateway_timeout() {
        let rag = MockRagService::empty().with_retrieve_delay(Duration::from_millis(200));
        let app = rag_test_router(MockTutor::success("unused"), rag, Duration::from_millis(20));

        let (status, body) = send_json(
            app,
            post_json("/rag/ask", r#"{"question":"Explain ownership"}"#),
        )
        .await;

        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(body["error"]["code"], "timeout");
    }

    #[test]
    fn validate_question_accepts_and_trims_valid_input() {
        assert_eq!(validate_question("  hi  ").unwrap(), "hi");
    }

    #[test]
    fn validate_question_rejects_empty_input() {
        assert!(matches!(
            validate_question(" \n\t "),
            Err(AppError::InvalidQuestion(_))
        ));
    }

    #[test]
    fn validate_question_enforces_max_length() {
        let ok = "a".repeat(MAX_QUESTION_CHARS);
        assert_eq!(
            validate_question(&ok).unwrap().chars().count(),
            MAX_QUESTION_CHARS
        );

        let too_long = "a".repeat(MAX_QUESTION_CHARS + 1);
        assert!(matches!(
            validate_question(&too_long),
            Err(AppError::InvalidQuestion(_))
        ));
    }

    #[test]
    fn validate_top_k_enforces_bounds() {
        assert_eq!(validate_top_k(1).unwrap(), 1);
        assert_eq!(validate_top_k(MAX_RAG_TOP_K).unwrap(), MAX_RAG_TOP_K);
        assert!(matches!(
            validate_top_k(0),
            Err(AppError::InvalidRequest(_))
        ));
        assert!(matches!(
            validate_top_k(MAX_RAG_TOP_K + 1),
            Err(AppError::InvalidRequest(_))
        ));
    }

    #[test]
    fn excerpts_truncate_on_character_boundaries() {
        let long = "🙂".repeat(MAX_EXCERPT_CHARS + 10);
        let shortened = excerpt(&long);
        assert_eq!(shortened.chars().count(), MAX_EXCERPT_CHARS + 3);
        assert!(shortened.ends_with("..."));
        assert_eq!(excerpt("  short  "), "short");
    }

    #[test]
    fn rag_error_kind_strings_are_stable() {
        assert_eq!(RagErrorKind::InvalidDocument.as_str(), "invalid_document");
        assert_eq!(
            RagErrorKind::UnsupportedDocumentType.as_str(),
            "unsupported_document_type"
        );
        assert_eq!(
            RagErrorKind::DocumentTooLarge.as_str(),
            "document_too_large"
        );
        assert_eq!(RagErrorKind::EmbeddingProvider.as_str(), "embedding_error");
        assert_eq!(RagErrorKind::Database.as_str(), "database_error");
        assert_eq!(RagErrorKind::Storage.as_str(), "storage_error");
    }
}
