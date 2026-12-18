use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::agent::{TutorError, TutorErrorKind};
use crate::rag::{RagError, RagErrorKind};

#[derive(Debug)]
pub enum AppError {
    InvalidQuestion(String),
    InvalidRequest(String),
    InvalidDocument(String),
    UnsupportedDocumentType(String),
    DocumentTooLarge(String),
    DocumentNotFound,
    InvalidJson(String),
    UnsupportedMediaType(String),
    PayloadTooLarge,
    Timeout,
    Provider,
    Embedding,
    Database,
    Internal,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Debug, Serialize)]
struct ErrorDetail {
    code: &'static str,
    message: String,
}

impl AppError {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::InvalidQuestion(_)
            | Self::InvalidRequest(_)
            | Self::InvalidDocument(_)
            | Self::InvalidJson(_) => StatusCode::BAD_REQUEST,
            Self::UnsupportedMediaType(_) | Self::UnsupportedDocumentType(_) => {
                StatusCode::UNSUPPORTED_MEDIA_TYPE
            }
            Self::PayloadTooLarge | Self::DocumentTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::DocumentNotFound => StatusCode::NOT_FOUND,
            Self::Timeout => StatusCode::GATEWAY_TIMEOUT,
            Self::Provider | Self::Embedding => StatusCode::BAD_GATEWAY,
            Self::Database | Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidQuestion(_) => "invalid_question",
            Self::InvalidRequest(_) => "invalid_request",
            Self::InvalidDocument(_) => "invalid_document",
            Self::UnsupportedDocumentType(_) => "unsupported_document_type",
            Self::DocumentTooLarge(_) => "document_too_large",
            Self::DocumentNotFound => "document_not_found",
            Self::InvalidJson(_) => "invalid_json",
            Self::UnsupportedMediaType(_) => "unsupported_media_type",
            Self::PayloadTooLarge => "payload_too_large",
            Self::Timeout => "timeout",
            Self::Provider => "provider_error",
            Self::Embedding => "embedding_error",
            Self::Database => "database_error",
            Self::Internal => "internal_error",
        }
    }

    fn message(&self) -> String {
        match self {
            Self::InvalidQuestion(message)
            | Self::InvalidRequest(message)
            | Self::InvalidDocument(message)
            | Self::UnsupportedDocumentType(message)
            | Self::DocumentTooLarge(message)
            | Self::InvalidJson(message)
            | Self::UnsupportedMediaType(message) => message.clone(),
            Self::DocumentNotFound => "document not found".to_owned(),
            Self::PayloadTooLarge => "request body is too large".to_owned(),
            Self::Timeout => "the model provider did not respond in time".to_owned(),
            Self::Provider => {
                "the model provider failed to answer; please try again later".to_owned()
            }
            Self::Embedding => "the embedding provider failed; please try again later".to_owned(),
            Self::Database => "the document store is unavailable".to_owned(),
            Self::Internal => "an unexpected error occurred".to_owned(),
        }
    }
}

impl From<TutorError> for AppError {
    fn from(error: TutorError) -> Self {
        match error.kind() {
            TutorErrorKind::Provider => Self::Provider,
            TutorErrorKind::Other => Self::Internal,
        }
    }
}

impl From<RagError> for AppError {
    fn from(error: RagError) -> Self {
        match error.kind() {
            RagErrorKind::InvalidDocument => Self::InvalidDocument(error.message().to_owned()),
            RagErrorKind::UnsupportedDocumentType => {
                Self::UnsupportedDocumentType(error.message().to_owned())
            }
            RagErrorKind::DocumentTooLarge => Self::DocumentTooLarge(error.message().to_owned()),
            RagErrorKind::EmbeddingProvider => Self::Embedding,
            RagErrorKind::Database => Self::Database,
            RagErrorKind::Storage => Self::Internal,
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let status = self.status();
        let body = ErrorResponse {
            error: ErrorDetail {
                code: self.code(),
                message: self.message(),
            },
        };
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_map_to_expected_statuses_and_codes() {
        let cases = [
            (
                AppError::InvalidQuestion("bad".to_owned()),
                StatusCode::BAD_REQUEST,
                "invalid_question",
            ),
            (
                AppError::InvalidRequest("bad".to_owned()),
                StatusCode::BAD_REQUEST,
                "invalid_request",
            ),
            (
                AppError::InvalidDocument("bad".to_owned()),
                StatusCode::BAD_REQUEST,
                "invalid_document",
            ),
            (
                AppError::UnsupportedDocumentType("bad".to_owned()),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_document_type",
            ),
            (
                AppError::DocumentTooLarge("bad".to_owned()),
                StatusCode::PAYLOAD_TOO_LARGE,
                "document_too_large",
            ),
            (
                AppError::DocumentNotFound,
                StatusCode::NOT_FOUND,
                "document_not_found",
            ),
            (
                AppError::InvalidJson("bad".to_owned()),
                StatusCode::BAD_REQUEST,
                "invalid_json",
            ),
            (
                AppError::UnsupportedMediaType("bad".to_owned()),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
            ),
            (
                AppError::PayloadTooLarge,
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
            ),
            (AppError::Timeout, StatusCode::GATEWAY_TIMEOUT, "timeout"),
            (
                AppError::Provider,
                StatusCode::BAD_GATEWAY,
                "provider_error",
            ),
            (
                AppError::Embedding,
                StatusCode::BAD_GATEWAY,
                "embedding_error",
            ),
            (
                AppError::Database,
                StatusCode::INTERNAL_SERVER_ERROR,
                "database_error",
            ),
            (
                AppError::Internal,
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
            ),
        ];

        for (error, expected_status, expected_code) in cases {
            assert_eq!(error.status(), expected_status);
            assert_eq!(error.code(), expected_code);
            assert!(!error.message().is_empty());
        }
    }

    #[test]
    fn tutor_error_kinds_map_to_api_errors() {
        let provider = AppError::from(TutorError::new(TutorErrorKind::Provider));
        assert_eq!(provider.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(provider.code(), "provider_error");

        let other = AppError::from(TutorError::new(TutorErrorKind::Other));
        assert_eq!(other.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(other.code(), "internal_error");
    }

    #[test]
    fn rag_error_kinds_map_to_api_errors() {
        let invalid = AppError::from(RagError::invalid("bad document"));
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        assert_eq!(invalid.code(), "invalid_document");
        assert_eq!(invalid.message(), "bad document");

        let unsupported = AppError::from(RagError::unsupported_document_type());
        assert_eq!(unsupported.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(unsupported.code(), "unsupported_document_type");

        let too_large = AppError::from(RagError::document_too_large());
        assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(too_large.code(), "document_too_large");

        let embedding = AppError::from(RagError::embedding());
        assert_eq!(embedding.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(embedding.code(), "embedding_error");

        let database = AppError::from(RagError::database());
        assert_eq!(database.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(database.code(), "database_error");

        let storage = AppError::from(RagError::storage());
        assert_eq!(storage.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(storage.code(), "internal_error");
        assert!(!storage.message().contains("file store"));
    }
}
