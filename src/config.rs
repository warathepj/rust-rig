use std::env;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};

pub const DEFAULT_MODEL: &str = "openai/gpt-4o-mini";
pub const DEFAULT_PORT: u16 = 3000;
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_EMBEDDING_MODEL: &str = "openai/text-embedding-3-small";
pub const DEFAULT_EMBEDDING_DIMENSIONS: usize = 1536;
pub const DEFAULT_RAG_TOP_K: usize = 4;
pub const MAX_RAG_TOP_K: usize = 10;
pub const DEFAULT_RAG_MIN_SIMILARITY: f64 = 0.3;
pub const DEFAULT_RAG_CHUNK_SIZE: usize = 1000;
pub const DEFAULT_RAG_CHUNK_OVERLAP: usize = 150;
pub const DEFAULT_DOCUMENTS_DIR: &str = "data/documents";

#[derive(Clone)]
pub struct Config {
    openrouter_api_key: String,
    database_url: String,
    pub model_name: String,
    pub embedding_model: String,
    pub embedding_dimensions: usize,
    pub port: u16,
    pub request_timeout: Duration,
    pub rag_top_k: usize,
    pub rag_min_similarity: f64,
    pub rag_chunk_size: usize,
    pub rag_chunk_overlap: usize,
    pub documents_dir: PathBuf,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let openrouter_api_key = required_non_empty("OPENROUTER_API_KEY")?;
        let database_url = required_non_empty("DATABASE_URL")?;

        if !database_url.starts_with("postgres://") && !database_url.starts_with("postgresql://") {
            bail!("DATABASE_URL must be a PostgreSQL URL");
        }

        let model_name =
            optional_non_empty("MODEL_NAME").unwrap_or_else(|| DEFAULT_MODEL.to_owned());
        let embedding_model = optional_non_empty("EMBEDDING_MODEL")
            .unwrap_or_else(|| DEFAULT_EMBEDDING_MODEL.to_owned());
        let embedding_dimensions = parse_positive_usize(
            "EMBEDDING_DIMENSIONS",
            env::var("EMBEDDING_DIMENSIONS").ok(),
            DEFAULT_EMBEDDING_DIMENSIONS,
        )?;
        let port = parse_port(env::var("PORT").ok())?;
        let timeout_secs = parse_timeout_secs(env::var("REQUEST_TIMEOUT_SECS").ok())?;
        let rag_top_k = parse_bounded_usize(
            "RAG_TOP_K",
            env::var("RAG_TOP_K").ok(),
            DEFAULT_RAG_TOP_K,
            1,
            MAX_RAG_TOP_K,
        )?;
        let rag_min_similarity = parse_similarity(env::var("RAG_MIN_SIMILARITY").ok())?;
        let rag_chunk_size = parse_positive_usize(
            "RAG_CHUNK_SIZE",
            env::var("RAG_CHUNK_SIZE").ok(),
            DEFAULT_RAG_CHUNK_SIZE,
        )?;
        let rag_chunk_overlap =
            parse_chunk_overlap(env::var("RAG_CHUNK_OVERLAP").ok(), rag_chunk_size)?;
        let documents_dir = PathBuf::from(
            optional_non_empty("DOCUMENTS_DIR").unwrap_or_else(|| DEFAULT_DOCUMENTS_DIR.to_owned()),
        );

        Ok(Self {
            openrouter_api_key,
            database_url,
            model_name,
            embedding_model,
            embedding_dimensions,
            port,
            request_timeout: Duration::from_secs(timeout_secs),
            rag_top_k,
            rag_min_similarity,
            rag_chunk_size,
            rag_chunk_overlap,
            documents_dir,
        })
    }

    pub fn openrouter_api_key(&self) -> &str {
        &self.openrouter_api_key
    }

    pub fn database_url(&self) -> &str {
        &self.database_url
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("openrouter_api_key", &"[REDACTED]")
            .field("database_url", &"[REDACTED]")
            .field("model_name", &self.model_name)
            .field("embedding_model", &self.embedding_model)
            .field("embedding_dimensions", &self.embedding_dimensions)
            .field("port", &self.port)
            .field("request_timeout", &self.request_timeout)
            .field("rag_top_k", &self.rag_top_k)
            .field("rag_min_similarity", &self.rag_min_similarity)
            .field("rag_chunk_size", &self.rag_chunk_size)
            .field("rag_chunk_overlap", &self.rag_chunk_overlap)
            .field("documents_dir", &self.documents_dir)
            .finish()
    }
}

fn required_non_empty(key: &str) -> Result<String> {
    let value = env::var(key)
        .with_context(|| format!("{key} must be set"))?
        .trim()
        .to_owned();

    if value.is_empty() {
        bail!("{key} must not be empty");
    }

    Ok(value)
}

fn optional_non_empty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn parse_port(raw: Option<String>) -> Result<u16> {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return Ok(DEFAULT_PORT);
    };

    let trimmed = raw.trim();
    let port: u16 = trimmed
        .parse()
        .with_context(|| format!("PORT must be a valid port number, got {trimmed:?}"))?;

    if port == 0 {
        bail!("PORT must be greater than 0");
    }

    Ok(port)
}

fn parse_timeout_secs(raw: Option<String>) -> Result<u64> {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return Ok(DEFAULT_TIMEOUT_SECS);
    };

    let trimmed = raw.trim();
    let timeout_secs: u64 = trimmed.parse().with_context(|| {
        format!("REQUEST_TIMEOUT_SECS must be a positive integer, got {trimmed:?}")
    })?;

    if timeout_secs == 0 {
        bail!("REQUEST_TIMEOUT_SECS must be greater than 0");
    }

    Ok(timeout_secs)
}

fn parse_positive_usize(key: &str, raw: Option<String>, default: usize) -> Result<usize> {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return Ok(default);
    };

    let trimmed = raw.trim();
    let value: usize = trimmed
        .parse()
        .with_context(|| format!("{key} must be a positive integer, got {trimmed:?}"))?;

    if value == 0 {
        bail!("{key} must be greater than 0");
    }

    Ok(value)
}

fn parse_bounded_usize(
    key: &str,
    raw: Option<String>,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize> {
    let value = parse_positive_usize(key, raw, default)?;
    if !(min..=max).contains(&value) {
        bail!("{key} must be between {min} and {max}");
    }
    Ok(value)
}

fn parse_similarity(raw: Option<String>) -> Result<f64> {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return Ok(DEFAULT_RAG_MIN_SIMILARITY);
    };

    let trimmed = raw.trim();
    let value: f64 = trimmed.parse().with_context(|| {
        format!("RAG_MIN_SIMILARITY must be a number between 0.0 and 1.0, got {trimmed:?}")
    })?;

    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        bail!("RAG_MIN_SIMILARITY must be between 0.0 and 1.0");
    }

    Ok(value)
}

fn parse_chunk_overlap(raw: Option<String>, chunk_size: usize) -> Result<usize> {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return default_overlap(chunk_size);
    };

    let trimmed = raw.trim();
    let value: usize = trimmed.parse().with_context(|| {
        format!("RAG_CHUNK_OVERLAP must be a non-negative integer, got {trimmed:?}")
    })?;

    if value >= chunk_size {
        bail!("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE");
    }

    Ok(value)
}

fn default_overlap(chunk_size: usize) -> Result<usize> {
    let overlap = DEFAULT_RAG_CHUNK_OVERLAP.min(chunk_size.saturating_sub(1));
    if chunk_size <= 1 {
        return Ok(0);
    }
    Ok(overlap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_used_for_missing_values() {
        assert_eq!(parse_port(None).unwrap(), DEFAULT_PORT);
        assert_eq!(parse_port(Some("  ".to_owned())).unwrap(), DEFAULT_PORT);
        assert_eq!(parse_timeout_secs(None).unwrap(), DEFAULT_TIMEOUT_SECS);
        assert_eq!(
            parse_timeout_secs(Some(String::new())).unwrap(),
            DEFAULT_TIMEOUT_SECS
        );
        assert_eq!(
            parse_positive_usize("EMBEDDING_DIMENSIONS", None, DEFAULT_EMBEDDING_DIMENSIONS)
                .unwrap(),
            DEFAULT_EMBEDDING_DIMENSIONS
        );
        assert_eq!(
            parse_bounded_usize("RAG_TOP_K", None, DEFAULT_RAG_TOP_K, 1, MAX_RAG_TOP_K).unwrap(),
            DEFAULT_RAG_TOP_K
        );
        assert_eq!(parse_similarity(None).unwrap(), DEFAULT_RAG_MIN_SIMILARITY);
        assert_eq!(
            default_overlap(DEFAULT_RAG_CHUNK_SIZE).unwrap(),
            DEFAULT_RAG_CHUNK_OVERLAP
        );
        assert_eq!(default_overlap(100).unwrap(), 99);
        assert_eq!(default_overlap(1).unwrap(), 0);
    }

    #[test]
    fn valid_values_are_parsed() {
        assert_eq!(parse_port(Some("8080".to_owned())).unwrap(), 8080);
        assert_eq!(parse_timeout_secs(Some("45".to_owned())).unwrap(), 45);
        assert_eq!(parse_similarity(Some("0.5".to_owned())).unwrap(), 0.5);
        assert_eq!(parse_similarity(Some("0".to_owned())).unwrap(), 0.0);
        assert_eq!(parse_similarity(Some("1".to_owned())).unwrap(), 1.0);
        assert_eq!(
            parse_chunk_overlap(Some("100".to_owned()), 1000).unwrap(),
            100
        );
        assert_eq!(parse_chunk_overlap(Some("0".to_owned()), 1000).unwrap(), 0);
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(parse_port(Some("0".to_owned())).is_err());
        assert!(parse_port(Some("not-a-port".to_owned())).is_err());
        assert!(parse_timeout_secs(Some("0".to_owned())).is_err());
        assert!(parse_timeout_secs(Some("-1".to_owned())).is_err());
        assert!(parse_positive_usize("RAG_CHUNK_SIZE", Some("0".to_owned()), 1000).is_err());
        assert!(parse_bounded_usize("RAG_TOP_K", Some("11".to_owned()), 4, 1, 10).is_err());
        assert!(parse_similarity(Some("-0.1".to_owned())).is_err());
        assert!(parse_similarity(Some("1.1".to_owned())).is_err());
        assert!(parse_similarity(Some("NaN".to_owned())).is_err());
        assert!(parse_chunk_overlap(Some("1000".to_owned()), 1000).is_err());
        assert!(parse_chunk_overlap(Some("-1".to_owned()), 1000).is_err());
    }

    #[test]
    fn debug_output_redacts_secrets() {
        let config = Config {
            openrouter_api_key: "super-secret-key".to_owned(),
            database_url: "postgres://user:secret-password@localhost/db".to_owned(),
            model_name: DEFAULT_MODEL.to_owned(),
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_owned(),
            embedding_dimensions: DEFAULT_EMBEDDING_DIMENSIONS,
            port: DEFAULT_PORT,
            request_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            rag_top_k: DEFAULT_RAG_TOP_K,
            rag_min_similarity: DEFAULT_RAG_MIN_SIMILARITY,
            rag_chunk_size: DEFAULT_RAG_CHUNK_SIZE,
            rag_chunk_overlap: DEFAULT_RAG_CHUNK_OVERLAP,
            documents_dir: PathBuf::from(DEFAULT_DOCUMENTS_DIR),
        };

        let rendered = format!("{config:?}");
        assert!(rendered.contains("[REDACTED]"));
        assert!(!rendered.contains("super-secret-key"));
        assert!(!rendered.contains("secret-password"));
    }
}
