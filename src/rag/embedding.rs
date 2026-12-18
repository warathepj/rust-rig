use rig::providers::openai::OpenAI;
use rig::providers::openrouter;

use crate::config::Config;
use crate::rag::{RagError, RagFuture};

const EMBEDDING_BATCH_SIZE: usize = 64;

pub trait Embedder: Send + Sync + 'static {
    fn dimensions(&self) -> usize;

    fn embed(&self, texts: Vec<String>) -> RagFuture<'_, Result<Vec<Vec<f32>>, RagError>>;
}

pub struct RigEmbedder {
    client: OpenAI,
    model_name: String,
    dimensions: usize,
}

impl RigEmbedder {
    pub fn from_config(config: &Config) -> Self {
        Self {
            client: openrouter::new(config.openrouter_api_key()),
            model_name: config.embedding_model.clone(),
            dimensions: config.embedding_dimensions,
        }
    }

    pub fn new(client: OpenAI, model_name: String, dimensions: usize) -> Self {
        Self {
            client,
            model_name,
            dimensions,
        }
    }
}

impl Embedder for RigEmbedder {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed(&self, texts: Vec<String>) -> RagFuture<'_, Result<Vec<Vec<f32>>, RagError>> {
        Box::pin(async move {
            if texts.is_empty() {
                return Ok(Vec::new());
            }

            let model = self
                .client
                .embedding(&self.model_name, Some(self.dimensions));
            let mut vectors = Vec::with_capacity(texts.len());

            for batch in texts.chunks(EMBEDDING_BATCH_SIZE) {
                let response = model.call(batch.to_vec()).await.map_err(|_| {
                    tracing::warn!("embedding provider request failed");
                    RagError::embedding()
                })?;

                if response.embeddings.len() != batch.len() {
                    tracing::warn!(
                        expected = batch.len(),
                        actual = response.embeddings.len(),
                        "embedding provider returned an unexpected number of vectors"
                    );
                    return Err(RagError::embedding());
                }

                for embedding in response.embeddings {
                    let vector: Vec<f32> = embedding
                        .vec
                        .into_iter()
                        .map(|value| value as f32)
                        .collect();

                    if vector.len() != self.dimensions {
                        tracing::warn!(
                            expected = self.dimensions,
                            actual = vector.len(),
                            "embedding provider returned a vector with an unexpected dimension"
                        );
                        return Err(RagError::embedding());
                    }

                    if vector.iter().any(|value| !value.is_finite())
                        || vector.iter().all(|&value| value == 0.0)
                    {
                        tracing::warn!("embedding provider returned an invalid vector");
                        return Err(RagError::embedding());
                    }

                    vectors.push(vector);
                }
            }

            Ok(vectors)
        })
    }
}
