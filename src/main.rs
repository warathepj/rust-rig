use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use rig_learning_api::agent::RigTutor;
use rig_learning_api::config::Config;
use rig_learning_api::rag::{PgRagService, RagService, RigEmbedder};
use rig_learning_api::routes::{AppState, build_router};
use sqlx::postgres::PgPoolOptions;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    init_tracing();

    let config = Config::from_env()?;
    let pool = PgPoolOptions::new()
        .max_connections(5)
        .acquire_timeout(Duration::from_secs(5))
        .connect(config.database_url())
        .await
        .context("failed to connect to PostgreSQL (check DATABASE_URL)")?;

    sqlx::migrate!("./migrations")
        .run(&pool)
        .await
        .context("failed to run database migrations")?;

    let rag_service = PgRagService::new(
        pool,
        RigEmbedder::from_config(&config),
        config.documents_dir.clone(),
        config.rag_chunk_size,
        config.rag_chunk_overlap,
        config.rag_min_similarity,
    );
    rag_service
        .verify_embedding_dimensions(config.embedding_dimensions)
        .await
        .context("embedding configuration does not match the database schema")?;

    let rag_service: Arc<dyn RagService> = Arc::new(rag_service);
    let tutor = RigTutor::from_config(&config);
    let state = AppState::with_rag(
        Arc::new(tutor),
        rag_service,
        config.request_timeout,
        config.rag_top_k,
    );
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", config.port))
        .await
        .with_context(|| format!("failed to bind port {}", config.port))?;

    tracing::info!(
        port = config.port,
        model = %config.model_name,
        embedding_model = %config.embedding_model,
        embedding_dimensions = config.embedding_dimensions,
        rag_top_k = config.rag_top_k,
        "Rig Learning Chat API started"
    );

    axum::serve(listener, app).await.context("server error")?;
    Ok(())
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}
