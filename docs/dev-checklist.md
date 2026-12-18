## Rig + Rust + Docker Development Checklist

### 1. Local environment
- [ ] Install Rust via `rustup`
- [ ] Confirm toolchain: `rustc --version` and `cargo --version`
- [ ] Install Docker Desktop or Docker Engine
- [ ] Confirm Docker works: `docker --version`
- [ ] Confirm Compose works: `docker compose version`
- [ ] Create a Git repository
- [ ] Add `.gitignore` for `.env`, `target/`, editor files, and local volumes

### 2. Project bootstrap
- [ ] Create the project: `cargo new rig-learning-api`
- [ ] Define the initial goal: chat API, RAG, tool-calling agent, or all three
- [ ] Add dependencies: `rig`, `tokio`, `axum`, `serde`, `anyhow`, `dotenvy`
- [ ] Pin or review dependency versions in `Cargo.toml`
- [ ] Run `cargo build`
- [ ] Run `cargo fmt`
- [ ] Run `cargo clippy -- -D warnings`

### 3. Configuration and secrets
- [ ] Create `.env.example` with required variable names only
- [ ] Create a local `.env` containing actual values
- [ ] Ensure `.env` is listed in `.gitignore`
- [ ] Configure `OPENAI_API_KEY` or the selected model-provider key
- [ ] Add optional settings: `PORT`, `RUST_LOG`, `MODEL_NAME`
- [ ] Validate required environment variables at startup
- [ ] Never log API keys, authorization headers, or full sensitive prompts

Example:

```env
OPENAI_API_KEY=
MODEL_NAME=gpt-4o-mini
PORT=3000
RUST_LOG=info
```

### 4. Minimum API
- [ ] Add `GET /health`
- [ ] Add `POST /ask`
- [ ] Define request validation: non-empty question and size limit
- [ ] Define a JSON response structure
- [ ] Add clear error responses
- [ ] Configure request timeout
- [ ] Add structured application logging
- [ ] Test endpoints using `curl`, Bruno, Postman, or Insomnia

Suggested request:

```json
{
  "question": "Explain Rust ownership with a short example."
}
```

Suggested response:

```json
{
  "answer": "..."
}
```

### 5. Rig integration
- [ ] Create a provider client from environment configuration
- [ ] Choose a model name through config, not hard-coded code
- [ ] Create an agent with a focused system prompt
- [ ] Keep the first agent single-purpose, such as “Rust Tutor”
- [ ] Handle model-provider failures gracefully
- [ ] Set maximum prompt/request size
- [ ] Log latency and failure type, without logging secrets
- [ ] Verify one successful prompt before adding more features

### 6. Docker
- [ ] Add a `.dockerignore`
- [ ] Use a multi-stage `Dockerfile`
- [ ] Use a release build in the final image
- [ ] Include CA certificates in the runtime image
- [ ] Expose the API port
- [ ] Pass API keys at runtime through environment variables
- [ ] Confirm that `.env` is not copied into the image
- [ ] Build the image successfully
- [ ] Run the container and test `/health`
- [ ] Test `/ask` from outside the container

Commands:

```bash
docker compose up --build
curl http://localhost:3000/health
```

### 7. Docker Compose
- [ ] Add an `api` service
- [ ] Map host port `3000` to container port `3000`
- [ ] Read environment variables from the shell or `.env`
- [ ] Add `restart: unless-stopped` only when appropriate
- [ ] Add a health check
- [ ] Plan volumes only when adding persistent services such as PostgreSQL or Qdrant

### 8. Tests
- [ ] Unit-test request validation
- [ ] Unit-test error mapping
- [ ] Test `/health`
- [ ] Test malformed JSON on `/ask`
- [ ] Test empty questions
- [ ] Test model-provider error handling
- [ ] Mock the LLM boundary where practical
- [ ] Run `cargo test` in local development and CI

### 9. Code quality and documentation
- [ ] Run `cargo fmt --check`
- [ ] Run `cargo clippy -- -D warnings`
- [ ] Add a README with setup and run instructions
- [ ] Document required environment variables
- [ ] Document API endpoints and sample requests
- [ ] Explain how to stop and rebuild containers
- [ ] Record the supported Rust version
- [ ] Keep commits small and descriptive

### 10. Before adding RAG
- [ ] Confirm the base chat API works reliably
- [ ] Decide the document types to support: Markdown, text, PDF, HTML
- [ ] Decide where documents are stored
- [ ] Choose an embedding model
- [ ] Choose a vector store, such as PostgreSQL with pgvector or Qdrant
- [ ] Add document chunking with metadata
- [ ] Add retrieval limits and relevance thresholds
- [ ] Return source citations with answers
- [ ] Test answers with known documents and expected facts

### 11. Before deploying
- [ ] Use production environment variables or a secret manager
- [ ] Enable HTTPS through a reverse proxy or platform
- [ ] Set request body limits and timeouts
- [ ] Add basic rate limiting
- [ ] Add authentication if the API is not public
- [ ] Add monitoring, error tracking, and logs
- [ ] Review container image size and vulnerability scans
- [ ] Confirm API keys are never present in source code, Git history, or Docker image layers
- [ ] Define a spending limit or quota for the LLM provider