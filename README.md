# Rig Learning Chat API

A small REST API for asking Rust questions and asking questions grounded in your own Markdown/text documents. It is built with [Axum](https://github.com/tokio-rs/axum), [Rig](https://rig.rs/), OpenRouter, and PostgreSQL with pgvector.

The first agent is intentionally single-purpose: a concise Thai-speaking Rust tutor.

## Requirements

- Rust **1.97.1+** (the minimum required by Rig 0.47.2; this project was tested with Rust 1.100.1)
- Docker and Docker Compose, if running in containers or running PostgreSQL locally
- An [OpenRouter API key](https://openrouter.ai/keys)

## Configuration

Copy `.env.example` to `.env` and set the required values:

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes | — | OpenRouter API key. Never commit this value. |
| `MODEL_NAME` | No | `openai/gpt-4o-mini` | OpenRouter completion model slug in `provider/model-name` form. |
| `PORT` | No | `3000` | HTTP port the API listens on. |
| `RUST_LOG` | No | `info` | `tracing-subscriber` log filter. |
| `REQUEST_TIMEOUT_SECS` | No | `30` | Timeout for one model/embedding/retrieval operation, in seconds. |
| `DATABASE_URL` | Yes | — | PostgreSQL connection URL. Must start with `postgres://` or `postgresql://`. |
| `POSTGRES_USER` | Compose only | `rig` | PostgreSQL user for the Compose `db` service. |
| `POSTGRES_PASSWORD` | Compose only | `rig` | PostgreSQL password for local Compose; change it for anything shared. |
| `POSTGRES_DB` | Compose only | `rig` | PostgreSQL database name for the Compose `db` service. |
| `POSTGRES_PORT` | Compose only | `5432` | Host port mapped to PostgreSQL for local runs and tests. |
| `EMBEDDING_MODEL` | No | `openai/text-embedding-3-small` | OpenRouter embedding model slug. |
| `EMBEDDING_DIMENSIONS` | No | `1536` | Embedding width. It must match the database `vector(n)` column or startup fails. |
| `RAG_TOP_K` | No | `4` | Default number of chunks retrieved for `/rag/ask`, from 1 to 10. |
| `RAG_MIN_SIMILARITY` | No | `0.3` | Minimum cosine similarity (0.0–1.0) needed for a chunk to be retrieved. |
| `RAG_CHUNK_SIZE` | No | `1000` | Maximum characters per chunk. |
| `RAG_CHUNK_OVERLAP` | No | `150` | Overlapping characters between consecutive chunks; must be smaller than `RAG_CHUNK_SIZE`. |
| `DOCUMENTS_DIR` | No | `data/documents` | Directory where uploaded original files are stored. |

The application validates environment variables at startup and exits if configuration is invalid. API keys and the database URL are never logged; `Config`'s `Debug` output redacts both. The built-in migration creates `vector(1536)`; 1536 is also the default `EMBEDDING_DIMENSIONS`.

## Run locally

Start PostgreSQL with pgvector:

```bash
docker compose up -d db
```

Then run the API (migrations and the schema/dimension check run automatically at startup):

```bash
cargo run
```

The API listens on `http://localhost:3000`.

Check health:

```bash
curl -i http://localhost:3000/health
```

```text
ok
```

Ask a Rust question without documents:

```bash
curl -X POST http://localhost:3000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Explain Rust ownership with a short example."}'
```

```json
{
  "answer": "..."
}
```

A successful `/ask` requires a valid `OPENROUTER_API_KEY`.

## RAG: documents and grounded answers

Upload a Markdown or text document:

```bash
curl -X POST http://localhost:3000/documents \
  -F "file=@docs/rust-notes.md" \
  -F "title=Rust Notes"
```

`title` is optional; if omitted or blank, the filename is used as the title. Uploads are limited to 1 MiB and accept `.md`, `.markdown`, and `.txt` files containing valid UTF-8 text.

List indexed documents:

```bash
curl http://localhost:3000/documents
```

Ask a question grounded in indexed documents:

```bash
curl -X POST http://localhost:3000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How does ownership prevent data races?","top_k":4}'
```

`top_k` is optional and defaults to `RAG_TOP_K` (maximum 10). The response includes numbered citations whose indexes correspond to the `[1]`, `[2]`, ... markers in the answer:

```json
{
  "answer": "... [1]",
  "citations": [
    {
      "index": 1,
      "document_id": "00000000-0000-0000-0000-000000000000",
      "title": "Rust Notes",
      "source": "rust-notes.md",
      "chunk_index": 0,
      "similarity": 0.873,
      "excerpt": "Ownership prevents data races because each value has a single owner..."
    }
  ]
}
```

If no chunk meets `RAG_MIN_SIMILARITY`, the model is not called and the response is deterministic:

```json
{
  "answer": "No relevant documents found.",
  "citations": []
}
```

Delete a document (its chunks are removed by cascade and its stored original file is removed):

```bash
curl -X DELETE http://localhost:3000/documents/<document-id>
```

A successful delete returns `204 No Content`. A missing document returns `404` with `document_not_found`.

### How RAG works

1. Uploads are validated and stored under `DOCUMENTS_DIR/{document-id}.{md|txt}` using a generated filename. Original filenames are metadata only; path components are rejected.
2. Markdown is split into sections by ATX headings (`#`–`######`), ignoring headings inside fenced code blocks. Each chunk stores its heading trail (for example `Rust > Ownership`); plain text has no heading metadata.
3. Long sections are split on paragraph, line, sentence, or whitespace boundaries (falling back to a Unicode character cut) within `RAG_CHUNK_SIZE`, carrying `RAG_CHUNK_OVERLAP` characters into the next chunk.
4. Each chunk is embedded from its title, heading trail, and content through OpenRouter's embedding endpoint using Rig. Vectors and chunk metadata are written in one database transaction.
5. `/rag/ask` embeds the question, searches pgvector with cosine similarity above `RAG_MIN_SIMILARITY`, and limits results to `top_k`.
6. The retrieved chunks are numbered `[1]`, `[2]`, ... in the prompt. The model is instructed to answer only from those sources and cite them; the API returns matching citation metadata and excerpts without logging document contents.

The schema uses an HNSW index with `vector_cosine_ops` over `rag_chunks.embedding`.

## API

### `GET /health`

Returns `200 OK` with the plain-text body `ok`.

### `POST /ask`

Request body:

```json
{
  "question": "Explain Rust ownership with a short example."
}
```

Limits:

- `question` must be non-empty after trimming and at most 4,000 characters.
- Request bodies are limited to 16 KiB.
- A model request times out after `REQUEST_TIMEOUT_SECS` (default 30 seconds).

### `POST /documents`

Multipart form fields:

- `file` (required): `.md`, `.markdown`, or `.txt` file up to 1 MiB.
- `title` (optional): up to 200 characters; defaults to the filename.

Returns `201 Created` with document metadata (`id`, `title`, `source_filename`, `chunk_count`, `created_at`). Multipart bodies are limited to 1 MiB plus 64 KiB of overhead.

### `GET /documents`

Returns `200 OK` with a JSON array of indexed document metadata, newest first.

### `DELETE /documents/{id}`

Deletes the document, cascades its chunks, and removes its stored file. Returns `204 No Content` or `404 document_not_found`.

### `POST /rag/ask`

Request body:

```json
{
  "question": "How does ownership work?",
  "top_k": 4
}
```

The question follows the same rules as `/ask`. `top_k` is optional and must be between 1 and 10. Returns `answer` and `citations` as shown above.

### Errors

Errors are returned as JSON with a stable error code:

```json
{
  "error": {
    "code": "invalid_question",
    "message": "question must not be empty"
  }
}
```

| Status | Code | Meaning |
|---|---|---|
| `400` | `invalid_question` | Empty or oversized question. |
| `400` | `invalid_request` | Invalid request parameter, such as `top_k` or a document ID. |
| `400` | `invalid_document` | Missing/invalid upload, empty file, invalid UTF-8, or too many fields. |
| `400` | `invalid_json` | Malformed JSON or missing/invalid fields. |
| `404` | `document_not_found` | Document does not exist. |
| `413` | `payload_too_large` | Request body exceeds the endpoint limit. |
| `413` | `document_too_large` | Uploaded file exceeds 1 MiB. |
| `415` | `unsupported_media_type` | Expected `application/json` or `multipart/form-data`. |
| `415` | `unsupported_document_type` | Document extension is not `.md`, `.markdown`, or `.txt`. |
| `502` | `provider_error` | The completion model provider failed. |
| `502` | `embedding_error` | The embedding provider failed or returned an invalid vector. |
| `504` | `timeout` | A provider or retrieval operation did not finish in time. |
| `500` | `database_error` | The document store failed. |
| `500` | `internal_error` | Unexpected internal failure. |

Requests log latency, counts, and failure categories without logging prompts, questions, document contents, API keys, or database credentials.

## Docker

Build and start both the API and PostgreSQL/pgvector:

```bash
docker compose up --build
```

Compose reads the environment variables from your shell or `.env`. The API connects to the internal `db` service using `DATABASE_URL` assembled from `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`. PostgreSQL data is kept in the `postgres_data` volume and uploaded documents in `documents_data`. The host port defaults to `3000` and maps to container port `3000`.

Test the running container:

```bash
curl http://localhost:3000/health
curl -X POST http://localhost:3000/documents \
  -F "file=@docs/rust-notes.md" \
  -F "title=Rust Notes"
curl -X POST http://localhost:3000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How does ownership work?","top_k":4}'
```

Stop containers without deleting data:

```bash
docker compose down
```

Reset the database and uploaded documents (this deletes both volumes):

```bash
docker compose down -v
```

Rebuild after code or dependency changes:

```bash
docker compose up --build --force-recreate
```

The image is multi-stage: dependencies and the binary are built in a Rust builder image with the migrations embedded, and the runtime image contains only the release binary, CA certificates, and `curl` for the Compose health check. The API runs as the non-root user `appuser` (UID 10001), owns `/app/data/documents`, and `.env` is excluded from the image via `.dockerignore`.

## Tests and quality checks

All model and embedding calls in unit/route tests use mocks, so those tests do not require an API key or network access:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

PostgreSQL integration tests are enabled when `TEST_DATABASE_URL` is set. They run migrations, index a known Markdown document with a deterministic fake embedder, verify retrieval, threshold filtering, citations' source metadata, cascade deletion, and file cleanup:

```bash
docker compose up -d db
TEST_DATABASE_URL=postgres://rig:rig@localhost:5432/rig cargo test
```

Live ingestion and RAG answers require a valid `OPENROUTER_API_KEY`. If no live key is available, provider failure paths can still be verified locally (for example, a fake key returns `502`).

## Project structure

```text
migrations/
└── 20261218000001_init.sql  # pgvector extension, documents/chunks tables, HNSW index
src/
├── agent.rs                 # Rig/OpenRouter tutor, RAG prompt, mockable Tutor boundary
├── config.rs                # Environment configuration and validation
├── error.rs                 # HTTP error status/code mapping
├── lib.rs
├── main.rs                  # Logging, config, DB migrations/startup, server
├── rag/
│   ├── chunk.rs             # Markdown/text chunking and heading metadata
│   ├── document.rs          # Upload validation
│   ├── embedding.rs         # Embedder trait and Rig/OpenRouter embedder
│   ├── mod.rs               # RAG types, errors, and RagService boundary
│   ├── service.rs           # Ingestion, retrieval, file persistence
│   └── store.rs             # SQLx pgvector repository
└── routes.rs                # Axum routes, limits, validation, timeout, tests
tests/
└── postgres_rag.rs          # Real PostgreSQL/pgvector integration tests
```
