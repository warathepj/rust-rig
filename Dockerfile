FROM rust:1.100-bookworm AS builder

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY migrations ./migrations

RUN cargo build --release --locked

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/target/release/rig-learning-api /app/rig-learning-api
RUN mkdir -p /app/data/documents && chown -R appuser:appuser /app/data

ENV RUST_LOG=info \
    PORT=3000
EXPOSE 3000

USER appuser

CMD ["/app/rig-learning-api"]
