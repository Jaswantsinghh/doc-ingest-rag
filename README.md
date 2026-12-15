# doc-ingest-rag

A document-ingestion RAG service with two entry points: an **MCP server** for LLM/agent clients and a **Go gRPC gateway** for service-to-service calls. It ingests messy real-world documents (PDFs, scans, text), chunks and embeds them into a **Qdrant** vector store via **LlamaIndex**, and answers questions with citations.

Built to mirror the kind of system I build day to day: ingestion pipelines for unstructured data, retrieval done properly, and a clean API/agent surface on top.

## Architecture

```
                         ┌─────────────────────────┐
  LLM / agent client ───▶│  MCP server (Python)     │
                         │  tools: ingest, query     │
                         └───────────┬──────────────┘
                                     │
  service-to-service ──▶ ┌───────────▼──────────────┐     ┌──────────────┐
  (Go gRPC gateway) ────▶│  ingestion + RAG core     │────▶│   Qdrant     │
                         │  (LlamaIndex, FastAPI)    │     │  (vectors)   │
                         └───────────┬──────────────┘     └──────────────┘
                                     │
                                     ▼
                          ┌────────────────────┐
                          │ PostgreSQL          │
                          │ (doc + chunk meta)  │
                          └────────────────────┘
```

Two entry points share one core on purpose: the MCP server is how an agent uses this as a tool; the gRPC gateway is how another backend service calls it under load.

## What it demonstrates

- **Unstructured-data ingestion**: PDF and text loaders, layout-aware chunking, metadata capture.
- **Retrieval that works**: hybrid (dense + sparse) search and re-ranking, not just top-k cosine.
- **MCP**: an MCP server exposing `ingest_document` and `query` tools to any MCP host.
- **Polyglot backend**: Python for the AI layer, Go for the service edge (gRPC), room for a Rust ingestion worker.
- **Ops**: Docker Compose for local, K3s manifests for a real cluster, health checks and structured logging.

## Quick start

```bash
cp .env.example .env            # add an OpenAI (or local Ollama) key/endpoint
docker compose up -d qdrant postgres
pip install -r requirements.txt
python -m doc_ingest_rag.mcp_server          # start the MCP server
# or
uvicorn doc_ingest_rag.api:app --reload      # start the REST/core API
```

Ingest and query:

```bash
python -m doc_ingest_rag.ingest ./samples/report.pdf
python -m doc_ingest_rag.rag "what were the Q3 numbers?"
```

## Status

Ingestion + RAG run on **LlamaIndex** (IngestionPipeline + VectorStoreIndex) over a **Qdrant** store, exposed via MCP and REST; a hand-rolled engine is kept for comparison and selectable with `RAG_ENGINE`. Retrieval also has a **hybrid** path (dense + BM25 fused with RRF, plus an optional cross-encoder re-rank) in `hybrid.py`. A native **gRPC server** (`grpc_server.py`) exposes Ingest/Query over a protobuf contract. The Go gRPC gateway and K3s deploy are in progress, see [LEARN.md](LEARN.md) for the build plan and what each piece teaches.

## License

MIT
