# Build plan and learning map

This project doubles as the study vehicle for the Sarvam Chanakya SDE 2 JD. Each gap technology has a concrete home in the codebase, so learning it means shipping a real piece, not reading docs in the abstract.

Work top to bottom. Each step is sized for roughly half a day.

| # | Tech | Where it lives | What "done" looks like |
|---|------|----------------|------------------------|
| 1 | **Qdrant** ✅ | `src/doc_ingest_rag/store.py` | DONE: `QdrantStore` (collection create, payload upsert, cosine search) works embedded or against a server; tested in `tests/test_qdrant_store.py`. Next: `docker compose up qdrant` and watch vectors land in the dashboard (localhost:6333/dashboard). |
| 2 | **LlamaIndex** ✅ | `src/doc_ingest_rag/llama_engine.py` | DONE: ingestion via `IngestionPipeline` (SentenceSplitter + embed -> Qdrant), query via `VectorStoreIndex.from_vector_store`; selected by `RAG_ENGINE`, with the hand-rolled `core.py` kept for comparison. Tested with MockEmbedding/MockLLM in `tests/test_llama_engine.py`. |
| 3 | **Hybrid search + re-rank** ✅ | `src/doc_ingest_rag/hybrid.py`, `retrievers.py`, `eval.py` | DONE: BM25 sparse + dense cosine, fused with Reciprocal Rank Fusion, plus an injectable cross-encoder re-rank; tested in `tests/test_hybrid.py`. Wired into composable retrievers (`retrievers.py`: dense-only vs hybrid+rerank, embedding injected so it's testable) and a measurement harness (`eval.py`: hit-rate@k + MRR, with `compare()` for before/after). `tests/test_retrievers.py` demonstrates the exact-token (ID) query that dense buries and hybrid+rerank lands at rank 1, with the MRR lift measured. Next (prod): Qdrant native sparse vectors instead of in-process BM25. |
| 4 | **gRPC** ◑ | `proto/ingest.proto`, `grpc_server.py`, `gateway/` | PYTHON SIDE DONE: stubs generated (grpcio-tools), `grpc_server.py` serves Ingest/Query over gRPC, tested in `tests/test_grpc_server.py`. REMAINING: install protoc, generate Go stubs, wire the Go gateway to call this server. |
| 5 | **Go** | `gateway/main.go` | Implement the gRPC gateway in Go: goroutine per request, context deadlines, a simple token-bucket rate limiter. |
| 6 | **Rust** (optional) | `workers/` (new) | Port the PDF-to-text extraction into a small Rust worker for speed; call it from Python over a queue. |
| 7 | **K3s** | `deploy/k3s/` | Install k3s locally, apply the manifests, expose the gateway, hit it from outside the cluster. |

## Notes to self (defend these in the screen)

- **Qdrant vs Chroma/pgvector**: same mental model (collections, payloads, HNSW); know why you would pick Qdrant (payload filtering, quantization, horizontal scale) over pgvector (one less system, transactional with your metadata).
- **Hybrid retrieval**: be able to say *why* dense-only misses exact-match terms (IDs, codes, names) and how sparse fixes it.
- **gRPC vs REST**: streaming, strict contracts via protobuf, lower overhead; the cost is tooling and browser-unfriendliness.
- **Go concurrency**: goroutines + channels + `context` for cancellation; this is the thing interviewers probe.
- **K3s**: it is K8s with the heavy bits stripped; the manifests are identical, which is the point.

Keep each step's commit message describing what you learned. That history is itself a signal.
