"""REST surface for the core, and what the Go gRPC gateway proxies to.

Run: uvicorn doc_ingest_rag.api:app --reload
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .engine import answer_query, ingest_document

app = FastAPI(title="doc-ingest-rag")


class IngestRequest(BaseModel):
    path: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    return ingest_document(req.path)


@app.post("/query")
def query(req: QueryRequest) -> dict:
    return answer_query(req.question, top_k=req.top_k)
