"""MCP server exposing the ingestion + RAG core as tools.

Run: python -m doc_ingest_rag.mcp_server
Any MCP host (Claude Desktop, an agent runtime) can then call `ingest_document`
and `query` as tools.
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .engine import answer_query, ingest_document

mcp = FastMCP("doc-ingest-rag")


@mcp.tool()
def ingest(path: str) -> dict:
    """Ingest a PDF or text file into the vector store. Returns an ingestion report."""
    return ingest_document(path)


@mcp.tool()
def query(question: str, top_k: int = 5) -> dict:
    """Answer a question from ingested documents, with source citations."""
    return answer_query(question, top_k=top_k)


if __name__ == "__main__":
    mcp.run()
