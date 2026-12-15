"""Native gRPC server for the core (LEARN.md step 4, Python side).

Exposes Ingest and Query over gRPC, so another service (for example the Go
gateway) can call the core with a strict protobuf contract instead of REST.
Generated stubs live in ingest_pb2 / ingest_pb2_grpc (see Makefile `proto`).

Run: python -m doc_ingest_rag.grpc_server
"""
from __future__ import annotations

from concurrent import futures

import grpc

from . import ingest_pb2 as pb
from . import ingest_pb2_grpc as pb_grpc
from .engine import answer_query, ingest_document


class DocIngestServicer(pb_grpc.DocIngestServicer):
    def Ingest(self, request, context):  # noqa: N802 (gRPC naming)
        result = ingest_document(request.path)
        return pb.IngestReply(
            doc_id=result.get("doc_id", ""),
            chunks=int(result.get("chunks", 0)),
        )

    def Query(self, request, context):  # noqa: N802
        result = answer_query(request.question, top_k=request.top_k or 5)
        sources = [
            pb.Source(source=s.get("source", ""), score=float(s.get("score", 0.0)))
            for s in result.get("sources", [])
        ]
        return pb.QueryReply(answer=result.get("answer", ""), sources=sources)


def serve(port: int = 50051) -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pb_grpc.add_DocIngestServicer_to_server(DocIngestServicer(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"doc-ingest-rag gRPC server listening on :{port}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
