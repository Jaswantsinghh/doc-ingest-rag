"""gRPC servicer tests: exercise Ingest/Query handlers with the engine mocked."""
import pytest

pytest.importorskip("grpc")

from doc_ingest_rag import grpc_server, ingest_pb2 as pb


def test_query_handler_maps_result_to_proto(monkeypatch):
    monkeypatch.setattr(
        grpc_server,
        "answer_query",
        lambda q, top_k=5: {"answer": "Canberra", "sources": [{"source": "a.pdf", "score": 0.91}]},
    )
    servicer = grpc_server.DocIngestServicer()
    reply = servicer.Query(pb.QueryRequest(question="capital of Australia?", top_k=3), None)

    assert reply.answer == "Canberra"
    assert len(reply.sources) == 1
    assert reply.sources[0].source == "a.pdf"
    assert round(reply.sources[0].score, 2) == 0.91


def test_ingest_handler_maps_result_to_proto(monkeypatch):
    monkeypatch.setattr(
        grpc_server,
        "ingest_document",
        lambda path: {"doc_id": "abc123", "chunks": 7},
    )
    servicer = grpc_server.DocIngestServicer()
    reply = servicer.Ingest(pb.IngestRequest(path="/tmp/x.pdf"), None)

    assert reply.doc_id == "abc123"
    assert reply.chunks == 7
