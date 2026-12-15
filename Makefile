.PHONY: install up down mcp api test proto

install:
	pip install -r requirements.txt

up:
	docker compose up -d qdrant postgres

down:
	docker compose down

mcp:
	python -m doc_ingest_rag.mcp_server

api:
	uvicorn doc_ingest_rag.api:app --reload --app-dir src

test:
	pytest -q

# LEARN.md step 4: needs protoc + the go/python plugins installed
proto:
	protoc --proto_path=proto \
	  --python_out=src/doc_ingest_rag/pb \
	  --go_out=gateway/pb --go-grpc_out=gateway/pb \
	  proto/ingest.proto
