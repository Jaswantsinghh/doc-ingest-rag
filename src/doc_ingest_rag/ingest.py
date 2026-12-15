"""CLI: python -m doc_ingest_rag.ingest <path-to-pdf-or-txt>"""
from __future__ import annotations

import json
import sys

from .engine import ingest_document


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m doc_ingest_rag.ingest <file>")
        raise SystemExit(1)
    for path in sys.argv[1:]:
        print(json.dumps(ingest_document(path), indent=2))


if __name__ == "__main__":
    main()
