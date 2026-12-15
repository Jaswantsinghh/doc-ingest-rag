"""CLI: python -m doc_ingest_rag.rag "your question" """
from __future__ import annotations

import json
import sys

from .engine import answer_query


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python -m doc_ingest_rag.rag "your question"')
        raise SystemExit(1)
    print(json.dumps(answer_query(" ".join(sys.argv[1:])), indent=2))


if __name__ == "__main__":
    main()
