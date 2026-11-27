"""Small command-line helpers."""

from __future__ import annotations

import argparse

from .config import get_settings
from .logging_config import configure_logging


def ingest_main(argv: list[str] | None = None) -> int:
    """Ingest ``CORPUS_DIR`` into Qdrant: ``python -m rag_platform.cli --reset``."""
    from .container import build_service

    parser = argparse.ArgumentParser(description="Ingest the document corpus into the vector store.")
    parser.add_argument("--reset", action="store_true", help="Drop and rebuild the chunk collection.")
    parser.add_argument("--force-new-version", action="store_true", help="Invalidate cached answers.")
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    rep = build_service(settings).ingest(reset=args.reset, force_new_version=args.force_new_version)
    print(
        f"Ingested {rep.documents} documents -> {rep.chunks} chunks. corpus_version={rep.corpus_version} "
        f"(changed={rep.version_changed}, cache entries purged={rep.cache_entries_purged})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(ingest_main())
