"""Reconstruye el índice vectorial de data/kb/ en el almacén de objetos. Uso: python -m app.rag.ingest

También deja los modelos de Hugging Face guardados en el almacén (la primera vez los
descarga de Hugging Face). No escribe nada en el disco local.
"""

from __future__ import annotations

import logging

from app.config import get_config, get_settings
from app.logging_utils import setup_logging
from app.rag.retriever import build_retriever
from app.storage import make_object_store

logger = logging.getLogger("app.rag.ingest")


def main() -> None:
    settings, config = get_settings(), get_config()
    setup_logging(settings.log_level)
    store = make_object_store(settings)
    retriever = build_retriever(config, store, force_reindex=True)
    rag = config.rag
    docs = {c.doc_id for c in retriever.chunks.values()}
    logger.info("%d documentos, %d fragmentos | vectorial: %s | reranker: %s | almacén: %s",
                len(docs), len(retriever.chunks), "sí" if retriever.vector else "no",
                "sí" if retriever.reranker else "no", store.describe())
    logger.info("índice en %s/, modelos en %s/", rag.index_prefix, rag.models_prefix)


if __name__ == "__main__":
    main()
