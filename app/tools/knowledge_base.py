"""search_knowledge_base: interfaz del agente al RAG híbrido."""

from __future__ import annotations

from typing import Any, Protocol

from app.schemas import Chunk


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int | None = None) -> list[Chunk]: ...


def search_knowledge_base(retriever: Retriever, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """Devuelve fragmentos con cita [fuente, fecha]. El texto se marca como dato no confiable aguas arriba."""
    return [
        {
            "id": c.id,
            "title": c.title,
            "citation": f"[{c.source}, {c.date}]" if c.date else f"[{c.source}]",
            "content_type": c.content_type,
            "text": c.text,
            "score": c.score,
        }
        for c in retriever.retrieve(query, top_k=top_k)
    ]
