"""Documentos de la base de conocimiento: front matter, normalización y fragmentación.

La fragmentación por ventana de tokens con solapamiento está adaptada de
Teoria1/Codigo/RAG/raglib/documents.py (material de la materia).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.schemas import Chunk

# Números con decimales primero ("1.5", "0,618") para que BM25 los trate como un término exacto.
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_SOFT_HYPH = re.compile("­")
_HARD_HYPH = re.compile(r"(\w)-\n(\w)")


@dataclass
class KBDocument:
    doc_id: str
    title: str
    source: str
    date: str
    content_type: str
    text: str


def tokenize(text: str) -> list[str]:
    return [t.replace(",", ".") for t in _TOKEN_RE.findall((text or "").lower())]


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").replace(" ", " ")
    t = _SOFT_HYPH.sub("", t)
    t = _HARD_HYPH.sub(r"\1\2", t)
    return re.sub(r"\s+", " ", t).strip()


def chunk_text(text: str, max_tokens: int = 200, overlap: int = 60) -> list[str]:
    """Divide el texto normalizado en ventanas de `max_tokens` con `overlap` tokens de solapamiento."""
    if max_tokens <= 0 or not 0 <= overlap < max_tokens:
        raise ValueError("se requiere max_tokens > 0 y 0 <= overlap < max_tokens")
    text = normalize(text)
    tokens = list(_TOKEN_RE.finditer(text))
    if not tokens:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        left = 0 if start == 0 else tokens[start].start()
        right = tokens[end].start() if end < len(tokens) else len(text)
        chunks.append(text[left:right].strip())
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def parse_markdown(path: Path) -> KBDocument:
    raw = path.read_text(encoding="utf-8")
    meta: dict = {}
    m = _FRONT_MATTER.match(raw)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        raw = raw[m.end():]
    return KBDocument(
        doc_id=str(meta.get("id") or path.stem),
        title=str(meta.get("title") or path.stem),
        source=str(meta.get("source") or path.name),
        date=str(meta.get("date") or ""),
        content_type=str(meta.get("type") or "conocimiento"),
        text=raw,
    )


def load_kb(kb_dir: Path) -> list[KBDocument]:
    docs = [parse_markdown(p) for p in sorted(kb_dir.glob("*.md"))]
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("ids de documento duplicados en la base de conocimiento")
    return docs


def make_chunks(docs: list[KBDocument], max_tokens: int = 200, overlap: int = 60) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        for i, text in enumerate(chunk_text(d.text, max_tokens, overlap)):
            out.append(Chunk(
                id=f"{d.doc_id}::{i}", doc_id=d.doc_id, text=text, source=d.source,
                date=d.date, content_type=d.content_type, title=d.title,
            ))
    return out
