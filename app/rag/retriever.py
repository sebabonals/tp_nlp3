"""Retriever híbrido: BM25 + vectorial + RRF + cross-encoder.

Cada etapa se activa por separado para evaluar las cuatro configuraciones:
solo vectorial, solo BM25, híbrida e híbrida + reranking.

El índice vectorial es una matriz numpy en memoria (búsqueda exacta por coseno: con
decenas o miles de fragmentos es más rápida que un índice aproximado). Se persiste como
objeto `.npz` en el almacén S3/MinIO, identificado por una huella del modelo y de los
fragmentos: si la base de conocimiento cambia, se recalcula. No se escribe nada en disco.
sentence-transformers se importa de forma diferida.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import AppConfig, RagConfig
from app.rag.documents import load_kb, make_chunks, tokenize
from app.rag.model_store import ensure_ephemeral_hf_home, materialized_model
from app.schemas import Chunk
from app.storage import MemoryObjectStore, ObjectStore

logger = logging.getLogger("app.rag")


# ------------------------------------------------------------------ interfaces

class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class VectorStore(Protocol):
    def add(self, ids: list[str], embeddings: np.ndarray, metadatas: list[dict], documents: list[str]) -> None: ...
    def query(self, embedding: np.ndarray, k: int) -> list[str]: ...
    def count(self) -> int: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


def pick_device() -> str:
    """mps en Apple Silicon si está disponible; si no, CPU."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001 - torch puede no estar instalado
        pass
    return "cpu"


class SentenceTransformerEmbedder:
    def __init__(self, model_name_or_path: str, device: str | None = None):
        ensure_ephemeral_hf_home()
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name_or_path, device=device or pick_device())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class CrossEncoderReranker:
    def __init__(self, model_name_or_path: str, device: str | None = None):
        ensure_ephemeral_hf_home()
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name_or_path, device=device or pick_device())

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], show_progress_bar=False)]


class InMemoryVectorStore:
    """Índice vectorial en memoria (coseno exacto con numpy), serializable a bytes `.npz`."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.matrix: np.ndarray | None = None

    def add(self, ids, embeddings, metadatas, documents) -> None:  # noqa: ANN001
        emb = np.asarray(embeddings, dtype=float)
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        self.ids.extend(ids)
        self.matrix = emb if self.matrix is None else np.vstack([self.matrix, emb])

    def query(self, embedding, k: int) -> list[str]:  # noqa: ANN001
        if self.matrix is None:
            return []
        q = np.asarray(embedding, dtype=float).ravel()
        q = q / max(np.linalg.norm(q), 1e-12)
        sims = self.matrix @ q
        return [self.ids[i] for i in np.argsort(-sims)[:k]]

    def count(self) -> int:
        return len(self.ids)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        matrix = self.matrix if self.matrix is not None else np.zeros((0, 0))
        np.savez_compressed(buf, ids=np.array(self.ids, dtype=str), matrix=matrix.astype(np.float32))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "InMemoryVectorStore":
        # allow_pickle=False: el archivo solo puede contener arreglos, nunca objetos Python.
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            store = cls()
            store.ids = [str(i) for i in npz["ids"]]
            store.matrix = npz["matrix"].astype(float) if npz["matrix"].size else None
        return store


def index_fingerprint(model_id: str, chunks: list[Chunk], rag: RagConfig) -> str:
    """Huella del índice: cambia si cambia el modelo, la fragmentación o el texto de algún fragmento."""
    payload = json.dumps({"model": model_id, "max_tokens": rag.max_tokens_chunk, "overlap": rag.overlap,
                          "chunks": [[c.id, c.text] for c in chunks]}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_or_build_index(object_store: ObjectStore, prefix: str, embedder: "Embedder", model_id: str,
                        chunks: list[Chunk], rag: RagConfig, force: bool = False) -> tuple[InMemoryVectorStore, str, bool]:
    """Carga el índice desde el almacén o lo calcula y lo sube. Devuelve (índice, clave, se_cargó)."""
    key = f"{prefix.rstrip('/')}/{index_fingerprint(model_id, chunks, rag)}.npz"
    if not force:
        data = object_store.get(key)
        if data is not None:
            vs = InMemoryVectorStore.from_bytes(data)
            if vs.ids == [c.id for c in chunks]:
                logger.info("índice vectorial cargado desde %s (%s)", object_store.describe(), key)
                return vs, key, True
            logger.warning("el índice %s no coincide con los fragmentos; se recalcula", key)
    vs = InMemoryVectorStore()
    VectorStage(embedder, vs).index(chunks)
    object_store.put(key, vs.to_bytes(), "application/octet-stream")
    logger.info("índice vectorial calculado y guardado en %s (%s)", object_store.describe(), key)
    return vs, key, False


# ------------------------------------------------------------------ etapas

class BM25Stage:
    def __init__(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        self.index = BM25Okapi([tokenize(c.text + " " + c.title) for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.index.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [self.ids[i] for i in order if scores[i] > 0]


class VectorStage:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder, self.store = embedder, store

    def index(self, chunks: list[Chunk]) -> None:
        emb = self.embedder.encode([c.text for c in chunks])
        metas = [{"doc_id": c.doc_id, "source": c.source, "date": c.date, "type": c.content_type} for c in chunks]
        self.store.add([c.id for c in chunks], emb, metas, [c.text for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        return self.store.query(self.embedder.encode([query])[0], k)


def rrf_combine(*ranked_lists: list[str], k: float = 60.0) -> list[str]:
    """Reciprocal Rank Fusion (igual que raglib/fusion.py)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1.0)
    return [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


@dataclass
class StageFlags:
    use_bm25: bool = True
    use_vector: bool = True
    use_rerank: bool = True

    @property
    def name(self) -> str:
        if self.use_bm25 and self.use_vector:
            return "hibrida+rerank" if self.use_rerank else "hibrida"
        base = "bm25" if self.use_bm25 else "vectorial"
        return base + ("+rerank" if self.use_rerank else "")


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], cfg: RagConfig, vector: VectorStage | None = None,
                 reranker: Reranker | None = None):
        self.cfg = cfg
        self.chunks = {c.id: c for c in chunks}
        self.bm25 = BM25Stage(chunks) if chunks else None
        self.vector = vector
        self.reranker = reranker
        self._warned: set[str] = set()

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    @property
    def default_flags(self) -> StageFlags:
        return StageFlags(self.cfg.use_bm25, self.cfg.use_vector, self.cfg.use_rerank)

    def candidates(self, query: str, flags: StageFlags) -> list[str]:
        k = self.cfg.top_retrieve
        lists: list[list[str]] = []
        if flags.use_bm25 and self.bm25 is not None:
            lists.append(self.bm25.search(query, k))
        if flags.use_vector:
            if self.vector is None:
                self._warn_once("vector", "etapa vectorial pedida pero no disponible; se omite")
            else:
                lists.append(self.vector.search(query, k))
        if not lists:
            return []
        fused = rrf_combine(*lists, k=self.cfg.rrf_k) if len(lists) > 1 else lists[0]
        return [cid for cid in fused if cid in self.chunks][:k]

    def _cap_per_doc(self, ids: list[str], limit: int) -> list[str]:
        seen: dict[str, int] = {}
        out: list[str] = []
        for cid in ids:
            doc = self.chunks[cid].doc_id
            if seen.get(doc, 0) >= self.cfg.per_doc_cap:
                continue
            seen[doc] = seen.get(doc, 0) + 1
            out.append(cid)
            if len(out) >= limit:
                break
        return out

    def retrieve(self, query: str, top_k: int | None = None, flags: StageFlags | None = None) -> list[Chunk]:
        flags = flags or self.default_flags
        top_k = top_k or self.cfg.top_final
        cands = self._cap_per_doc(self.candidates(query, flags), self.cfg.top_retrieve)
        scores: dict[str, float] = {cid: 1.0 / (i + 1) for i, cid in enumerate(cands)}
        if flags.use_rerank and self.reranker is not None and cands:
            ce = self.reranker.score(query, [self.chunks[c].text for c in cands])
            scores = dict(zip(cands, ce))
            cands = sorted(cands, key=lambda c: scores[c], reverse=True)
            if self.cfg.min_rerank_score is not None:
                # Umbral de relevancia: no se entregan fragmentos que el cross-encoder considera irrelevantes.
                cands = [c for c in cands if scores[c] >= self.cfg.min_rerank_score]
        elif flags.use_rerank:
            self._warn_once("rerank", "reranking pedido pero no hay cross-encoder; se usa el orden de fusión")
        return [self.chunks[c].model_copy(update={"score": round(float(scores[c]), 4)}) for c in cands[:top_k]]


def build_retriever(config: AppConfig, object_store: ObjectStore | None = None, embedder: Embedder | None = None,
                    reranker: Reranker | None = None, load_models: bool = True,
                    force_reindex: bool = False) -> HybridRetriever:
    """Arma el retriever desde data/kb/. Modelos e índice salen del almacén de objetos (sin disco).

    Si un modelo no se puede cargar, esa etapa queda desactivada y el sistema sigue con BM25.
    """
    rag = config.rag
    object_store = object_store or MemoryObjectStore()
    chunks = make_chunks(load_kb(config.resolve(rag.kb_dir)), rag.max_tokens_chunk, rag.overlap)
    vector: VectorStage | None = None
    if rag.use_vector:
        try:
            model_id = f"{type(embedder).__name__}" if embedder is not None else \
                f"{rag.embedding_model}@{rag.embedding_revision}"
            if embedder is None and load_models:
                with materialized_model(rag.embedding_model, rag.embedding_revision, object_store,
                                        rag.models_prefix) as path:
                    embedder = SentenceTransformerEmbedder(path)
            if embedder is not None:
                vs, _, _ = load_or_build_index(object_store, rag.index_prefix, embedder, model_id, chunks, rag,
                                               force=force_reindex)
                vector = VectorStage(embedder, vs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("no se pudo inicializar la etapa vectorial (%s: %s); queda solo BM25",
                           type(exc).__name__, str(exc)[:150])
            vector = None
    if rag.use_rerank and reranker is None and load_models:
        try:
            with materialized_model(rag.reranker_model, rag.reranker_revision, object_store,
                                    rag.models_prefix) as path:
                reranker = CrossEncoderReranker(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("no se pudo cargar el cross-encoder (%s: %s); sin reranking",
                           type(exc).__name__, str(exc)[:150])
    return HybridRetriever(chunks, rag, vector=vector, reranker=reranker)
