"""Persistencia en el almacén de objetos: índice vectorial, modelos y auditoría (sin disco ni red)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.logging_utils import AuditLogger, RequestTrace
from app.rag.model_store import materialized_model
from app.rag.retriever import InMemoryVectorStore, StageFlags, build_retriever, load_or_build_index
from app.rag.simple_models import HashEmbedder, LexicalOverlapReranker
from app.schemas import Chunk
from app.storage import MemoryObjectStore


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def encode(self, texts):  # noqa: ANN001
        self.calls += 1
        return super().encode(texts)


def _chunks(text_b: str = "volumen y ruptura") -> list[Chunk]:
    return [Chunk(id="a::0", doc_id="a", text="RSI 70 sobrecompra", source="s"),
            Chunk(id="b::0", doc_id="b", text=text_b, source="s")]


def test_vector_store_bytes_roundtrip():
    vs = InMemoryVectorStore()
    vs.add(["x", "y"], np.array([[1.0, 0.0], [0.0, 1.0]]), [{}, {}], ["", ""])
    back = InMemoryVectorStore.from_bytes(vs.to_bytes())
    assert back.ids == ["x", "y"] and back.query(np.array([0.9, 0.1]), 1) == ["x"]


def test_index_is_loaded_without_reembedding(config):
    store, emb = MemoryObjectStore(), CountingEmbedder()
    _, key1, loaded1 = load_or_build_index(store, "rag/index", emb, "m@v", _chunks(), config.rag)
    calls_after_build = emb.calls
    _, key2, loaded2 = load_or_build_index(store, "rag/index", emb, "m@v", _chunks(), config.rag)
    assert key1 == key2 and not loaded1 and loaded2
    assert emb.calls == calls_after_build  # la segunda vez no se recalcularon embeddings
    assert store.list("rag/index/") == [key1]


def test_fingerprint_changes_with_kb_or_model(config):
    store, emb = MemoryObjectStore(), CountingEmbedder()
    _, k1, _ = load_or_build_index(store, "rag/index", emb, "m@v", _chunks(), config.rag)
    _, k2, loaded = load_or_build_index(store, "rag/index", emb, "m@v", _chunks("texto editado"), config.rag)
    _, k3, _ = load_or_build_index(store, "rag/index", emb, "otro@v", _chunks(), config.rag)
    assert len({k1, k2, k3}) == 3 and not loaded


def test_build_retriever_persists_index_in_store(config):
    store = MemoryObjectStore()
    r1 = build_retriever(config, store, embedder=HashEmbedder(), reranker=LexicalOverlapReranker(), load_models=False)
    keys = store.list(config.rag.index_prefix + "/")
    assert len(keys) == 1
    r2 = build_retriever(config, store, embedder=HashEmbedder(), reranker=LexicalOverlapReranker(), load_models=False)
    flags = StageFlags(False, True, False)
    assert [c.id for c in r1.retrieve("RSI 70", flags=flags)] == [c.id for c in r2.retrieve("RSI 70", flags=flags)]


def _fake_snapshot(calls: list):  # noqa: ANN202
    def snapshot(repo_id, revision, local_dir):  # noqa: ANN001
        calls.append((repo_id, revision))
        root = Path(local_dir)
        (root / "1_Pooling").mkdir(parents=True)
        (root / ".cache" / "huggingface").mkdir(parents=True)
        (root / "config.json").write_text('{"x": 1}')
        (root / "1_Pooling" / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(b"pesos")
        (root / "pytorch_model.bin").write_bytes(b"duplicado")
        (root / ".cache" / "huggingface" / "meta").write_text("metadatos de descarga")
    return snapshot


def test_model_downloaded_once_then_loaded_from_store():
    store, calls = MemoryObjectStore(), []
    with materialized_model("org/modelo", "main", store, snapshot=_fake_snapshot(calls)) as path:
        first_dir = path
        assert (Path(path) / "model.safetensors").read_bytes() == b"pesos"
        assert not (Path(path) / "pytorch_model.bin").exists()  # se prefieren los safetensors
    assert not os.path.exists(first_dir)  # la carpeta temporal se borra al salir
    assert store.list("models/org/modelo/main/") == ["models/org/modelo/main/1_Pooling/config.json",
                                                     "models/org/modelo/main/config.json",
                                                     "models/org/modelo/main/model.safetensors"]
    with materialized_model("org/modelo", "main", store, snapshot=_fake_snapshot(calls)) as path:
        assert (Path(path) / "1_Pooling" / "config.json").exists()
    assert len(calls) == 1  # la segunda vez salió del almacén, no de Hugging Face


def test_model_keys_cannot_escape_temp_dir():
    store = MemoryObjectStore()
    store.put("models/org/m/main/../../../evil.txt", b"x")
    with pytest.raises(ValueError, match="fuera de la carpeta"):
        with materialized_model("org/m", "main", store):
            pass


class FailingStore(MemoryObjectStore):
    def put(self, key, data, content_type="application/octet-stream"):  # noqa: ANN001
        raise OSError("sin red")


def test_audit_uploads_one_object_per_request_in_background():
    store = MemoryObjectStore()
    audit = AuditLogger(store, prefix="audit/requests")
    traces = [RequestTrace(user="u") for _ in range(3)]
    for t in traces:
        audit.write(t)
    audit.close()  # espera las subidas pendientes
    keys = store.list("audit/requests/")
    assert len(keys) == 3 and all(k.endswith(".json") for k in keys)
    record = json.loads(store.get(keys[0]))
    assert record["user"] == "u" and "request_id" in record and len(audit.memory) == 3


def test_audit_failure_keeps_record_in_memory():
    audit = AuditLogger(FailingStore(), background=False)
    audit.write(RequestTrace())
    assert audit.failed_uploads == 1 and len(audit.memory) == 1


def test_importing_does_not_create_hf_home(monkeypatch):
    import importlib

    import app.rag.model_store as ms

    monkeypatch.delenv("HF_HOME", raising=False)
    importlib.reload(ms)
    assert "HF_HOME" not in os.environ  # solo se crea al cargar un modelo
    ms.ensure_ephemeral_hf_home()
    assert os.path.isdir(os.environ["HF_HOME"])
