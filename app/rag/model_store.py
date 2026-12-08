"""Modelos de Hugging Face guardados en el almacén de objetos (S3 / MinIO).

La primera vez, el modelo se descarga de Hugging Face a una carpeta temporal y se sube a
`models/<repo>/<revision>/`. Las siguientes veces se baja desde el bucket. En los dos casos
se carga en RAM y la carpeta temporal se borra: no queda caché de modelos en el disco.

Solo se guardan configuración, tokenizador y pesos en safetensors (sin variantes onnx,
openvino, TensorFlow ni el `.bin` de PyTorch cuando hay safetensors).
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from app.storage import ObjectStore

logger = logging.getLogger("app.rag.models")

ALLOW_PATTERNS = ["*.json", "*.txt", "*.safetensors", "*.model", "pytorch_model.bin"]
IGNORE_PATTERNS = ["onnx/*", "openvino/*", "coreml/*", "*.onnx", "*.h5", "*.msgpack", "*.ot",
                   "tf_model*", "flax_model*", "rust_model*"]

Snapshot = Callable[[str, str, str], None]


def ensure_ephemeral_hf_home() -> None:
    """La caché de Hugging Face va a una carpeta temporal que se borra al salir (salvo que ya esté definida).

    Se llama justo antes de importar huggingface_hub o sentence-transformers, que leen HF_HOME al importarse.
    Los procesos que no cargan modelos (demo offline, eval offline, tests) no crean nada.
    """
    if "HF_HOME" not in os.environ:
        path = tempfile.mkdtemp(prefix="hf-home-")
        os.environ["HF_HOME"] = path
        atexit.register(shutil.rmtree, path, True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _hf_snapshot(repo_id: str, revision: str, local_dir: str) -> None:
    ensure_ephemeral_hf_home()
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, revision=revision, local_dir=local_dir,
                      allow_patterns=ALLOW_PATTERNS, ignore_patterns=IGNORE_PATTERNS)


def _model_files(root: Path) -> list[Path]:
    """Archivos del modelo, sin metadatos de descarga y sin .bin si hay safetensors."""
    files = [p for p in root.rglob("*") if p.is_file() and ".cache" not in p.relative_to(root).parts]
    if any(p.suffix == ".safetensors" for p in files):
        files = [p for p in files if p.name != "pytorch_model.bin"]
    return sorted(files)


def _safe_target(root: Path, relative: str) -> Path:
    """Evita que una clave del bucket escriba fuera de la carpeta temporal (p. ej. '../x')."""
    target = (root / relative).resolve()
    if root.resolve() not in target.parents:
        raise ValueError(f"clave de modelo fuera de la carpeta destino: {relative!r}")
    return target


@contextmanager
def materialized_model(repo_id: str, revision: str, store: ObjectStore, prefix: str = "models",
                       snapshot: Snapshot | None = None) -> Iterator[str]:
    """Deja el modelo en una carpeta temporal mientras dura el bloque `with` y después la borra."""
    base = f"{prefix.rstrip('/')}/{repo_id}/{revision}/"
    tmp = Path(tempfile.mkdtemp(prefix="modelo-"))
    try:
        keys = store.list(base)
        if keys:
            for key in keys:
                target = _safe_target(tmp, key[len(base):])
                target.parent.mkdir(parents=True, exist_ok=True)
                data = store.get(key)
                if data is None:
                    raise FileNotFoundError(key)
                target.write_bytes(data)
            logger.info("modelo %s (%s) cargado desde %s", repo_id, revision, store.describe())
        else:
            (snapshot or _hf_snapshot)(repo_id, revision, str(tmp))
            files = _model_files(tmp)
            if not files:
                raise FileNotFoundError(f"la descarga de {repo_id} no devolvió archivos")
            for path in files:
                store.put(base + path.relative_to(tmp).as_posix(), path.read_bytes())
            if any(tmp.rglob("*.safetensors")):  # que el modelo cargue los mismos pesos que se guardaron
                for path in list(tmp.rglob("pytorch_model.bin")):
                    path.unlink()
            logger.info("modelo %s (%s) descargado de Hugging Face y guardado en %s (%d archivos)",
                        repo_id, revision, store.describe(), len(files))
        yield str(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
