"""Logging con niveles a archivo y log de auditoría JSONL por solicitud."""

from __future__ import annotations

import json
import logging
import logging.handlers
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from app.storage import ObjectStore

logger = logging.getLogger("app")

# Campos que nunca se escriben en el log de auditoría.
_FORBIDDEN_KEYS = {"api_key", "llm_api_key", "authorization", "x-api-key", "text", "content", "document"}
_MAX_STR = 300


def setup_logging(level: str = "INFO", log_file: Path | None = None, max_bytes: int = 5_000_000,
                  backups: int = 3) -> None:
    """Logger de la app con niveles, a consola y a archivo rotativo.

    Los warnings de Python también se registran (logger `py.warnings`), en lugar de ir sueltos a stderr.
    """
    root = logging.getLogger("app")
    root.setLevel(level.upper())
    if root.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.handlers.RotatingFileHandler(log_file, maxBytes=max_bytes,
                                                                 backupCount=backups, encoding="utf-8"))
        except OSError:
            root.warning("No se pudo abrir el archivo de log %s; se usa solo consola.", log_file)
    logging.captureWarnings(True)
    py_warnings = logging.getLogger("py.warnings")
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
        py_warnings.addHandler(h)


def _sanitize(value: Any) -> Any:
    """Recorta strings largos y elimina claves sensibles o de contenido completo."""
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items() if k.lower() not in _FORBIDDEN_KEYS}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, str) and len(value) > _MAX_STR:
        return value[:_MAX_STR] + "…"
    return value


@dataclass
class LLMCallRecord:
    agent: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


@dataclass
class RequestTrace:
    """Acumula las métricas de una solicitud a lo largo de las etapas."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    user: str = "anon"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stage_latency_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    tools_invoked: list[str] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)
    duplicate_calls_avoided: int = 0
    tool_latency_ms: dict[str, list[float]] = field(default_factory=dict)  # por herramienta, una entrada por llamada
    chunk_ids: list[str] = field(default_factory=list)
    cited_sources: list[str] = field(default_factory=list)  # fuentes que cita la propuesta aprobada
    dialogue: list[dict[str, Any]] = field(default_factory=list)  # pasos entre analista, chequeo y verificador
    guardrails: list[dict[str, str]] = field(default_factory=list)
    read_only: bool = False
    rounds: int = 0
    heuristic_rejections: int = 0
    halted_early: bool = False
    decision: str = "sin_recomendacion"
    status: str = "pending"
    cached: bool = False
    notified: bool = False
    total_latency_ms: float = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.stage_latency_ms[name] = round(self.stage_latency_ms.get(name, 0.0) + elapsed, 2)

    def guardrail(self, point: str, rule: str, detail: str = "") -> None:
        """Registra un guardrail activado."""
        self.guardrails.append({"point": point, "rule": rule, "detail": detail[:_MAX_STR]})
        logger.info("guardrail %s/%s activado: %s", point, rule, detail[:120])

    def turn(self, agent: str, event: str, rnd: int | None = None, **detail: Any) -> None:
        """Registra un paso del diálogo entre agentes. `rnd` por defecto es la ronda actual."""
        step = {"round": self.rounds if rnd is None else rnd, "agent": agent, "event": event}
        step.update({k: v for k, v in detail.items() if v not in (None, "", [])})
        self.dialogue.append(step)

    @property
    def total_tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.llm_calls)

    def to_record(self) -> dict[str, Any]:
        rec = asdict(self)
        rec["total_tokens"] = self.total_tokens
        return _sanitize(rec)


class AuditLogger:
    """Auditoría por solicitud: un objeto JSON en el almacén (S3/MinIO) y una ventana en memoria.

    La subida corre en un hilo aparte para no sumar latencia a la respuesta. Si falla, se avisa
    por el log de la app y el registro queda en la ventana en memoria (que alimenta /metrics).
    `close()` espera a que terminen las subidas pendientes (se llama al apagar la API).
    """

    def __init__(self, store: "ObjectStore | None" = None, prefix: str = "audit/requests", memory_size: int = 1000,
                 background: bool = True):
        self.store = store
        self.prefix = prefix.rstrip("/")
        self.memory: deque[dict[str, Any]] = deque(maxlen=memory_size)
        self.failed_uploads = 0
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit") \
            if store is not None and background else None

    def key_for(self, record: dict[str, Any]) -> str:
        ts = datetime.fromisoformat(record["timestamp"])
        return f"{self.prefix}/{ts:%Y/%m/%d}/{ts:%H%M%S}_{record['request_id']}.json"

    def write(self, trace: RequestTrace) -> None:
        record = trace.to_record()
        self.memory.append(record)
        if self.store is None:
            return
        if self._executor is not None:
            self._executor.submit(self._upload, record)
        else:
            self._upload(record)

    def _upload(self, record: dict[str, Any]) -> bool:
        try:
            self.store.put(self.key_for(record), json.dumps(record, ensure_ascii=False).encode("utf-8"),  # type: ignore[union-attr]
                           "application/json")
            return True
        except Exception as exc:  # noqa: BLE001 - el registro no se pierde: queda en memoria
            with self._lock:
                self.failed_uploads += 1
            logger.warning("No se pudo guardar la auditoría (%s). El evento %s queda solo en memoria.",
                           type(exc).__name__, record.get("request_id"))
            return False

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
