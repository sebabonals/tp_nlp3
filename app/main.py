"""API FastAPI: análisis, datos de mercado, métricas y resultados de la evaluación.

Control de acceso:
- `API_KEYS`: claves que pueden consultar (header `X-API-Key`; en /docs, botón Authorize).
- `NOTIFY_API_KEYS`: subconjunto que además puede disparar la acción final (webhook).
- Los intentos con clave inválida se limitan por IP (429) para frenar la prueba de claves.
- Límites por clave separados: POST /analyze (llama al LLM) y lecturas (GET /market, /metrics, /evaluation).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from app.config import get_config, get_settings
from app.logging_utils import setup_logging
from app.monitoring import summarize
from app.orchestrator import InputRejected
from app.schemas import AnalyzeRequest, AnalyzeResponse, EvaluationResponse, EvaluationRun, MarketResponse
from app.services import Services, build_services
from app.storage import ObjectStore, StorageError
from app.tools.market_data import chart_rows, summarize_market

logger = logging.getLogger("app.api")

EVAL_PREFIX = "eval/results"
MAX_EVAL_RUNS = 100
_EVAL_KEY = re.compile(r"^eval/results/(live|offline)/([^/]+)\.json$")

# Con el header declarado como esquema de seguridad, /docs muestra el botón Authorize.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, scheme_name="API key",
                              description="Una de las claves de API_KEYS (.env).")


class RateLimiter:
    """Ventana deslizante de 60 s por clave (en memoria)."""

    def __init__(self, per_minute: int, clock=time.time):  # noqa: ANN001
        self.per_minute, self.clock = per_minute, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            if len(self._hits) > 10_000:  # evita crecer sin límite con muchas IPs o claves
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Rechaza con 413 los cuerpos más grandes que `max_body_bytes`, antes de parsearlos."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = scope["app"].state.settings.max_body_bytes
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            await self._reject(send, limit)
            return
        received = 0

        async def limited_receive() -> dict:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(send, limit)

    @staticmethod
    async def _reject(send: Any, limit: int) -> None:
        body = json.dumps({"detail": f"el cuerpo supera {limit} bytes"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


@dataclass(frozen=True)
class Principal:
    user: str
    can_notify: bool


def user_id(api_key: str) -> str:
    """Identificador estable para logs sin guardar la clave."""
    return "u_" + hashlib.sha256(api_key.encode()).hexdigest()[:10]


def _matches(key: str, keys: set[str]) -> bool:
    # Comparación en tiempo constante contra todas las claves.
    return any(hmac.compare_digest(key, k) for k in keys)


def list_eval_runs(store: ObjectStore) -> list[EvaluationRun]:
    """Corridas de eval/run_eval.py guardadas en el almacén, las más recientes primero."""
    runs = []
    for mode in ("live", "offline"):
        for key in store.list(f"{EVAL_PREFIX}/{mode}/"):
            m = _EVAL_KEY.match(key)
            if m:
                runs.append(EvaluationRun(key=key, mode=m.group(1), stamp=m.group(2)))  # type: ignore[arg-type]
    runs.sort(key=lambda r: r.stamp, reverse=True)
    return runs[:MAX_EVAL_RUNS]


def create_app(services: Services | None = None) -> FastAPI:
    settings, config = get_settings(), get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log_file = config.resolve(config.logging.app_log) if config.logging.app_log else None
        setup_logging(settings.log_level, log_file)
        if getattr(app.state, "services", None) is None:
            app.state.services = build_services(settings, config)
        s = app.state.settings
        if not s.api_key_set:
            logger.warning("API_KEYS está vacío: todas las solicitudes serán rechazadas con 401")
        modelos = ("LLM simulado" if s.llm_provider == "fake"
                   else f"analista={s.llm_main_model}, verificador={s.llm_cheap_model}")
        logger.info("API lista (proveedor=%s, %s, datos=%s, almacén=%s, claves=%d, con permiso de notificar=%d)",
                    s.llm_provider, modelos, s.data_mode, app.state.services.store.describe(),
                    len(s.api_key_set), len(s.notify_key_set))
        yield
        app.state.services.audit.close()  # espera las subidas de auditoría pendientes

    app = FastAPI(title="API Agentes BTC", version="0.3.0", lifespan=lifespan,
                  description="Sistema multiagente académico de apoyo a la decisión. No es asesoramiento financiero.")
    app.state.services = services
    app.state.settings = settings
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
    app.state.read_limiter = RateLimiter(settings.read_rate_limit_per_minute)
    app.state.auth_fail_limiter = RateLimiter(settings.auth_fail_limit_per_minute)
    app.add_middleware(BodySizeLimitMiddleware)

    def authenticate(request: Request, api_key: str | None = Security(api_key_header)) -> Principal:
        state = request.app.state
        if not api_key or not _matches(api_key, state.settings.api_key_set):
            client_ip = request.client.host if request.client else "desconocido"
            if not state.auth_fail_limiter.allow(f"ip:{client_ip}"):
                logger.warning("demasiados intentos con clave inválida desde %s", client_ip)
                raise HTTPException(status_code=429, detail="demasiados intentos con API key inválida")
            logger.info("auth rechazada")
            raise HTTPException(status_code=401, detail="API key inválida o ausente")
        return Principal(user=user_id(api_key), can_notify=_matches(api_key, state.settings.notify_key_set))

    def analyze_access(request: Request, principal: Principal = Depends(authenticate)) -> Principal:
        if not request.app.state.limiter.allow(principal.user):
            raise HTTPException(status_code=429, detail="límite de solicitudes por minuto excedido")
        return principal

    def read_access(request: Request, principal: Principal = Depends(authenticate)) -> Principal:
        if not request.app.state.read_limiter.allow(principal.user):
            raise HTTPException(status_code=429, detail="límite de lecturas por minuto excedido")
        return principal

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(body: AnalyzeRequest, request: Request, principal: Principal = Depends(analyze_access)):
        """Análisis multiagente. `telemetry` trae las métricas y el diálogo entre agentes de esta solicitud."""
        svc: Services = request.app.state.services
        try:
            return await svc.orchestrator.run(body, user=principal.user, can_notify=principal.can_notify)
        except InputRejected as exc:
            return JSONResponse(status_code=exc.status_code,
                                content={"detail": exc.reason, "rule": exc.rule, "request_id": exc.request_id})

    @app.get("/market", response_model=MarketResponse)
    async def market(request: Request, limit: int = Query(200, ge=100, le=1000, description="cantidad de velas"),
                     principal: Principal = Depends(read_access)) -> MarketResponse:
        """Velas con EMA20/50 y RSI14 para graficar, y el resumen que recibe el analista (última vela cerrada)."""
        svc: Services = request.app.state.services
        if svc.market is None:
            raise HTTPException(status_code=503, detail="no hay una fuente de datos de mercado configurada")
        mc = config.market
        try:
            df = await svc.market.fetch_klines(mc.symbol, mc.interval, limit)
            summary = summarize_market(df, mc.symbol, mc.interval)
            rows = chart_rows(df)
        except Exception as exc:  # noqa: BLE001 - el detalle queda en el log, no en la respuesta
            logger.warning("no se pudieron obtener las velas de %s: %s", mc.symbol, type(exc).__name__)
            raise HTTPException(status_code=502, detail="no se pudieron obtener los datos de mercado") from None
        label = getattr(svc.market, "label", type(svc.market).__name__)
        return MarketResponse(symbol=mc.symbol, interval=mc.interval, source=label, candles=rows,  # type: ignore[arg-type]
                              summary=summary)

    @app.get("/metrics")
    async def metrics(request: Request, principal: Principal = Depends(read_access)) -> dict[str, Any]:
        """Agregados de las últimas solicitudes (ventana en memoria del log de auditoría)."""
        svc: Services = request.app.state.services
        s = request.app.state.settings
        out = summarize(svc.audit.memory, svc.cache)
        out["storage"] = svc.store.describe()
        out["audit_upload_failures"] = svc.audit.failed_uploads
        fake = s.llm_provider == "fake"
        out["service"] = {
            "version": request.app.version,
            "llm_provider": s.llm_provider,
            "analyst_model": "simulado" if fake else s.llm_main_model,
            "verifier_model": "simulado" if fake else s.llm_cheap_model,
            "data_mode": s.data_mode,
            "audit_window": svc.audit.memory.maxlen,
            "rate_limits_per_minute": {"analyze": s.rate_limit_per_minute, "read": s.read_rate_limit_per_minute},
        }
        return out

    @app.get("/evaluation", response_model=EvaluationResponse)
    def evaluation(request: Request,
                   key: str | None = Query(None, max_length=200,
                                           description="una de las claves de `runs`; por defecto, la última live"),
                   principal: Principal = Depends(read_access)) -> EvaluationResponse:
        """Resultados de `eval/run_eval.py` guardados en el almacén de objetos (S3/MinIO)."""
        store: ObjectStore = request.app.state.services.store
        try:
            runs = list_eval_runs(store)
            if not runs:
                raise HTTPException(status_code=404, detail="todavía no hay resultados de evaluación en el almacén: "
                                                            "correr `uv run python eval/run_eval.py --mode live`")
            if key is None:
                selected = next((r for r in runs if r.mode == "live"), runs[0])
            else:
                selected = next((r for r in runs if r.key == key), None)  # solo claves listadas
                if selected is None:
                    raise HTTPException(status_code=404, detail="no existe esa corrida de evaluación")
            raw = store.get(selected.key)
        except StorageError:
            raise HTTPException(status_code=503, detail="no se pudo leer el almacén de objetos") from None
        if raw is None:
            raise HTTPException(status_code=404, detail="la corrida ya no está en el almacén")
        try:
            results = json.loads(raw)
        except ValueError:
            raise HTTPException(status_code=502, detail="el resultado guardado no es JSON válido") from None
        if not isinstance(results, dict):
            raise HTTPException(status_code=502, detail="el resultado guardado no tiene el formato esperado")
        return EvaluationResponse(runs=runs, selected=selected, results=results)

    return app


app = create_app()
