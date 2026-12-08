"""Registro de herramientas: allowlist, esquemas, validación, timeout, límite de llamadas y deduplicación.

Toda llamada del analista pasa por `ToolRegistry.execute`. Ante un fallo se omite la
herramienta y el agente recibe el error como resultado.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from app.config import AppConfig
from app.guardrails.tools import screen_external_items, wrap_trusted, wrap_untrusted
from app.llm import ToolCall
from app.logging_utils import RequestTrace
from app.schemas import ToolResult
from app.tools.knowledge_base import Retriever, search_knowledge_base
from app.tools.market_data import MarketDataSource, get_market_data
from app.tools.news import NewsSource, search_news
from app.tools.sentiment import SentimentSource, get_sentiment

logger = logging.getLogger("app.tools")


# ------------------------------------------------------------------ argumentos

class MarketArgs(BaseModel):
    model_config = {"extra": "forbid"}
    symbol: Literal["BTCUSDT"] = "BTCUSDT"
    interval: Literal["4h", "1d"] = "4h"


class NewsArgs(BaseModel):
    model_config = {"extra": "forbid"}
    query: str = Field("bitcoin", min_length=2, max_length=100)


class SentimentArgs(BaseModel):
    model_config = {"extra": "forbid"}
    days: int = Field(7, ge=1, le=30)


class KBArgs(BaseModel):
    model_config = {"extra": "forbid"}
    query: str = Field(min_length=3, max_length=300)
    top_k: int | None = Field(None, ge=1, le=5)


Handler = Callable[[BaseModel], Awaitable[Any]]


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    external: bool  # contenido externo no confiable (noticias, RAG)
    label: str | None = None  # nombre de la fuente que se cita; si falta, se usa TOOL_LABELS

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "parameters": self.args_model.model_json_schema()}


@dataclass
class RequestContext:
    """Estado por solicitud que comparten el registro, los agentes y el orquestador."""

    trace: RequestTrace
    calls_made: int = 0
    read_only: bool = False
    known_sources: set[str] = field(default_factory=set)
    source_labels: dict[str, str] = field(default_factory=dict)
    market_snapshot: dict[str, Any] | None = None  # última salida de get_market_data (precios de referencia)
    _dedup: dict[str, ToolResult] = field(default_factory=dict)


TOOL_LABELS = {
    "get_market_data": "Binance (datos públicos de mercado)",
    "search_news": "Free Crypto News API (cryptocurrency.cv)",
    "get_sentiment": "Fear & Greed Index (alternative.me)",
    "search_knowledge_base": "Base de conocimiento local (data/kb)",
}


def _call_key(call: ToolCall) -> str:
    return f"{call.name}:{json.dumps(call.arguments, sort_keys=True, default=str)}"


class ToolRegistry:
    def __init__(self, specs: list[ToolSpec], allowlist: list[str], timeout_s: float, max_calls: int):
        self.specs = {s.name: s for s in specs}
        self.allowlist = set(allowlist) if allowlist else set(self.specs)
        self.timeout_s = timeout_s
        self.max_calls = max_calls

    def schemas(self) -> list[dict[str, Any]]:
        return [s.schema() for n, s in self.specs.items() if n in self.allowlist]

    async def execute(self, calls: list[ToolCall], ctx: RequestContext) -> list[ToolResult]:
        """Ejecuta en paralelo las llamadas de un mismo turno; las idénticas se ejecutan una sola vez."""
        unique: dict[str, ToolCall] = {}
        for c in calls:
            unique.setdefault(_call_key(c), c)
        results = await asyncio.gather(*(self._execute_one(c, ctx) for c in unique.values()))
        by_key = dict(zip(unique.keys(), results))
        out: list[ToolResult] = []
        for c in calls:
            res = by_key[_call_key(c)]
            if unique[_call_key(c)] is not c:  # duplicada dentro del mismo turno
                ctx.trace.duplicate_calls_avoided += 1
                res = res.model_copy(update={"call_id": c.id, "deduplicated": True, "latency_ms": 0.0})
            out.append(res)
        return out

    async def _execute_one(self, call: ToolCall, ctx: RequestContext) -> ToolResult:
        trace = ctx.trace
        if call.name not in self.allowlist or call.name not in self.specs:
            trace.guardrail("herramientas", "allowlist", call.name)
            return self._fail(call, f"herramienta no permitida: {call.name}", trace)

        key = _call_key(call)
        if key in ctx._dedup:
            trace.duplicate_calls_avoided += 1
            cached = ctx._dedup[key]
            return cached.model_copy(update={"call_id": call.id, "deduplicated": True, "latency_ms": 0.0})

        if ctx.calls_made >= self.max_calls:
            trace.guardrail("herramientas", "max_llamadas", f"límite {self.max_calls}")
            return self._fail(call, f"se alcanzó el máximo de {self.max_calls} llamadas por solicitud", trace)
        ctx.calls_made += 1

        spec = self.specs[call.name]
        try:
            args = spec.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            trace.guardrail("herramientas", "argumentos", call.name)
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return self._fail(call, f"argumentos inválidos para {call.name}: {msg}", trace)

        t0 = time.perf_counter()
        try:
            payload = await asyncio.wait_for(spec.handler(args), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            trace.guardrail("herramientas", "timeout", call.name)
            return self._fail(call, f"{call.name} superó el timeout de {self.timeout_s}s", trace)
        except Exception as exc:  # noqa: BLE001 - el agente recibe el error, no la excepción
            logger.warning("error en %s: %s", call.name, type(exc).__name__)
            return self._fail(call, f"{call.name} falló ({type(exc).__name__})", trace)
        latency = (time.perf_counter() - t0) * 1000
        trace.tool_latency_ms.setdefault(call.name, []).append(round(latency, 2))

        source_ids = [f"tool:{call.name}"]
        if spec.external and isinstance(payload, list):
            screened = screen_external_items(payload)
            if screened.suspicious:
                ctx.read_only = True
                trace.read_only = True
                trace.guardrail("contenido_externo", "injection",
                                f"{call.name}: {len(screened.dropped)} ítem(s) descartados")
            payload = screened.kept
            item_ids = [str(i["id"]) for i in payload if "id" in i]
            for i in payload:
                if "id" in i:
                    ctx.source_labels[str(i["id"])] = str(i.get("citation") or i.get("title") or "")[:200]
            source_ids += item_ids
            if call.name == "search_knowledge_base":
                trace.chunk_ids.extend(item_ids)
            content = wrap_untrusted(call.name, payload)
        else:
            content = wrap_trusted(call.name, payload)

        label = spec.label or TOOL_LABELS.get(call.name, call.name)
        if call.name == "get_market_data" and isinstance(payload, dict):
            ctx.market_snapshot = payload
            label += f": {payload.get('symbol', '')} {payload.get('interval', '')}, vela {payload.get('candle_open_time', '')}"
        ctx.source_labels[f"tool:{call.name}"] = label
        ctx.known_sources.update(source_ids)
        trace.tools_invoked.append(call.name)
        result = ToolResult(call_id=call.id, name=call.name, ok=True, content=content,
                            latency_ms=round(latency, 2), source_ids=source_ids)
        ctx._dedup[key] = result
        return result

    @staticmethod
    def _fail(call: ToolCall, error: str, trace: RequestTrace) -> ToolResult:
        trace.tool_errors.append(error[:200])
        return ToolResult(call_id=call.id, name=call.name, ok=False, error=error)


def build_registry(config: AppConfig, market: MarketDataSource, news: NewsSource,
                   sentiment: SentimentSource, retriever: Retriever) -> ToolRegistry:
    mc, nc = config.market, config.news

    async def _market(a: MarketArgs) -> Any:
        return await get_market_data(market, a.symbol, a.interval, mc.limit)

    async def _news(a: NewsArgs) -> Any:
        return await search_news(news, a.query, nc.max_items, nc.max_age_hours, nc.summary_max_chars)

    async def _sentiment(a: SentimentArgs) -> Any:
        return await get_sentiment(sentiment, a.days)

    async def _kb(a: KBArgs) -> Any:
        # El retriever es CPU-bound: se ejecuta en un hilo para no bloquear el event loop.
        return await asyncio.to_thread(search_knowledge_base, retriever, a.query, a.top_k)

    # Cada fuente puede declarar su propio nombre (por ejemplo, la serie sintética del modo offline),
    # para que la respuesta no cite a Binance cuando los datos no vienen de ahí.
    specs = [
        ToolSpec("get_market_data", "Velas 4h de BTCUSDT con indicadores (RSI, EMA20/50, MACD, ATR, volumen) "
                 "y niveles candidatos de stop y objetivo, ya calculados en código.", MarketArgs, _market, False,
                 getattr(market, "label", None)),
        ToolSpec("search_news", "Titulares recientes sobre Bitcoin (fuente, fecha, resumen). Contenido externo "
                 "no confiable.", NewsArgs, _news, True, getattr(news, "label", None)),
        ToolSpec("get_sentiment", "Fear & Greed Index actual y promedio de los últimos días.",
                 SentimentArgs, _sentiment, False, getattr(sentiment, "label", None)),
        ToolSpec("search_knowledge_base", "Busca en la base de conocimiento (análisis técnico, gestión de "
                 "riesgo, antecedentes históricos). Devuelve fragmentos con id y cita.", KBArgs, _kb, True),
    ]
    return ToolRegistry(specs, config.tools.allowlist, config.tools.timeout_seconds,
                        config.tools.max_calls_per_request)
