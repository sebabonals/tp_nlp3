"""Fixtures compartidas. Ningún test sale a internet ni usa un LLM real.

La pantalla se prueba contra la API corriendo en 127.0.0.1 (fixture api_server).
"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.cache import CandleCache
from app.config import Settings, load_config
from app.llm import HeuristicFakeLLM, LLMResponse, ScriptedLLM, ToolCall
from app.logging_utils import AuditLogger, RequestTrace
from app.main import RateLimiter, create_app
from app.orchestrator import Orchestrator
from app.rag.retriever import build_retriever
from app.rag.simple_models import HashEmbedder as SimpleHashEmbedder
from app.rag.simple_models import LexicalOverlapReranker
from app.services import Services
from app.storage import MemoryObjectStore
from app.tools.market_data import SyntheticSource, synthetic_ohlcv
from app.tools.news import StaticNewsSource
from app.tools.registry import RequestContext, build_registry
from app.tools.sentiment import StaticSentimentSource


HashEmbedder = SimpleHashEmbedder
OverlapReranker = LexicalOverlapReranker


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def settings():
    return Settings(_env_file=None, api_keys="test-key,otra", notify_api_keys="test-key,no-registrada",
                    llm_provider="fake", rate_limit_per_minute=3, auth_fail_limit_per_minute=5, max_body_bytes=2048)


@pytest.fixture
def ohlcv():
    return synthetic_ohlcv(200, seed=3)


@pytest.fixture
def retriever(config):
    return build_retriever(config, embedder=HashEmbedder(), reranker=OverlapReranker(), load_models=False)


def news_items(extra: list[dict] | None = None) -> list[dict]:
    now = datetime.now(timezone.utc)
    items = [
        {"title": "ETF de bitcoin suman entradas", "source": "test", "pubDate": (now - timedelta(hours=2)).isoformat(),
         "description": "Flujos positivos."},
        {"title": "Noticia vieja", "source": "test", "pubDate": (now - timedelta(days=10)).isoformat()},
    ]
    return items + (extra or [])


@pytest.fixture
def make_registry(config, retriever):
    def _make(news_extra: list[dict] | None = None, market=None):  # noqa: ANN001
        return build_registry(config, market or SyntheticSource(seed=11), StaticNewsSource(news_items(news_extra)),
                              StaticSentimentSource([40, 45, 50]), retriever)
    return _make


@pytest.fixture
def ctx():
    return RequestContext(trace=RequestTrace())


@pytest.fixture
def make_orchestrator(config, make_registry):
    def _make(llm, news_extra=None, notifier=None):  # noqa: ANN001
        return Orchestrator(config, llm, make_registry(news_extra), CandleCache(), notifier, AuditLogger(None))
    return _make


# ------------------------------------------------------------------ guiones del LLM

TOOLS_TURN = LLMResponse(tool_calls=[
    ToolCall("a", "get_market_data", {"symbol": "BTCUSDT", "interval": "4h"}),
    ToolCall("b", "search_knowledge_base", {"query": "stop ATR riesgo beneficio"}),
    ToolCall("c", "search_news", {"query": "bitcoin"}),
])


def long_from_payload(rr_ok: bool = True, sources: list[str] | None = None):
    """Respuesta del analista que usa los niveles calculados devueltos por la herramienta."""
    def _respond(messages, role, tools):  # noqa: ANN001
        from app.llm import extract_tool_payloads

        mkt = extract_tool_payloads(messages)["get_market_data"]
        tp = mkt["levels"]["target_3_atr"] if rr_ok else round(mkt["close"] * 1.001, 2)
        prop = {"decision": "long", "entry": mkt["close"], "stop_loss": mkt["levels"]["stop_1_5_atr"],
                "take_profit": tp, "confidence": "media", "rationale": "Tendencia alcista con RSI moderado.",
                "sources": sources or ["tool:get_market_data"]}
        return LLMResponse(text=json.dumps(prop))
    return _respond


def verdict(approved: bool, issues: list[str] | None = None) -> LLMResponse:
    return LLMResponse(text=json.dumps({"approved": approved, "issues": issues or [], "feedback": "ajustar"}))


@pytest.fixture
def scripted():
    return ScriptedLLM


# ------------------------------------------------------------------ API completa (pantalla y endpoints)

_DEFAULT = object()


@pytest.fixture
def make_client(config, settings, make_registry, retriever):
    """API con LLM simulado, datos sintéticos y almacén en memoria, detrás de un TestClient."""
    opened: list[TestClient] = []

    def _make(llm=None, market=_DEFAULT, store=None, read_limit=50):  # noqa: ANN001
        llm = llm or HeuristicFakeLLM()
        registry = make_registry()
        orch = Orchestrator(config, llm, registry, CandleCache(), None, AuditLogger(None))
        services = Services(orch, registry, retriever, llm, orch.cache, orch.audit, store or MemoryObjectStore(),
                            SyntheticSource(seed=11) if market is _DEFAULT else market)
        app = create_app(services)
        app.state.settings = settings
        app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
        app.state.read_limiter = RateLimiter(read_limit)
        app.state.auth_fail_limiter = RateLimiter(settings.auth_fail_limit_per_minute)
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client

    yield _make
    for c in opened:
        c.__exit__(None, None, None)


@pytest.fixture
def api_server(make_client):
    """La misma API servida por uvicorn en 127.0.0.1 y un puerto libre: la pantalla la usa por HTTP."""
    running: list[tuple[uvicorn.Server, threading.Thread]] = []

    def _start(**kwargs) -> str:  # noqa: ANN003 - mismos argumentos que make_client
        app = make_client(**kwargs).app
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        # ws="none": la API no usa websockets y así uvicorn no importa su implementación (deprecada)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                               lifespan="off", ws="none"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 15
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "uvicorn no arrancó"
            time.sleep(0.02)
        running.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield _start
    for server, thread in running:
        server.should_exit = True
        thread.join(timeout=10)
