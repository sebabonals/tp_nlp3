"""Composición de dependencias (fuentes de datos, retriever, LLM, registro, orquestador)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.actions.webhook import Notifier
from app.cache import CandleCache
from app.config import AppConfig, Settings
from app.llm import LLMClient, make_llm_client
from app.logging_utils import AuditLogger
from app.orchestrator import Orchestrator
from app.rag.retriever import HybridRetriever, build_retriever
from app.rag.simple_models import HashEmbedder, LexicalOverlapReranker
from app.storage import MemoryObjectStore, ObjectStore, make_object_store
from app.tools.market_data import BinanceSource, MarketDataSource, SyntheticSource
from app.tools.news import FreeCryptoNewsSource, StaticNewsSource
from app.tools.registry import ToolRegistry, build_registry
from app.tools.sentiment import FearGreedSource, StaticSentimentSource


def offline_news() -> StaticNewsSource:
    now = datetime.now(timezone.utc)
    items = [
        {"title": "Entradas netas a ETF de bitcoin por tercera semana", "source": "demo",
         "pubDate": (now - timedelta(hours=5)).isoformat(), "description": "Flujos positivos sostenidos."},
        {"title": "La dificultad de minado de Bitcoin marca un nuevo máximo", "source": "demo",
         "pubDate": (now - timedelta(hours=20)).isoformat(), "description": "El hashrate sigue en alza."},
    ]
    return StaticNewsSource(items)


@dataclass
class Services:
    orchestrator: Orchestrator
    registry: ToolRegistry
    retriever: HybridRetriever
    llm: LLMClient
    cache: CandleCache
    audit: AuditLogger
    store: ObjectStore
    market: MarketDataSource | None = None  # la misma fuente que usa el analista (GET /market la grafica)


def build_services(settings: Settings, config: AppConfig, llm: LLMClient | None = None,
                   retriever: HybridRetriever | None = None, store: ObjectStore | None = None) -> Services:
    offline = settings.data_mode == "offline"
    # Todo lo que el sistema genera va al almacén de objetos (S3/MinIO o memoria), no al disco.
    store = store or make_object_store(settings)
    if offline:
        market, news, sentiment = SyntheticSource(seed=11), offline_news(), StaticSentimentSource([58, 55, 52, 50, 49, 47, 45])
    else:
        market = BinanceSource(config.market.base_url)
        nc = config.news
        news = FreeCryptoNewsSource(nc.base_url, nc.search_path, nc.latest_path, nc.cache_ttl_seconds)
        sentiment = FearGreedSource(config.sentiment.base_url)
    if retriever is None:
        if offline:  # modelos livianos: sin descargas ni red; su índice no se persiste
            retriever = build_retriever(config, MemoryObjectStore(), embedder=HashEmbedder(),
                                        reranker=LexicalOverlapReranker(), load_models=False)
        else:
            retriever = build_retriever(config, store)
    llm = llm or make_llm_client(settings)
    registry = build_registry(config, market, news, sentiment, retriever)
    cache = CandleCache()
    audit = AuditLogger(store, prefix=config.logging.audit_prefix)
    notifier = Notifier(settings.webhook_url, settings.webhook_kind, settings.notify_max_per_hour)
    orch = Orchestrator(config, llm, registry, cache, notifier, audit)
    return Services(orch, registry, retriever, llm, cache, audit, store, market)
