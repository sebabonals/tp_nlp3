"""search_news: titulares recientes de la Free Crypto News API (cryptocurrency.cv).

Según la documentación del proyecto: `/api/search?q=` busca y `/api/news?limit=` devuelve lo
último. El plan anónimo limita la cantidad de artículos y el largo de los resúmenes, y pide
identificar al cliente con un User-Agent y cachear del lado del cliente (uso justo).

Minimización de datos: solo título, fuente, fecha, url y un resumen recortado. El contenido
es externo y no confiable: el registro de herramientas lo filtra y lo delimita.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Protocol

import httpx

logger = logging.getLogger("app.tools.news")

# Identificación genérica del cliente: sin datos personales.
DEFAULT_USER_AGENT = "api-agentes-btc/0.1 (proyecto academico)"
_BTC_RE = re.compile(r"\b(bitcoin|btc|xbt)\b", re.IGNORECASE)


class NewsSource(Protocol):
    async def fetch(self, query: str, limit: int) -> list[dict[str, Any]]: ...


def _extract_items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        data = data.get("articles") or data.get("data") or data.get("results") or data.get("items") or []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def is_btc_related(item: dict[str, Any]) -> bool:
    return bool(_BTC_RE.search(f"{item.get('title', '')} {item.get('description', '')}"))


class FreeCryptoNewsSource:
    """Cliente de la API con búsqueda, fallback a 'últimas noticias' y caché TTL."""

    def __init__(self, base_url: str = "https://cryptocurrency.cv", search_path: str = "/api/search",
                 latest_path: str = "/api/news", cache_ttl_s: float = 600.0,
                 user_agent: str = DEFAULT_USER_AGENT, client: httpx.AsyncClient | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.base_url = base_url.rstrip("/")
        self.search_path, self.latest_path = search_path, latest_path
        self.cache_ttl_s = cache_ttl_s
        self.headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self._client = client
        self._clock = clock
        self._cache: dict[tuple[str, int], tuple[float, list[dict[str, Any]]]] = {}

    async def _get(self, client: httpx.AsyncClient, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        resp = await client.get(f"{self.base_url}{path}", params=params, headers=self.headers)
        resp.raise_for_status()
        return _extract_items(resp.json())

    async def fetch(self, query: str, limit: int) -> list[dict[str, Any]]:
        key = (query.strip().lower(), limit)
        hit = self._cache.get(key)
        if hit and self._clock() - hit[0] < self.cache_ttl_s:
            return hit[1]
        client = self._client or httpx.AsyncClient(timeout=10)
        try:
            items: list[dict[str, Any]] = []
            try:
                items = await self._get(client, self.search_path, {"q": query, "limit": limit})
            except (httpx.HTTPError, ValueError) as exc:
                logger.info("búsqueda de noticias no disponible (%s); se usa el listado general", type(exc).__name__)
            if not items:
                latest = await self._get(client, self.latest_path, {"limit": limit})
                items = [i for i in latest if is_btc_related(i)]
        finally:
            if self._client is None:
                await client.aclose()
        self._cache[key] = (self._clock(), items)
        return items


class StaticNewsSource:
    """Fuente fija para tests, modo offline y escenarios adversariales."""

    label = "Noticias de ejemplo (modo offline, no son noticias reales)"

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    async def fetch(self, query: str, limit: int) -> list[dict[str, Any]]:
        return self.items[:limit]


def parse_date(raw: Any) -> datetime | None:
    """Acepta ISO 8601, RFC 2822 (formato RSS) y epoch en segundos o milisegundos."""
    if raw is None or raw == "":
        return None
    dt: datetime | None = None
    if isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.strip().isdigit()):
        value = float(raw)
        try:
            dt = datetime.fromtimestamp(value / 1000 if value > 1e12 else value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    else:
        text = str(raw).strip()
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                dt = parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError):
                return None
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def news_id(url: str, title: str) -> str:
    """Id estable: el mismo artículo tiene el mismo id en cualquier búsqueda."""
    return "news:" + hashlib.sha1((url or title).encode("utf-8")).hexdigest()[:10]


def normalize_news(items: list[dict[str, Any]], max_items: int, max_age_hours: int,
                   summary_max_chars: int, now: datetime | None = None) -> list[dict[str, Any]]:
    """Filtra por antigüedad, elimina duplicados y recorta campos."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        key = title.lower()
        if key in seen:
            continue
        published = parse_date(it.get("pubDate") or it.get("published_at") or it.get("publishedAt") or it.get("date"))
        if published is None or published < cutoff or published > now + timedelta(hours=1):
            continue
        seen.add(key)
        url = str(it.get("link") or it.get("url") or "")[:300]
        source = it.get("source")
        if isinstance(source, dict):  # algunas APIs devuelven {"name": ...}
            source = source.get("name")
        out.append({
            "id": news_id(url, title),
            "title": title[:200],
            "source": str(source or "desconocida")[:60],
            "published_at": published.isoformat(),
            "url": url,
            "summary": str(it.get("description") or it.get("summary") or "")[:summary_max_chars],
        })
        if len(out) >= max_items:
            break
    return out


async def search_news(source: NewsSource, query: str, max_items: int = 8, max_age_hours: int = 72,
                      summary_max_chars: int = 400) -> list[dict[str, Any]]:
    raw = await source.fetch(query, max_items * 2)
    return normalize_news(raw, max_items, max_age_hours, summary_max_chars)
