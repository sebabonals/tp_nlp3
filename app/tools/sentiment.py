"""get_sentiment: Fear & Greed Index (alternative.me)."""

from __future__ import annotations

from typing import Any, Protocol

import httpx


class SentimentSource(Protocol):
    async def fetch(self, days: int) -> list[dict[str, Any]]: ...


class FearGreedSource:
    def __init__(self, base_url: str = "https://api.alternative.me/fng/", client: httpx.AsyncClient | None = None):
        self.base_url = base_url
        self._client = client

    async def fetch(self, days: int) -> list[dict[str, Any]]:
        client = self._client or httpx.AsyncClient(timeout=10)
        try:
            resp = await client.get(self.base_url, params={"limit": days, "format": "json"})
            resp.raise_for_status()
            return list(resp.json().get("data", []))
        finally:
            if self._client is None:
                await client.aclose()


class StaticSentimentSource:
    label = "Fear & Greed de ejemplo (modo offline, no es el índice real)"

    def __init__(self, values: list[int]):
        self.values = values

    async def fetch(self, days: int) -> list[dict[str, Any]]:
        return [{"value": str(v), "value_classification": classify(v)} for v in self.values[:days]]


def classify(value: int) -> str:
    if value < 25:
        return "Extreme Fear"
    if value < 46:
        return "Fear"
    if value < 55:
        return "Neutral"
    if value < 76:
        return "Greed"
    return "Extreme Greed"


def summarize_sentiment(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Fear & Greed devolvió datos vacíos")
    values = [int(r["value"]) for r in rows]
    return {
        "current": values[0],
        "classification": rows[0].get("value_classification") or classify(values[0]),
        "avg_7d": round(sum(values[:7]) / min(len(values), 7), 1),
        "change_vs_prev": values[0] - values[1] if len(values) > 1 else 0,
    }


async def get_sentiment(source: SentimentSource, days: int = 7) -> dict[str, Any]:
    return summarize_sentiment(await source.fetch(days))
