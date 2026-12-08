"""Caché en memoria con TTL hasta el cierre de la vela de 4h vigente."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

CANDLE_SECONDS = 4 * 3600


def candle_bounds(now: float, candle_seconds: int = CANDLE_SECONDS) -> tuple[int, int]:
    """Devuelve (apertura, cierre) en epoch segundos de la vela UTC que contiene `now`."""
    start = int(now // candle_seconds) * candle_seconds
    return start, start + candle_seconds


@dataclass
class _Entry:
    value: Any
    expires_at: float


class CandleCache:
    """Clave = (apertura de vela, parámetros de la consulta). Expira al cierre de la vela."""

    def __init__(self, clock: Callable[[], float] = time.time, candle_seconds: int = CANDLE_SECONDS,
                 max_entries: int = 512):
        self._clock = clock
        self._candle_seconds = candle_seconds
        self._max_entries = max_entries
        self._data: dict[tuple, _Entry] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def make_key(self, **params: Any) -> tuple:
        start, _ = candle_bounds(self._clock(), self._candle_seconds)
        return (start, tuple(sorted((k, str(v).strip().lower()) for k, v in params.items())))

    def get(self, key: tuple) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None or entry.expires_at <= self._clock():
                self._data.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return entry.value

    def set(self, key: tuple, value: Any) -> None:
        now = self._clock()
        _, end = candle_bounds(now, self._candle_seconds)
        with self._lock:
            # Purga lo vencido y respeta un tope de entradas: la memoria no crece sin límite.
            for k in [k for k, e in self._data.items() if e.expires_at <= now]:
                del self._data[k]
            self._data.pop(key, None)
            while len(self._data) >= self._max_entries:
                del self._data[next(iter(self._data))]  # la más antigua
            self._data[key] = _Entry(value=value, expires_at=end)

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
