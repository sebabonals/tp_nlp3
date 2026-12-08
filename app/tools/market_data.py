"""get_market_data: velas OHLCV de Binance + indicadores calculados con pandas.

El LLM nunca calcula números: recibe los indicadores y niveles candidatos ya calculados.
Las señales se calculan sobre la última vela CERRADA: la vela en curso cambia hasta su cierre
y usarla haría que el análisis "repinte". El precio actual se informa aparte (`last_price`).
"""

from __future__ import annotations

from typing import Any, Protocol

import httpx
import numpy as np
import pandas as pd

OHLCV_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


class MarketDataSource(Protocol):
    async def fetch_klines(self, symbol: str, interval: str, limit: int) -> pd.DataFrame: ...


class BinanceSource:
    """Cliente mínimo de GET /api/v3/klines (endpoint público, sin clave)."""

    label = "Binance (datos públicos de mercado)"

    def __init__(self, base_url: str = "https://data-api.binance.vision", client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self._client = client

    async def fetch_klines(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        client = self._client or httpx.AsyncClient(timeout=10)
        try:
            resp = await client.get(f"{self.base_url}/api/v3/klines", params=params)
            resp.raise_for_status()
            rows = resp.json()
        finally:
            if self._client is None:
                await client.aclose()
        return klines_to_frame(rows)


def klines_to_frame(rows: list[list[Any]]) -> pd.DataFrame:
    """Convierte la respuesta cruda de Binance en un DataFrame tipado."""
    if not rows:
        raise ValueError("Binance devolvió una lista de velas vacía")
    df = pd.DataFrame([r[:7] for r in rows], columns=OHLCV_COLUMNS)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


SYNTHETIC_LAST_OPEN = pd.Timestamp("2025-06-01 00:00", tz="UTC")


class SyntheticSource:
    """Serie sintética reproducible (paseo aleatorio) para el modo offline y la evaluación."""

    label = "Serie sintética (modo offline, no son precios reales)"

    def __init__(self, seed: int = 7, start_price: float = 60000.0, drift: float = 0.0005, vol: float = 0.012):
        self.seed, self.start_price, self.drift, self.vol = seed, start_price, drift, vol

    async def fetch_klines(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        return synthetic_ohlcv(limit, self.seed, self.start_price, self.drift, self.vol)


def synthetic_ohlcv(n: int, seed: int = 7, start_price: float = 60000.0, drift: float = 0.0005,
                    vol: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    spread = np.abs(rng.normal(0, vol / 2, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(800, 1600, n)
    # Fechas fijas en el pasado: todas las velas sintéticas están cerradas.
    open_time = pd.date_range(end=SYNTHETIC_LAST_OPEN, periods=n, freq="4h")
    return pd.DataFrame({
        "open_time": open_time, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "close_time": open_time + pd.Timedelta(hours=4) - pd.Timedelta(milliseconds=1),
    })


# ---------------------------------------------------------------- indicadores

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(avg_loss != 0, 100.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR de Wilder."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas de indicadores al DataFrame OHLCV."""
    if len(df) < 60:
        raise ValueError("se necesitan al menos 60 velas para calcular EMA50 y MACD con estabilidad")
    out = df.copy()
    out["ema20"] = ema(out["close"], 20)
    out["ema50"] = ema(out["close"], 50)
    out["rsi14"] = rsi(out["close"], 14)
    m = macd(out["close"])
    out["macd"], out["macd_signal"], out["macd_hist"] = m["macd"], m["signal"], m["hist"]
    out["atr14"] = atr(out, 14)
    out["vol_ratio"] = out["volume"] / out["volume"].rolling(20).mean()
    return out


def chart_rows(df: pd.DataFrame, now: pd.Timestamp | None = None) -> list[dict[str, Any]]:
    """Velas con EMA20/50 y RSI14 para graficar (GET /market).

    Incluye la vela en curso, marcada con closed=False. Los indicadores son causales, así que en las
    velas cerradas coinciden con los que recibe el analista.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    ind = compute_indicators(df)
    has_close_time = "close_time" in ind.columns

    def num(x: Any, digits: int = 2) -> float | None:
        return None if pd.isna(x) else round(float(x), digits)

    return [{"time": r.open_time.isoformat(), "open": num(r.open), "high": num(r.high), "low": num(r.low),
             "close": num(r.close), "volume": num(r.volume, 3), "ema20": num(r.ema20), "ema50": num(r.ema50),
             "rsi14": num(r.rsi14), "closed": bool(r.close_time < now) if has_close_time else True}
            for r in ind.itertuples(index=False)]


def closed_candles(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Descarta la vela en curso (close_time en el futuro)."""
    if "close_time" not in df:
        return df
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    return df[df["close_time"] < now].reset_index(drop=True)


def summarize_market(df: pd.DataFrame, symbol: str = "BTCUSDT", interval: str = "4h",
                     now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Resumen numérico listo para el agente: último cierre, indicadores y niveles candidatos."""
    last_price = float(df["close"].iloc[-1])
    closed = closed_candles(df, now)
    open_candle_excluded = len(closed) < len(df)
    ind = compute_indicators(closed)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    close = float(last["close"])
    a = float(last["atr14"])
    window = ind.tail(20)
    r = lambda x: round(float(x), 2)  # noqa: E731
    trend = "alcista" if last["ema20"] > last["ema50"] else "bajista"
    return {
        "symbol": symbol,
        "interval": interval,
        "candle_open_time": last["open_time"].isoformat(),
        "close": r(close),
        "last_price": r(last_price),
        "open_candle_excluded": open_candle_excluded,
        "indicators": {
            "rsi14": r(last["rsi14"]),
            "ema20": r(last["ema20"]),
            "ema50": r(last["ema50"]),
            "ema_trend": trend,
            "macd": r(last["macd"]),
            "macd_signal": r(last["macd_signal"]),
            "macd_hist": r(last["macd_hist"]),
            "macd_cross_up": bool(prev["macd_hist"] <= 0 < last["macd_hist"]),
            "atr14": r(a),
            "vol_ratio_20": r(last["vol_ratio"]),
        },
        "levels": {
            "swing_high_20": r(window["high"].max()),
            "swing_low_20": r(window["low"].min()),
            "stop_1_5_atr": r(close - 1.5 * a),
            "stop_2_atr": r(close - 2 * a),
            "target_3_atr": r(close + 3 * a),
            "target_4_atr": r(close + 4 * a),
        },
        "note": ("Valores calculados en código con pandas sobre la última vela cerrada. 'close' es su cierre; "
                 "'last_price' es el precio actual. Usar estos niveles tal cual; no recalcular."),
    }


async def get_market_data(source: MarketDataSource, symbol: str = "BTCUSDT", interval: str = "4h",
                          limit: int = 200) -> dict[str, Any]:
    df = await source.fetch_klines(symbol, interval, limit)
    return summarize_market(df, symbol, interval)
