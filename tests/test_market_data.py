import asyncio

import httpx
import numpy as np
import pandas as pd
import pytest

from app.tools.market_data import (BinanceSource, atr, compute_indicators, get_market_data, klines_to_frame, rsi,
                                   summarize_market, synthetic_ohlcv)


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 50, dtype=float))
    assert rsi(up).iloc[-1] == 100.0
    down = pd.Series(np.arange(50, 1, -1, dtype=float))
    assert rsi(down).iloc[-1] < 1


def test_atr_constant_range():
    df = pd.DataFrame({"high": [11.0] * 40, "low": [9.0] * 40, "close": [10.0] * 40})
    assert atr(df).iloc[-1] == pytest.approx(2.0)


def test_indicators_columns(ohlcv):
    ind = compute_indicators(ohlcv)
    for col in ["ema20", "ema50", "rsi14", "macd", "macd_signal", "macd_hist", "atr14", "vol_ratio"]:
        assert col in ind and not np.isnan(ind[col].iloc[-1])
    assert 0 <= ind["rsi14"].iloc[-1] <= 100


def test_summary_levels_consistent(ohlcv):
    s = summarize_market(ohlcv)
    lv, close = s["levels"], s["close"]
    assert lv["stop_2_atr"] < lv["stop_1_5_atr"] < close < lv["target_3_atr"] < lv["target_4_atr"]
    # Con stop a 1,5×ATR y objetivo a 3×ATR el R/R es 2
    rr = (lv["target_3_atr"] - close) / (close - lv["stop_1_5_atr"])
    assert rr == pytest.approx(2.0, abs=0.01)


def test_too_few_candles(ohlcv):
    with pytest.raises(ValueError):
        compute_indicators(ohlcv.head(30))


def test_binance_source_parses_klines(ohlcv):
    rows = [[int(t.timestamp() * 1000), str(o), str(h), str(lo), str(c), str(v), int(t.timestamp() * 1000) + 1]
            for t, o, h, lo, c, v in ohlcv[["open_time", "open", "high", "low", "close", "volume"]].itertuples(index=False)]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["interval"] == "4h"
        return httpx.Response(200, json=rows)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await get_market_data(BinanceSource(client=client), limit=len(rows))

    summary = asyncio.run(run())
    assert summary["close"] == round(ohlcv["close"].iloc[-1], 2)


def test_empty_klines():
    with pytest.raises(ValueError):
        klines_to_frame([])


def test_open_candle_is_excluded_from_signals(ohlcv):
    df = ohlcv.copy()
    now = df["close_time"].iloc[-1] - pd.Timedelta(minutes=30)  # la última vela sigue abierta
    s = summarize_market(df, now=now)
    assert s["open_candle_excluded"] is True
    assert s["close"] == round(df["close"].iloc[-2], 2)
    assert s["last_price"] == round(df["close"].iloc[-1], 2)
    assert s["candle_open_time"] == df["open_time"].iloc[-2].isoformat()


def test_synthetic_candles_are_all_closed():
    df = synthetic_ohlcv(1500, seed=1)
    assert summarize_market(df)["open_candle_excluded"] is False


def test_binance_default_is_public_market_data_endpoint():
    assert BinanceSource().base_url == "https://data-api.binance.vision"
