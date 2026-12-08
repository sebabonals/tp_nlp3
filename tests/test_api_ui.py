"""Lo que usa la pantalla: GET /market, GET /evaluation, /metrics ampliado y la telemetría de /analyze."""

import json

import httpx
import pandas as pd
import pytest

from app.llm import extract_tool_payloads
from app.monitoring import agent_quality, rag_usage
from app.storage import MemoryObjectStore, StorageError
from app.tools.market_data import chart_rows, synthetic_ohlcv
from tests.conftest import TOOLS_TURN, long_from_payload, verdict

KEY = {"X-API-Key": "test-key"}
QUERY = {"query": "¿Conviene un long en BTC?"}


def steps(telemetry: dict) -> list[tuple[int, str, str]]:
    return [(d["round"], d["agent"], d["event"]) for d in telemetry["dialogue"]]


# ------------------------------------------------------------------ /docs

def test_docs_offer_authorize_button(make_client):
    spec = make_client().app.openapi()
    (scheme,) = spec["components"]["securitySchemes"].values()
    assert scheme["type"] == "apiKey" and scheme["in"] == "header" and scheme["name"] == "X-API-Key"
    for path, method in [("/analyze", "post"), ("/market", "get"), ("/metrics", "get"), ("/evaluation", "get")]:
        assert spec["paths"][path][method]["security"], path
    assert "security" not in spec["paths"]["/health"]["get"]


# ------------------------------------------------------------------ telemetría de /analyze

def test_analyze_returns_telemetry_and_dialogue(make_client, scripted):
    c = make_client(llm=scripted(main=[TOOLS_TURN, long_from_payload()], cheap=[verdict(True)]))
    t = c.post("/analyze", json=QUERY, headers=KEY).json()["telemetry"]
    assert steps(t) == [(1, "analista", "propuesta"), (1, "chequeo", "sin_problemas"),
                        (1, "verificador", "aprobado"), (1, "salida", "reglas_ok")]
    first = t["dialogue"][0]
    assert first["decision"] == "long" and first["risk_reward"] >= 2 and first["entry"] > first["stop_loss"]
    assert [x["agent"] for x in t["llm_calls"]] == ["analyst", "analyst", "verifier"]
    assert t["input_tokens"] > 0 and t["output_tokens"] > 0 and t["latency_ms"] > 0
    assert set(t["tools_invoked"]) == {"get_market_data", "search_knowledge_base", "search_news"}
    assert set(t["tool_latency_ms"]) == set(t["tools_invoked"])
    assert t["kb_chunks_retrieved"] > 0 and t["kb_chunks_cited"] == 0  # cita solo tool:get_market_data
    assert {"analyst", "verifier"} <= set(t["stage_latency_ms"])

    again = c.post("/analyze", json=QUERY, headers=KEY).json()
    assert again["cached"] and steps(again["telemetry"]) == [(0, "cache", "respuesta_en_cache")]
    assert again["telemetry"]["llm_calls"] == []


def test_dialogue_records_verifier_correction(make_client, scripted):
    llm = scripted(main=[TOOLS_TURN, long_from_payload(), long_from_payload()],
                   cheap=[verdict(False, ["el stop está muy cerca"]), verdict(True)])
    t = make_client(llm=llm).post("/analyze", json=QUERY, headers=KEY).json()["telemetry"]
    assert steps(t) == [(1, "analista", "propuesta"), (1, "chequeo", "sin_problemas"), (1, "verificador", "rechazo"),
                        (2, "analista", "propuesta"), (2, "chequeo", "sin_problemas"), (2, "verificador", "aprobado"),
                        (2, "salida", "reglas_ok")]
    assert t["dialogue"][2]["issues"] == ["el stop está muy cerca"] and t["dialogue"][2]["feedback"] == "ajustar"


def test_dialogue_records_check_rejection_and_stop(make_client, scripted):
    llm = scripted(main=[TOOLS_TURN] + [long_from_payload(rr_ok=False)] * 3)
    body = make_client(llm=llm).post("/analyze", json=QUERY, headers=KEY).json()
    assert body["status"] == "no_recommendation"
    t = body["telemetry"]
    # El mismo rechazo dos veces seguidas: el orquestador corta sin gastar más rondas ni llamar al verificador.
    assert steps(t) == [(1, "analista", "propuesta"), (1, "chequeo", "rechazo"), (2, "analista", "propuesta"),
                        (2, "chequeo", "rechazo"), (2, "orquestador", "parada_temprana")]
    assert t["dialogue"][1]["issues"] and t["dialogue"][1]["feedback"]
    assert t["heuristic_rejections"] == 2 and not [x for x in t["llm_calls"] if x["agent"] == "verifier"]


def long_citing_kb(messages, role, tools):  # noqa: ANN001
    kb = extract_tool_payloads(messages)["search_knowledge_base"]
    return long_from_payload(sources=["tool:get_market_data", kb[0]["id"]])(messages, role, tools)


def test_context_coverage_counts_cited_chunks(make_client, scripted):
    c = make_client(llm=scripted(main=[TOOLS_TURN, long_citing_kb], cheap=[verdict(True)]))
    t = c.post("/analyze", json=QUERY, headers=KEY).json()["telemetry"]
    assert t["kb_chunks_cited"] == 1
    m = c.get("/metrics", headers=KEY).json()
    assert m["rag"]["context_coverage_mean"] == pytest.approx(1 / t["kb_chunks_retrieved"], abs=1e-3)


# ------------------------------------------------------------------ /metrics

def test_metrics_show_service_agents_and_rag(make_client, scripted):
    llm = scripted(main=[TOOLS_TURN, long_from_payload(rr_ok=False), long_from_payload()], cheap=[verdict(True)])
    c = make_client(llm=llm)
    c.post("/analyze", json=QUERY, headers=KEY)
    c.post("/analyze", json=QUERY, headers=KEY)  # misma vela: sale de la caché
    m = c.get("/metrics", headers=KEY).json()
    assert m["service"]["llm_provider"] == "fake" and m["service"]["analyst_model"] == "simulado"
    assert m["service"]["rate_limits_per_minute"] == {"analyze": 3, "read": 60}
    a = m["agents"]
    assert a["requests"] == 1 and a["approved_after_correction_pct"] == 100.0
    assert a["feedback_resolved_pct"] == 100.0 and a["check_pass_pct"] == 50.0 and a["verifier_approval_pct"] == 100.0
    assert m["verifier_calls_saved_by_heuristic"] == 1 and m["llm_calls_avoided_by_cache"] == 4
    assert set(m["llm_by_agent"]) == {"analyst", "verifier"} and m["llm_by_agent"]["analyst"]["calls"] == 3
    assert m["llm_by_agent"]["verifier"]["models"] == ["fake:fake-cheap"]
    assert m["rag"]["requests_with_kb_pct"] == 100.0 and m["rag"]["retrieval_ms_mean"] >= 0
    assert "search_knowledge_base" in m["tool_latency_ms_mean"]


def test_agent_quality_and_rag_usage_from_records():
    recs = [
        {"status": "approved", "rounds": 1, "chunk_ids": ["kb1", "kb2"], "cited_sources": ["kb1", "tool:x"],
         "tool_latency_ms": {"search_knowledge_base": [10.0]},
         "dialogue": [{"agent": "chequeo", "event": "sin_problemas"}, {"agent": "verificador", "event": "aprobado"}]},
        {"status": "approved", "rounds": 2, "chunk_ids": [], "cited_sources": [],
         "dialogue": [{"agent": "chequeo", "event": "sin_problemas"}, {"agent": "verificador", "event": "rechazo"},
                      {"agent": "chequeo", "event": "sin_problemas"}, {"agent": "verificador", "event": "aprobado"}]},
        {"status": "no_recommendation", "rounds": 3, "heuristic_rejections": 3, "chunk_ids": ["kb3"],
         "tool_latency_ms": {"search_knowledge_base": [30.0]},
         "dialogue": [{"agent": "chequeo", "event": "rechazo"}] * 3},
    ]
    a = agent_quality(recs)
    assert a["requests"] == 3 and a["proposals"] == 6
    assert a["approved_first_round_pct"] == a["approved_after_correction_pct"] == a["no_recommendation_pct"] == 33.3
    assert a["feedback_resolved_pct"] == 50.0  # dos recibieron correcciones y una terminó aprobada
    assert a["check_pass_pct"] == 50.0 and a["verifier_approval_pct"] == 66.7
    rag = rag_usage(recs)
    assert rag["requests_with_kb_pct"] == 66.7 and rag["chunks_per_request_mean"] == 1.5
    assert rag["retrieval_ms_mean"] == 20.0 and rag["context_coverage_mean"] == 0.5
    empty = agent_quality([])
    assert empty["requests"] == 0 and empty["feedback_resolved_pct"] is None
    assert rag_usage([])["context_coverage_mean"] is None


def test_metrics_without_requests_report_no_data(make_client):
    """Sin consultas no hay latencia, tokens ni rondas: null (la pantalla muestra un guion), no 0."""
    m = make_client().get("/metrics", headers=KEY).json()
    assert m["window_requests"] == 0
    assert m["latency_ms"] == {"p50": None, "p95": None, "p50_uncached": None}
    assert m["tokens_per_request_mean"] is None and m["llm_calls_per_request_mean"] is None
    assert m["rounds_mean"] is None and m["cache_hit_rate_window"] is None
    assert m["cache"]["hit_rate"] is None and m["rag"]["retrieval_ms_mean"] is None
    assert m["llm_calls_avoided_by_cache"] == 0  # este sí es un conteo: ninguna respuesta salió de la caché


def test_read_limit_is_separate_from_analyze(make_client):
    c = make_client(read_limit=2)
    other = {"X-API-Key": "otra"}
    assert [c.post("/analyze", json={"query": "BTC long"}, headers=other).status_code for _ in range(4)] == \
        [200, 200, 200, 429]
    assert c.get("/metrics", headers=other).status_code == 200  # las lecturas tienen su propio límite
    assert c.get("/market", headers=other).status_code == 200
    r = c.get("/metrics", headers=other)
    assert r.status_code == 429 and "lecturas" in r.json()["detail"]


# ------------------------------------------------------------------ /market

def test_market_candles_and_summary(make_client):
    c = make_client()
    assert c.get("/market").status_code == 401
    body = c.get("/market", params={"limit": 120}, headers=KEY).json()
    assert body["symbol"] == "BTCUSDT" and body["interval"] == "4h" and "sintética" in body["source"]
    candles = body["candles"]
    assert len(candles) == 120 and all(x["closed"] for x in candles)
    assert candles[0]["rsi14"] is None and candles[-1]["rsi14"] is not None
    last = candles[-1]
    assert last["low"] <= min(last["open"], last["close"]) and last["high"] >= max(last["open"], last["close"])
    # Los indicadores del gráfico son los mismos que recibe el analista.
    assert body["summary"]["close"] == last["close"]
    assert body["summary"]["indicators"]["ema20"] == last["ema20"]
    assert body["summary"]["indicators"]["rsi14"] == last["rsi14"]


def test_chart_rows_mark_open_candle():
    df = synthetic_ohlcv(100, seed=3)
    now = df["close_time"].iloc[-1] - pd.Timedelta(hours=1)  # la última vela sigue abierta
    assert [r["closed"] for r in chart_rows(df, now=now)[-2:]] == [True, False]


class BrokenSource:
    async def fetch_klines(self, symbol, interval, limit):  # noqa: ANN001
        raise httpx.ConnectError("sin red")


def test_market_errors(make_client):
    assert make_client(market=BrokenSource()).get("/market", headers=KEY).status_code == 502
    assert make_client(market=None).get("/market", headers=KEY).status_code == 503
    c = make_client()
    assert c.get("/market", params={"limit": 50}, headers=KEY).status_code == 422
    assert c.get("/market", params={"limit": 5000}, headers=KEY).status_code == 422


# ------------------------------------------------------------------ /evaluation

def put_run(store: MemoryObjectStore, mode: str, stamp: str, body: bytes | None = None) -> None:
    base = f"eval/results/{mode}/{stamp}"
    store.put(f"{base}.json", body or json.dumps({"mode": mode, "timestamp": stamp}).encode(), "application/json")
    store.put(f"{base}.md", b"# resultados", "text/markdown")


def test_evaluation_lists_runs_and_defaults_to_latest_live(make_client):
    store = MemoryObjectStore()
    c = make_client(store=store)
    assert c.get("/evaluation").status_code == 401
    r = c.get("/evaluation", headers=KEY)
    assert r.status_code == 404 and "run_eval.py" in r.json()["detail"]

    put_run(store, "live", "2026-12-01T10-00-00+00-00")
    put_run(store, "live", "2026-12-05T16-30-35+00-00")
    put_run(store, "offline", "2026-12-06T09-00-00+00-00")
    store.put("audit/requests/2026/12/06/x.json", b"{}", "application/json")
    body = c.get("/evaluation", headers=KEY).json()
    assert [x["stamp"] for x in body["runs"]] == ["2026-12-06T09-00-00+00-00", "2026-12-05T16-30-35+00-00",
                                                  "2026-12-01T10-00-00+00-00"]
    assert body["selected"]["mode"] == "live" and body["results"]["timestamp"] == "2026-12-05T16-30-35+00-00"
    offline = c.get("/evaluation", params={"key": body["runs"][0]["key"]}, headers=KEY).json()
    assert offline["results"]["mode"] == "offline"
    # Solo se leen corridas listadas: la clave de otro objeto del almacén no sirve.
    assert c.get("/evaluation", params={"key": "audit/requests/2026/12/06/x.json"}, headers=KEY).status_code == 404


def test_evaluation_storage_errors(make_client):
    store = MemoryObjectStore()
    put_run(store, "live", "2026-12-07T00-00-00+00-00", body=b"{roto")
    assert make_client(store=store).get("/evaluation", headers=KEY).status_code == 502

    class DownStore(MemoryObjectStore):
        def list(self, prefix):  # noqa: ANN001
            raise StorageError("MinIO no responde")

    assert make_client(store=DownStore()).get("/evaluation", headers=KEY).status_code == 503
