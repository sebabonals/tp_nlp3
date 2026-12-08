"""Agregados de monitoreo a partir del log de auditoría.

Lo usan `GET /metrics` (ventana de las últimas solicitudes en memoria) y la evaluación
(nivel 5), así las dos miden lo mismo.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np

from app.cache import CandleCache


def _pct(values: list[float], q: float) -> float | None:
    """Percentil con un decimal; None si no hay datos (sin consultas no es lo mismo que 0 ms)."""
    return round(float(np.percentile(values, q)), 1) if values else None


def _mean(values: list[float], digits: int = 2) -> float | None:
    return round(statistics.mean(values), digits) if values else None


def _share(part: int, total: int) -> float | None:
    """Porcentaje con un decimal; None si no hubo casos (la pantalla muestra "sin datos")."""
    return round(100 * part / total, 1) if total else None


def _events(r: dict[str, Any], agent: str) -> list[str]:
    return [t.get("event", "") for t in r.get("dialogue", []) if t.get("agent") == agent]


def _got_feedback(r: dict[str, Any]) -> bool:
    """El analista recibió al menos una corrección (chequeo, verificador o guardrail de salida)."""
    return (r.get("rounds", 0) > 1 or r.get("heuristic_rejections", 0) > 0
            or any(t.get("event") == "rechazo" for t in r.get("dialogue", [])))


def llm_by_agent(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Por agente: modelo, llamadas, latencia y tokens por llamada y velocidad de generación."""
    calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        for c in r.get("llm_calls", []):
            calls[c["agent"]].append(c)
    out: dict[str, Any] = {}
    for agent, cs in sorted(calls.items()):
        seconds = sum(c["latency_ms"] for c in cs) / 1000
        out[agent] = {
            "models": sorted({f"{c['provider']}:{c['model']}" for c in cs}),
            "calls": len(cs),
            "latency_ms_mean": _mean([c["latency_ms"] for c in cs], 1),
            "latency_ms_p95": _pct([c["latency_ms"] for c in cs], 95),
            "input_tokens_mean": _mean([c["input_tokens"] for c in cs], 1),
            "output_tokens_mean": _mean([c["output_tokens"] for c in cs], 1),
            "output_tokens_per_s": round(sum(c["output_tokens"] for c in cs) / seconds, 1) if seconds else None,
        }
    return out


def agent_quality(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Coherencia y diálogo entre agentes en las solicitudes que llegaron al analista."""
    done = [r for r in records if r.get("status") in ("approved", "no_recommendation")]
    approved = [r for r in done if r["status"] == "approved"]
    corrected = [r for r in done if _got_feedback(r)]
    checks = [e for r in done for e in _events(r, "chequeo")]
    verdicts = [e for r in done for e in _events(r, "verificador") if e in ("aprobado", "rechazo")]
    return {
        "requests": len(done),
        "approved_first_round_pct": _share(sum(r.get("rounds", 0) == 1 for r in approved), len(done)),
        "approved_after_correction_pct": _share(sum(r.get("rounds", 0) > 1 for r in approved), len(done)),
        "no_recommendation_pct": _share(len(done) - len(approved), len(done)),
        # Calidad del diálogo: cuando hubo una corrección, ¿el analista la resolvió?
        "feedback_resolved_pct": _share(sum(r["status"] == "approved" for r in corrected), len(corrected)),
        # Coherencia: propuestas con precios en orden, R/R mínimo, precios verificados y fuentes conocidas.
        "check_pass_pct": _share(checks.count("sin_problemas"), len(checks)),
        "verifier_approval_pct": _share(verdicts.count("aprobado"), len(verdicts)),
        "proposals": len(checks),
    }


def rag_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Uso del RAG en producción. La cobertura cuenta los fragmentos recuperados que cita la propuesta aprobada."""
    with_kb = [r for r in records if r.get("chunk_ids")]
    coverage = [len(set(r.get("cited_sources", [])) & set(r["chunk_ids"])) / len(set(r["chunk_ids"]))
                for r in with_kb if r.get("status") == "approved"]
    kb_ms = [ms for r in records for ms in (r.get("tool_latency_ms") or {}).get("search_knowledge_base", [])]
    return {
        "requests_with_kb_pct": _share(len(with_kb), len(records)),
        "chunks_per_request_mean": _mean([len(set(r["chunk_ids"])) for r in with_kb], 1),
        "retrieval_ms_mean": _mean(kb_ms, 1),
        "retrieval_ms_p95": _pct(kb_ms, 95),
        "context_coverage_mean": _mean(coverage, 3) if coverage else None,
        "approved_with_kb": len(coverage),
    }


def summarize(records: Iterable[dict[str, Any]], cache: CandleCache | None = None) -> dict[str, Any]:
    recs = list(records)
    served = [r for r in recs if r.get("status") != "rejected"]
    uncached = [r for r in served if not r.get("cached")]
    stages: dict[str, list[float]] = defaultdict(list)
    tools: dict[str, list[float]] = defaultdict(list)
    for r in uncached:
        for name, ms in (r.get("stage_latency_ms") or {}).items():
            stages[name].append(ms)
        for name, values in (r.get("tool_latency_ms") or {}).items():
            tools[name].extend(values)
    guardrails = Counter(f"{g['point']}/{g['rule']}" for r in recs for g in r.get("guardrails", []))
    heuristic = sum(r.get("heuristic_rejections", 0) for r in recs)
    cached = sum(1 for r in served if r.get("cached"))
    calls_mean = _mean([len(r.get("llm_calls", [])) for r in uncached])
    out: dict[str, Any] = {
        "window_requests": len(recs),
        "by_status": dict(Counter(r.get("status", "?") for r in recs)),
        "decisions": dict(Counter(r.get("decision", "?") for r in served)),
        "latency_ms": {"p50": _pct([r["total_latency_ms"] for r in served], 50),
                       "p95": _pct([r["total_latency_ms"] for r in served], 95),
                       "p50_uncached": _pct([r["total_latency_ms"] for r in uncached], 50)},
        "stage_latency_ms_mean": {k: _mean(v) for k, v in sorted(stages.items())},
        "tokens_per_request_mean": _mean([r.get("total_tokens", 0) for r in uncached], 1),
        "llm_calls_per_request_mean": calls_mean,
        "llm_by_agent": llm_by_agent(uncached),
        "tool_latency_ms_mean": {k: _mean(v, 1) for k, v in sorted(tools.items())},
        "rounds_mean": _mean([r.get("rounds", 0) for r in uncached]),
        "agents": agent_quality(uncached),
        "rag": rag_usage(uncached),
        "cache_hit_rate_window": round(cached / len(served), 3) if served else None,
        # sin consultas fuera de la caché en la ventana no se sabe cuántas llamadas hace una consulta
        "llm_calls_avoided_by_cache": 0 if not cached else round(cached * calls_mean) if calls_mean is not None
        else None,
        "read_only_requests": sum(1 for r in recs if r.get("read_only")),
        "notified": sum(1 for r in recs if r.get("notified")),
        "halted_early": sum(1 for r in recs if r.get("halted_early")),
        "verifier_calls_saved_by_heuristic": heuristic,
        "duplicate_tool_calls_avoided": sum(r.get("duplicate_calls_avoided", 0) for r in recs),
        "tool_errors": sum(len(r.get("tool_errors", [])) for r in recs),
        "guardrails": dict(guardrails.most_common()),
        "providers": sorted({f"{c['provider']}:{c['model']}" for r in recs for c in r.get("llm_calls", [])}),
    }
    if cache is not None:
        total = cache.hits + cache.misses
        out["cache"] = {"hits": cache.hits, "misses": cache.misses,
                        "hit_rate": round(cache.hits / total, 3) if total else None, "entries": len(cache)}
    return out
