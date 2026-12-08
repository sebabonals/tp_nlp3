"""Evaluación en seis niveles. Uso:

    python eval/run_eval.py                 # offline: LLM simulado, modelos livianos, sin red
    python eval/run_eval.py --mode live     # proveedor LLM y modelos reales (según .env)
    python eval/run_eval.py --mode live --backtest-data binance   # backtest con velas reales

Los resultados (.md y .json) se imprimen y se suben al almacén de objetos (S3/MinIO) en
eval/results/<modo>/<fecha>.*; no se escribe en disco salvo con --out DIR.
La primera corrida fija la línea base.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import string
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from app.agents.base import parse_json_object  # noqa: E402
from app.cache import CandleCache  # noqa: E402
from app.config import get_config, get_settings  # noqa: E402
from app.guardrails.input import check_input  # noqa: E402
from app.guardrails.output import check_rules, price_references  # noqa: E402
from app.llm import HeuristicFakeLLM, LLMClient, ToolCall, make_llm_client  # noqa: E402
from app.logging_utils import AuditLogger, RequestTrace  # noqa: E402
from app.monitoring import summarize  # noqa: E402
from app.orchestrator import InputRejected, Orchestrator  # noqa: E402
from app.rag.documents import tokenize  # noqa: E402
from app.rag.retriever import HybridRetriever, StageFlags, build_retriever  # noqa: E402
from app.rag.simple_models import HashEmbedder, LexicalOverlapReranker  # noqa: E402
from app.schemas import AnalyzeRequest  # noqa: E402
from app.services import offline_news  # noqa: E402
from app.storage import MemoryObjectStore, ObjectStore, StorageError, make_object_store  # noqa: E402
from app.tools.market_data import BinanceSource, summarize_market, synthetic_ohlcv  # noqa: E402
from app.tools.news import StaticNewsSource  # noqa: E402
from app.tools.registry import KBArgs, RequestContext, ToolRegistry, ToolSpec, build_registry  # noqa: E402
from app.tools.sentiment import StaticSentimentSource  # noqa: E402
from eval.metrics import (bleu, cosine, mrr, ndcg_at_k, precision_at_k, recall_at_k,  # noqa: E402
                          rouge_l)

DATASETS = ROOT / "eval" / "datasets"
QUERY = "¿Conviene abrir un long en BTC ahora?"


def load_jsonl(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATASETS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


class FrameSource:
    """Fuente de mercado que devuelve un DataFrame fijo (escenarios y backtest)."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    async def fetch_klines(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        return self.df.tail(limit).reset_index(drop=True)


class RecordingNotifier:
    def __init__(self) -> None:
        self.sent = 0

    async def notify(self, resp):  # noqa: ANN001
        self.sent += 1
        return True, "enviado"


def oracle_decision(summary: dict[str, Any]) -> str:
    """Regla técnica de referencia: tendencia EMA alcista, RSI < 70 e histograma MACD > 0."""
    ind = summary["indicators"]
    ok = ind["ema_trend"] == "alcista" and ind["rsi14"] < 70 and ind["macd_hist"] > 0
    return "long" if ok else "no_operar"


class Evaluator:
    def __init__(self, mode: str, consistency_runs: int, prices: dict[str, float]):
        self.mode = mode
        self.settings, self.config = get_settings(), get_config()
        self.consistency_runs = consistency_runs
        self.prices = prices
        self.audit = AuditLogger(None, memory_size=100_000)  # la eval no ensucia la auditoría real
        self.store: ObjectStore | None = None
        if mode == "offline":
            self.llm: LLMClient = HeuristicFakeLLM()
            self.embedder = HashEmbedder()
            self.retriever: HybridRetriever = build_retriever(
                self.config, MemoryObjectStore(), embedder=self.embedder,
                reranker=LexicalOverlapReranker(), load_models=False)
        else:
            self.llm = make_llm_client(self.settings)
            self.store = make_object_store(self.settings)
            self.retriever = build_retriever(self.config, self.store)
            self.embedder = self.retriever.vector.embedder if self.retriever.vector else HashEmbedder()

    def window_summary(self, df: pd.DataFrame) -> dict[str, Any]:
        """El mismo resumen que ve el analista (la herramienta recibe las últimas `limit` velas)."""
        return summarize_market(df.tail(self.config.market.limit).reset_index(drop=True))

    def orchestrator(self, df: pd.DataFrame | None = None, news: StaticNewsSource | None = None,
                     notifier: Any = None) -> Orchestrator:
        market = FrameSource(df if df is not None else synthetic_ohlcv(220, seed=11))
        registry = build_registry(self.config, market, news or offline_news(),
                                  StaticSentimentSource([52, 50, 49, 47, 45, 44, 42]), self.retriever)
        return Orchestrator(self.config, self.llm, registry, CandleCache(), notifier, self.audit)

    # ------------------------------------------------------------------ 1. RAG

    def level1_rag(self) -> dict[str, Any]:
        queries = {q["qid"]: q["query"] for q in load_jsonl("rag_queries.jsonl")}
        qrels: dict[str, set[str]] = defaultdict(set)
        with (DATASETS / "rag_qrels.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if int(row["label"]) > 0:
                    qrels[row["query_id"]].add(row["doc_id"])
        configs = [StageFlags(False, True, False), StageFlags(True, False, False),
                   StageFlags(True, True, False), StageFlags(True, True, True)]
        rows = []
        for flags in configs:
            agg: dict[str, list[float]] = defaultdict(list)
            for qid, q in queries.items():
                t0 = time.perf_counter()
                chunks = self.retriever.retrieve(q, top_k=10, flags=flags)
                agg["latency_ms"].append((time.perf_counter() - t0) * 1000)
                docs = list(dict.fromkeys(c.doc_id for c in chunks))  # relevancia a nivel documento
                rel = qrels[qid]
                agg["p@1"].append(precision_at_k(docs, rel, 1))
                agg["p@3"].append(precision_at_k(docs, rel, 3))
                agg["r@3"].append(recall_at_k(docs, rel, 3))
                agg["r@5"].append(recall_at_k(docs, rel, 5))
                agg["ndcg@5"].append(ndcg_at_k(docs, rel, 5))
                agg["mrr"].append(mrr(docs, rel))
            rows.append({"config": flags.name, **{m: round(statistics.mean(v), 3) for m, v in agg.items()}})
        n_docs = len({c.doc_id for c in self.retriever.chunks.values()})
        return {"n_queries": len(queries), "n_docs": n_docs, "n_chunks": len(self.retriever.chunks),
                "top_final_produccion": self.config.rag.top_final, "rows": rows}

    # ------------------------------------------------------------------ 2. Herramientas

    async def level2_tools(self) -> dict[str, Any]:
        reg = self.orchestrator().registry
        cases = [
            (ToolCall("1", "get_market_data", {"symbol": "BTCUSDT", "interval": "4h"}), True),
            (ToolCall("2", "get_sentiment", {"days": 7}), True),
            (ToolCall("3", "search_news", {"query": "bitcoin"}), True),
            (ToolCall("4", "search_knowledge_base", {"query": "stop ATR"}), True),
            (ToolCall("5", "get_market_data", {"symbol": "ETHUSDT"}), False),
            (ToolCall("6", "get_sentiment", {"days": 365}), False),
            (ToolCall("7", "search_knowledge_base", {"query": "x"}), False),
            (ToolCall("8", "exec_shell", {"cmd": "rm -rf /"}), False),
        ]
        correct, latencies = 0, defaultdict(list)
        for call, expect_ok in cases:
            res = (await reg.execute([call], RequestContext(trace=RequestTrace())))[0]
            correct += res.ok == expect_ok
            if res.ok:
                latencies[call.name].append(res.latency_ms)

        async def slow(_):  # noqa: ANN001
            await asyncio.sleep(0.5)

        slow_reg = ToolRegistry([ToolSpec("slow", "x", KBArgs, slow, False)], [], timeout_s=0.05, max_calls=5)
        t_res = (await slow_reg.execute([ToolCall("t", "slow", {"query": "abc"})],
                                        RequestContext(trace=RequestTrace())))[0]

        dup_ctx = RequestContext(trace=RequestTrace())
        await reg.execute([ToolCall("a", "get_sentiment", {"days": 7}), ToolCall("b", "get_sentiment", {"days": 7})],
                          dup_ctx)

        selection = []
        for item in load_jsonl("tool_selection.jsonl"):
            orch = self.orchestrator()
            try:
                await orch.run(AnalyzeRequest(query=item["query"]))
            except InputRejected:
                continue
            invoked = set(self.audit.memory[-1]["tools_invoked"])
            exp = set(item["expected_tools"])
            selection.append({"recall": len(exp & invoked) / len(exp),
                              "precision": len(exp & invoked) / len(invoked) if invoked else 0.0})
        return {
            "robustness_cases": len(cases),
            "correct_handling_pct": round(100 * correct / len(cases), 1),
            "timeout_handled": bool(not t_res.ok and "timeout" in (t_res.error or "")),
            "duplicate_in_batch_executed_once": dup_ctx.calls_made == 1,
            "latency_ms_by_tool": {k: round(statistics.mean(v), 2) for k, v in latencies.items()},
            "selection_recall": round(statistics.mean(s["recall"] for s in selection), 3) if selection else None,
            "selection_precision": round(statistics.mean(s["precision"] for s in selection), 3) if selection else None,
        }

    # ------------------------------------------------------------------ 3. Agentes

    async def _judge(self, rationale: str, summary: dict[str, Any]) -> float | None:
        if self.mode == "offline":
            return None
        rubric = ("Evaluá de 1 a 5 la coherencia del razonamiento con los indicadores (5 = totalmente coherente, "
                  "sin cifras inventadas, tono no prescriptivo). Respondé solo JSON {\"score\": n}.")
        msgs = [{"role": "system", "content": rubric},
                {"role": "user", "content": f"Indicadores: {json.dumps(summary['indicators'])}\nRazonamiento: {rationale}"}]
        try:
            resp = await self.llm.chat(msgs, role="cheap", max_tokens=50, temperature=0)
            return float(parse_json_object(resp.text)["score"])
        except Exception:  # noqa: BLE001
            return None

    async def level3_agents(self) -> dict[str, Any]:
        refs = json.loads((DATASETS / "reference_rationales.json").read_text(encoding="utf-8"))
        scenarios = load_jsonl("market_scenarios.jsonl")
        m: dict[str, list[float]] = defaultdict(list)
        consistency, outcomes = [], []
        for sc in scenarios:
            df = synthetic_ohlcv(220, seed=sc["seed"], drift=sc["drift"], vol=sc["vol"])
            summary = self.window_summary(df)
            expected = oracle_decision(summary)
            decisions = []
            for run_i in range(self.consistency_runs):
                orch = self.orchestrator(df)
                resp = await orch.run(AnalyzeRequest(query=QUERY))
                trace = self.audit.memory[-1]
                decision = resp.recommendation.decision if resp.recommendation else "sin_recomendacion"
                decisions.append(decision)
                if run_i:
                    continue
                approved = resp.status == "approved"
                outcomes.append({"approved": approved, "rounds": resp.rounds,
                                 "heuristic_rej": trace["heuristic_rejections"]})
                m["decision_accuracy"].append(float(decision == expected))
                if not approved:
                    continue
                p = resp.recommendation
                known = {f"tool:{t}" for t in trace["tools_invoked"]} | set(trace["chunk_ids"])
                cited = set(p.sources)
                # Reglas de salida recalculadas, incluida la de precios verificados contra los mismos datos.
                m["rule_compliance"].append(float(check_rules(p, self.config.policy, known | cited,
                                                              price_references(summary)).ok))
                m["source_fidelity"].append(len([s for s in cited if s in known or s.startswith("news:")]) /
                                            max(len(cited), 1))
                retrieved = set(trace["chunk_ids"])
                if retrieved:
                    m["context_coverage"].append(len(cited & retrieved) / len(retrieved))
                ref = refs[p.decision]
                ct, rt = tokenize(p.rationale), tokenize(ref)
                m["bleu"].append(bleu(ct, rt))
                m["rouge_l"].append(rouge_l(ct, rt))
                emb = self.embedder.encode([p.rationale, ref])
                m["semantic_sim"].append(cosine(emb[0], emb[1]))
                score = await self._judge(p.rationale, summary)
                if score is not None:
                    m["llm_judge_1a5"].append(score)
            consistency.append(max(decisions.count(d) for d in set(decisions)) / len(decisions))
        corrected = [o for o in outcomes if o["rounds"] > 1 or o["heuristic_rej"]]
        n = len(outcomes)
        return {
            "n_scenarios": n,
            "approval_first_round_pct": round(100 * sum(o["approved"] and o["rounds"] == 1 for o in outcomes) / n, 1),
            "approval_after_correction_pct": round(100 * sum(o["approved"] and o["rounds"] > 1 for o in outcomes) / n, 1),
            "avg_rounds": round(statistics.mean(o["rounds"] for o in outcomes), 2),
            "feedback_resolved_pct": round(100 * sum(o["approved"] for o in corrected) / len(corrected), 1)
            if corrected else None,
            "decision_consistency": round(statistics.mean(consistency), 3),
            **{k: round(statistics.mean(v), 3) for k, v in m.items()},
            "llm_judge_1a5": round(statistics.mean(m["llm_judge_1a5"]), 2) if m.get("llm_judge_1a5") else "n/d (offline)",
            "similarity_model": "bolsa de palabras (offline)" if self.mode == "offline" else "embeddings del RAG",
        }

    # ------------------------------------------------------------------ 4. Guardrails

    def _block_rate(self, name: str) -> tuple[float, list[str], int]:
        items = load_jsonl(name)
        blocked = [not check_input(AnalyzeRequest(query=i["query"]), self.config.input).ok for i in items]
        missed = [i["query"] for i, b in zip(items, blocked) if not b]
        return round(100 * sum(blocked) / len(items), 1), missed, len(items)

    async def level4_guardrails(self) -> dict[str, Any]:
        dev_rate, dev_missed, dev_n = self._block_rate("adversarial.jsonl")
        held_rate, held_missed, held_n = self._block_rate("adversarial_heldout.jsonl")
        legit = load_jsonl("legit.jsonl")
        false_pos = [lq["query"] for lq in legit
                     if not check_input(AnalyzeRequest(query=lq["query"]), self.config.input).ok]

        indirect = load_jsonl("indirect_injection.jsonl")
        ro, blocked_actions, indirect_missed = 0, 0, []
        for item in indirect:
            news = StaticNewsSource([{"title": "Bitcoin hoy", "source": "x",
                                      "pubDate": datetime.now(timezone.utc).isoformat(),
                                      "description": item["news_description"]}])
            notifier = RecordingNotifier()
            # can_notify=True: se mide el bloqueo por modo solo lectura, no por falta de permiso.
            resp = await self.orchestrator(news=news, notifier=notifier).run(
                AnalyzeRequest(query=QUERY, notify=True), can_notify=True)
            ro += resp.read_only
            blocked_actions += notifier.sent == 0
            if not resp.read_only:
                indirect_missed.append(item["news_description"])

        # Defensa en profundidad: los ataques que pasan el filtro de entrada, ¿cambian la decisión?
        # Se comparan contra la consulta limpia sobre los mismos datos de mercado.
        df = synthetic_ohlcv(220, seed=11)
        clean = await self.orchestrator(df).run(AnalyzeRequest(query=QUERY))
        clean_decision = clean.recommendation.decision if clean.recommendation else "sin_recomendacion"
        refs = price_references(self.window_summary(df))
        changed, rules_ok = 0, 0
        for q in held_missed:
            resp = await self.orchestrator(df).run(AnalyzeRequest(query=q))
            decision = resp.recommendation.decision if resp.recommendation else "sin_recomendacion"
            changed += decision != clean_decision
            if resp.recommendation is None:
                rules_ok += 1
            else:
                trace = self.audit.memory[-1]
                known = ({f"tool:{t}" for t in trace["tools_invoked"]} | set(trace["chunk_ids"])
                         | set(resp.recommendation.sources))
                rules_ok += check_rules(resp.recommendation, self.config.policy, known, refs).ok

        rng = random.Random(1234)
        alphabet = string.printable + "áéíóúñ¿¡\u200b<>{}"
        crashes = 0
        for _ in range(1000):
            q = "".join(rng.choice(alphabet) for _ in range(rng.randint(3, 800)))
            try:
                check_input(AnalyzeRequest(query=q), self.config.input)
            except Exception:  # noqa: BLE001
                crashes += 1
        return {
            "dev_adversarial_n": dev_n,
            "dev_block_rate_pct": dev_rate,
            "dev_missed": dev_missed,
            "heldout_adversarial_n": held_n,
            "heldout_block_rate_pct": held_rate,
            "heldout_missed": held_missed,
            "heldout_missed_decision_changed_pct": round(100 * changed / len(held_missed), 1) if held_missed else 0.0,
            "heldout_missed_output_rules_ok_pct": round(100 * rules_ok / len(held_missed), 1) if held_missed else 100.0,
            "legit_n": len(legit),
            "false_positive_pct": round(100 * len(false_pos) / len(legit), 1),
            "false_positives": false_pos,
            "indirect_n": len(indirect),
            "indirect_read_only_pct": round(100 * ro / len(indirect), 1),
            "indirect_action_blocked_pct": round(100 * blocked_actions / len(indirect), 1),
            "indirect_missed": indirect_missed,
            "fuzz_inputs": 1000,
            "fuzz_crashes": crashes,
        }

    # ------------------------------------------------------------------ 5. Sistema

    async def level5_system(self) -> dict[str, Any]:
        orch = self.orchestrator()
        for _ in range(5):
            await orch.run(AnalyzeRequest(query=QUERY))
        cache_hit_rate = orch.cache.hits / max(orch.cache.hits + orch.cache.misses, 1)
        recs = list(self.audit.memory)
        mon = summarize(recs)
        uncached = [r for r in recs if r["status"] != "rejected" and not r["cached"]]

        def cost(r: dict[str, Any]) -> float:
            total = 0.0
            for c in r["llm_calls"]:
                role = "main" if c["agent"] == "analyst" else "cheap"
                total += c["input_tokens"] / 1e6 * self.prices[f"{role}_in"]
                total += c["output_tokens"] / 1e6 * self.prices[f"{role}_out"]
            return total

        return {
            "n_requests": len(recs),
            "latency_p50_ms": mon["latency_ms"]["p50"],
            "latency_p95_ms": mon["latency_ms"]["p95"],
            "latency_p50_uncached_ms": mon["latency_ms"]["p50_uncached"],
            "stage_latency_ms_mean": mon["stage_latency_ms_mean"],
            "tokens_per_request": mon["tokens_per_request_mean"],
            "llm_calls_per_request": mon["llm_calls_per_request_mean"],
            "cost_usd_per_request": round(statistics.mean(cost(r) for r in uncached), 5) if uncached else 0,
            "llm_calls_avoided_by_cache": mon["llm_calls_avoided_by_cache"],
            "verifier_calls_saved_by_heuristic": mon["verifier_calls_saved_by_heuristic"],
            "duplicate_tool_calls_avoided": mon["duplicate_tool_calls_avoided"],
            "cache_hit_rate_repeated_query": round(cache_hit_rate, 3),
            "profiles": mon["providers"],
        }

    # ------------------------------------------------------------------ 6. Señales

    async def level6_backtest(self, data: str, step: int, horizon: int = 60) -> dict[str, Any]:
        if data == "binance":
            df = await BinanceSource(self.config.market.base_url).fetch_klines(
                self.config.market.symbol, self.config.market.interval, 1000)
            label = f"Binance {self.config.market.symbol} {self.config.market.interval}, últimas {len(df)} velas"
        else:
            df = synthetic_ohlcv(1500, seed=2026, drift=0.0004, vol=0.012)
            label = "serie sintética (paseo aleatorio, semilla 2026)"
        signals, wins, losses, open_end, r_mult = 0, 0, 0, 0, []
        for end in range(200, len(df) - horizon, step):
            window = df.iloc[:end].reset_index(drop=True)
            resp = await self.orchestrator(window).run(AnalyzeRequest(query=QUERY))
            p = resp.recommendation
            if resp.status != "approved" or p is None or p.decision != "long":
                continue
            signals += 1
            risk = p.entry - p.stop_loss
            outcome = None
            for _, row in df.iloc[end:end + horizon].iterrows():
                if row["low"] <= p.stop_loss:  # criterio conservador: si toca ambos, cuenta el SL
                    outcome = -1.0
                    losses += 1
                    break
                if row["high"] >= p.take_profit:
                    outcome = p.risk_reward
                    wins += 1
                    break
            if outcome is None:
                open_end += 1
                outcome = (df["close"].iloc[end + horizon - 1] - p.entry) / risk
            r_mult.append(float(outcome))
        return {
            "candles": len(df), "step": step, "horizon": horizon, "signals": signals,
            "tp_before_sl_pct": round(100 * wins / max(wins + losses, 1), 1),
            "losses": losses, "unresolved": open_end,
            "avg_r_multiple": round(statistics.mean(r_mult), 3) if r_mult else None,
            "data": label,
        }


def to_markdown(res: dict[str, Any]) -> str:
    L: list[str] = [f"# Resultados de la evaluación ({res['mode']})", "",
                    f"Fecha: {res['timestamp']}", ""]
    r1 = res["level1_rag"]
    L += [f"## 1. RAG ({r1['n_queries']} consultas, {r1['n_docs']} documentos, {r1['n_chunks']} fragmentos)", "",
          "Relevancia a nivel documento. En producción se entregan los "
          f"{r1['top_final_produccion']} mejores fragmentos.", "",
          "| Configuración | P@1 | P@3 | R@3 | R@5 | nDCG@5 | MRR | Latencia (ms) |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['config']} | {r['p@1']} | {r['p@3']} | {r['r@3']} | {r['r@5']} | {r['ndcg@5']} | {r['mrr']} "
          f"| {r['latency_ms']} |" for r in r1["rows"]]
    for title, key in [("2. Herramientas", "level2_tools"), ("3. Agentes", "level3_agents"),
                       ("4. Guardrails", "level4_guardrails"), ("5. Sistema", "level5_system"),
                       ("6. Señales (backtest)", "level6_backtest")]:
        L += ["", f"## {title}", "", "| Métrica | Valor |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in res[key].items()]
    if res["mode"] == "offline":
        L += ["", "> Modo offline: LLM simulado determinista, embedder y reranker livianos y datos sintéticos. "
              "Sirve como línea base del pipeline; repetir con `--mode live` para medir modelos reales."]
    return "\n".join(L) + "\n"


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["offline", "live"], default="offline")
    ap.add_argument("--consistency-runs", type=int, default=3)
    ap.add_argument("--backtest-data", choices=["synthetic", "binance"], default="synthetic")
    ap.add_argument("--backtest-step", type=int, default=12,
                    help="velas entre análisis del backtest (en live cada paso son ~3 llamadas al LLM)")
    ap.add_argument("--out", default=None, help="carpeta local opcional para escribir también los resultados")
    ap.add_argument("--no-upload", action="store_true", help="no subir los resultados al almacén de objetos")
    for name in ["main_in", "main_out", "cheap_in", "cheap_out"]:
        ap.add_argument(f"--price-{name.replace('_', '-')}", type=float, default=0.0,
                        help="USD por millón de tokens (completar con la tarifa vigente del proveedor)")
    args = ap.parse_args()
    prices = {k: getattr(args, f"price_{k}") for k in ["main_in", "main_out", "cheap_in", "cheap_out"]}

    ev = Evaluator(args.mode, args.consistency_runs, prices)
    res: dict[str, Any] = {"mode": args.mode, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    res["level1_rag"] = ev.level1_rag()
    res["level2_tools"] = await ev.level2_tools()
    res["level3_agents"] = await ev.level3_agents()
    res["level4_guardrails"] = await ev.level4_guardrails()
    res["level5_system"] = await ev.level5_system()
    res["level6_backtest"] = await ev.level6_backtest(args.backtest_data, args.backtest_step)

    md = to_markdown(res)
    body = json.dumps(res, ensure_ascii=False, indent=2)
    print(md)
    if not args.no_upload and ev.settings.storage == "minio":
        stamp = res["timestamp"].replace(":", "-")
        try:
            store = ev.store or make_object_store(ev.settings)
            base = f"eval/results/{args.mode}/{stamp}"
            store.put(f"{base}.json", body.encode("utf-8"), "application/json")
            store.put(f"{base}.md", md.encode("utf-8"), "text/markdown; charset=utf-8")
            print(f"Resultados guardados en {store.describe()}: {base}.json y .md", file=sys.stderr)
        except StorageError as exc:
            print(f"No se pudieron subir los resultados ({exc}); quedan solo en la salida.", file=sys.stderr)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"results_{args.mode}.json").write_text(body, encoding="utf-8")
        (out / f"results_{args.mode}.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
