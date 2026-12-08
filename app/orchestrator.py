"""Orquestador: máquina de estados explícita del flujo (statechart simple).

INPUT → CACHE → ANALYZE → HEURISTIC → VERIFY → (FEEDBACK → ANALYZE …) → OUTPUT → ACTION → DONE
Cualquier estado puede terminar en NO_RECOMMENDATION. La estructura facilita migrar a LangGraph.
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any

from app.actions.webhook import Notifier
from app.agents.analyst import AnalystAgent
from app.agents.verifier import VerifierAgent
from app.cache import CandleCache
from app.config import AppConfig
from app.guardrails.input import check_input
from app.guardrails.output import finalize_output, heuristic_check, price_references
from app.llm import LLMClient, LLMError
from app.logging_utils import AuditLogger, RequestTrace
from app.schemas import AnalyzeRequest, AnalyzeResponse, Proposal, SourceRef, Telemetry
from app.tools.registry import RequestContext, ToolRegistry

logger = logging.getLogger("app.orchestrator")


def build_telemetry(trace: RequestTrace) -> Telemetry:
    """Resumen de la traza para la respuesta. Sale del registro saneado: los mismos datos que la auditoría."""
    rec = trace.to_record()
    calls = rec["llm_calls"]
    retrieved = set(rec["chunk_ids"])
    return Telemetry(
        latency_ms=rec["total_latency_ms"],
        stage_latency_ms=rec["stage_latency_ms"],
        llm_calls=calls,
        input_tokens=sum(c["input_tokens"] for c in calls),
        output_tokens=sum(c["output_tokens"] for c in calls),
        tools_invoked=rec["tools_invoked"],
        tool_latency_ms={k: round(sum(v), 2) for k, v in rec["tool_latency_ms"].items()},
        duplicate_tool_calls_avoided=rec["duplicate_calls_avoided"],
        kb_chunks_retrieved=len(retrieved),
        kb_chunks_cited=len(retrieved & set(rec["cited_sources"])),
        heuristic_rejections=rec["heuristic_rejections"],
        guardrails=[f"{g['point']}/{g['rule']}" for g in rec["guardrails"]],
        dialogue=rec["dialogue"],
    )


class State(str, Enum):
    INPUT = "input"
    CACHE = "cache"
    ANALYZE = "analyze"
    HEURISTIC = "heuristic"
    VERIFY = "verify"
    FEEDBACK = "feedback"
    OUTPUT = "output"
    ACTION = "action"
    DONE = "done"
    NO_RECOMMENDATION = "no_recommendation"


class InputRejected(Exception):
    def __init__(self, status_code: int, rule: str, reason: str, request_id: str):
        super().__init__(reason)
        self.status_code, self.rule, self.reason, self.request_id = status_code, rule, reason, request_id


class Orchestrator:
    def __init__(self, config: AppConfig, llm: LLMClient, registry: ToolRegistry, cache: CandleCache,
                 notifier: Notifier | None, audit: AuditLogger):
        self.config, self.llm, self.registry = config, llm, registry
        self.cache, self.notifier, self.audit = cache, notifier, audit

    # ------------------------------------------------------------------ API pública

    async def run(self, req: AnalyzeRequest, user: str = "anon", can_notify: bool = False) -> AnalyzeResponse:
        """`can_notify` viene del control de acceso de la API: sin permiso, nunca se dispara la acción final."""
        trace = RequestTrace(user=user)
        t0 = time.perf_counter()
        try:
            resp = await self._run(req, trace, can_notify)
            trace.total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return resp.model_copy(update={"telemetry": build_telemetry(trace)})
        finally:
            if not trace.total_latency_ms:  # solicitud rechazada o error: igual queda auditada
                trace.total_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.audit.write(trace)

    # ------------------------------------------------------------------ flujo

    async def _run(self, req: AnalyzeRequest, trace: RequestTrace, can_notify: bool) -> AnalyzeResponse:
        cfg = self.config
        state = State.INPUT
        ctx = RequestContext(trace=trace)
        analyst = AnalystAgent(self.llm, self.registry, cfg.agents, cfg.policy)
        verifier = VerifierAgent(self.llm, cfg.agents)
        proposal: Proposal | None = None
        issues: list[str] = []
        feedback = ""
        prev_issues: set[str] | None = None
        corrections = 0
        output_retry_used = False
        cache_key: tuple | None = None
        message = ""

        while state not in (State.DONE, State.NO_RECOMMENDATION):
            if state is State.INPUT:
                with trace.stage("input"):
                    check = check_input(req, cfg.input)
                if not check.ok:
                    trace.guardrail("entrada", check.rule, check.reason)
                    trace.status = "rejected"
                    raise InputRejected(check.status_code, check.rule, check.reason, trace.request_id)
                state = State.CACHE

            elif state is State.CACHE:
                cache_key = self.cache.make_key(query=req.query, risk_profile=req.risk_profile)
                hit: AnalyzeResponse | None = self.cache.get(cache_key)
                if hit is not None:
                    trace.cached, trace.status, trace.decision = True, hit.status, self._decision(hit.recommendation)
                    trace.turn("cache", "respuesta_en_cache",
                               detail="la misma consulta ya se respondió con la última vela cerrada")
                    resp = hit.model_copy(update={"request_id": trace.request_id, "cached": True, "notified": False})
                    return await self._maybe_notify(req, resp, ctx, can_notify)
                analyst.start(req.query, req.risk_profile)
                state = State.ANALYZE

            elif state is State.ANALYZE:
                try:
                    with trace.stage("analyst"):
                        proposal = await analyst.propose(ctx)
                except LLMError as exc:
                    logger.warning("error del proveedor LLM: %s", exc)
                    message = "error del proveedor LLM"
                    trace.turn("analista", "error_proveedor", rnd=trace.rounds + 1, detail=message)
                    state = State.NO_RECOMMENDATION
                    continue
                if proposal is None:
                    message = "el analista no produjo una propuesta válida"
                    trace.turn("analista", "sin_propuesta", rnd=trace.rounds + 1,
                               detail="no devolvió un JSON válido según el esquema")
                    state = State.NO_RECOMMENDATION
                else:
                    trace.rounds += 1
                    trace.turn("analista", "propuesta", decision=proposal.decision, confidence=proposal.confidence,
                               entry=proposal.entry, stop_loss=proposal.stop_loss,
                               take_profit=proposal.take_profit, risk_reward=proposal.risk_reward)
                    state = State.HEURISTIC

            elif state is State.HEURISTIC:
                with trace.stage("heuristic"):
                    chk = heuristic_check(proposal, cfg.policy, ctx.known_sources,  # type: ignore[arg-type]
                                          price_references(ctx.market_snapshot))
                if chk.ok:
                    trace.turn("chequeo", "sin_problemas")
                    state = State.VERIFY
                else:
                    trace.heuristic_rejections += 1
                    issues, feedback = chk.issues, chk.feedback
                    trace.turn("chequeo", "rechazo", issues=issues, feedback=feedback)
                    state = State.FEEDBACK

            elif state is State.VERIFY:
                try:
                    with trace.stage("verifier"):
                        verdict = await verifier.verify(proposal, analyst.evidence, ctx)  # type: ignore[arg-type]
                except LLMError:
                    message = "error del proveedor LLM en el verificador"
                    trace.turn("verificador", "error_proveedor", detail=message)
                    state = State.NO_RECOMMENDATION
                    continue
                if verdict.approved:
                    trace.turn("verificador", "aprobado", issues=verdict.issues, feedback=verdict.feedback)
                    state = State.OUTPUT
                else:
                    issues, feedback = verdict.issues or ["rechazado sin detalle"], verdict.feedback
                    trace.turn("verificador", "rechazo", issues=issues, feedback=feedback)
                    state = State.FEEDBACK

            elif state is State.FEEDBACK:
                current = {i.strip().lower() for i in issues}
                if prev_issues is not None and current == prev_issues:
                    trace.halted_early = True
                    message = "parada temprana: el feedback se repite sin converger"
                    trace.turn("orquestador", "parada_temprana", detail=message)
                    state = State.NO_RECOMMENDATION
                    continue
                if corrections >= cfg.agents.max_feedback_rounds:
                    message = f"sin aprobación tras {corrections} rondas de corrección: " + "; ".join(issues)[:300]
                    trace.turn("orquestador", "sin_aprobacion", detail=message)
                    state = State.NO_RECOMMENDATION
                    continue
                prev_issues = current
                corrections += 1
                analyst.add_feedback(issues, feedback)
                state = State.ANALYZE

            elif state is State.OUTPUT:
                with trace.stage("output"):
                    result, disclaimer = finalize_output(proposal, cfg.policy,  # type: ignore[arg-type]
                                                         ctx.known_sources, price_references(ctx.market_snapshot))
                if result.ok:
                    trace.turn("salida", "reglas_ok")
                    state = State.ACTION
                elif not output_retry_used:
                    output_retry_used = True
                    trace.guardrail("salida", "reglas", "; ".join(result.issues))
                    trace.turn("salida", "rechazo", issues=result.issues, feedback=result.feedback)
                    analyst.add_feedback(result.issues, result.feedback)
                    state = State.ANALYZE
                else:
                    trace.guardrail("salida", "reglas", "; ".join(result.issues))
                    message = "la salida no superó el guardrail de salida"
                    trace.turn("salida", "rechazo_final", issues=result.issues, detail=message)
                    state = State.NO_RECOMMENDATION

            elif state is State.ACTION:
                trace.cited_sources = list(proposal.sources)  # type: ignore[union-attr]
                resp = AnalyzeResponse(
                    request_id=trace.request_id, status="approved", recommendation=proposal,
                    sources=self._sources(proposal, ctx), rounds=trace.rounds, read_only=ctx.read_only,
                    disclaimer=cfg.policy.disclaimer.strip(),
                    message="análisis en modo solo lectura: se detectó contenido externo sospechoso"
                    if ctx.read_only else "",
                )
                trace.status, trace.decision = "approved", proposal.decision  # type: ignore[union-attr]
                if cache_key is not None:
                    self.cache.set(cache_key, resp)
                return await self._maybe_notify(req, resp, ctx, can_notify)

        trace.status, trace.decision = "no_recommendation", "sin_recomendacion"
        return AnalyzeResponse(request_id=trace.request_id, status="no_recommendation", rounds=trace.rounds,
                               read_only=ctx.read_only, disclaimer=cfg.policy.disclaimer.strip(),
                               message=message or "sin recomendación")

    # ------------------------------------------------------------------ auxiliares

    async def _maybe_notify(self, req: AnalyzeRequest, resp: AnalyzeResponse, ctx: RequestContext,
                            can_notify: bool) -> AnalyzeResponse:
        """Acción final habilitada por código (no por el LLM)."""
        trace = ctx.trace
        if not req.notify or resp.status != "approved" or self.notifier is None:
            return resp
        if not can_notify:
            trace.guardrail("accion_final", "sin_permiso", "la clave no está en NOTIFY_API_KEYS")
            note = "la clave usada no tiene permiso para notificar"
            return resp.model_copy(update={"message": f"{resp.message}; {note}" if resp.message else note})
        if resp.read_only or ctx.read_only:
            trace.guardrail("accion_final", "solo_lectura", "no se notifica")
            return resp
        if resp.recommendation is None or resp.recommendation.decision != "long":
            return resp
        with trace.stage("action"):
            sent, reason = await self.notifier.notify(resp)
        if not sent:
            trace.guardrail("accion_final", reason)
        trace.notified = sent
        return resp.model_copy(update={"notified": sent})

    @staticmethod
    def _decision(p: Proposal | None) -> str:
        return p.decision if p else "sin_recomendacion"

    @staticmethod
    def _sources(p: Proposal | None, ctx: RequestContext) -> list[SourceRef]:
        out: list[SourceRef] = []
        for s in (p.sources if p else []):
            kind: Any = "tool" if s.startswith("tool:") else "news" if s.startswith("news:") else "kb"
            out.append(SourceRef(id=s, kind=kind, label=ctx.source_labels.get(s, "")))
        return out
