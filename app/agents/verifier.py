"""Agente verificador: revisa la coherencia de la propuesta con el modelo económico."""

from __future__ import annotations

from pydantic import ValidationError

from app.agents.base import load_prompt, parse_json_object, record_call
from app.config import AgentsConfig
from app.llm import LLMClient
from app.schemas import Proposal, Verdict
from app.tools.registry import RequestContext


class VerifierAgent:
    name = "verifier"

    def __init__(self, llm: LLMClient, cfg: AgentsConfig):
        self.llm, self.cfg = llm, cfg
        self.system = load_prompt("verifier")

    async def verify(self, proposal: Proposal, evidence: list[str], ctx: RequestContext) -> Verdict:
        user = ("Datos calculados que recibió el analista:\n" + "\n".join(evidence) +
                "\n\nPropuesta a revisar:\n" + proposal.model_dump_json())
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        for attempt in range(2):
            resp = await self.llm.chat(messages, role="cheap", max_tokens=self.cfg.verifier_max_tokens,
                                       temperature=0.0)
            record_call(ctx.trace, self.name, resp)
            try:
                return Verdict.model_validate(parse_json_object(resp.text))
            except (ValueError, ValidationError) as exc:
                ctx.trace.guardrail("salida", "esquema_verificador", str(exc)[:200])
                messages += [{"role": "assistant", "content": resp.text},
                             {"role": "user", "content": f"JSON inválido ({str(exc)[:200]}). Respondé solo el JSON."}]
        return Verdict(approved=False, issues=["el verificador no devolvió un veredicto válido"],
                       feedback="Revisá la propuesta y devolvela de nuevo.")
