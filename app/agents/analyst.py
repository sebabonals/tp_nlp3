"""Agente analista: tool calling → propuesta JSON validada con Pydantic.

La conversación se conserva entre rondas de feedback, así las herramientas ya
invocadas no se vuelven a pedir (y si se piden, el registro las deduplica).
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from app.agents.base import load_prompt, parse_json_object, record_call
from app.config import AgentsConfig, PolicyConfig
from app.llm import LLMClient
from app.schemas import Proposal
from app.tools.registry import RequestContext, ToolRegistry

logger = logging.getLogger("app.agents.analyst")

JSON_RETRY_MSG = ("Tu respuesta no es un JSON válido según el esquema. Error: {error}. "
                  "Respondé solo con el objeto JSON de la propuesta.")
FORCE_FINAL_MSG = "Ya tenés los datos necesarios. Respondé ahora solo con el JSON final de la propuesta."
FEEDBACK_MSG = ("Revisión de tu propuesta. Problemas: {issues}. Indicaciones: {feedback}\n"
                "Devolvé la propuesta corregida, solo en JSON.")


class AnalystAgent:
    name = "analyst"

    def __init__(self, llm: LLMClient, registry: ToolRegistry, cfg: AgentsConfig, policy: PolicyConfig):
        self.llm, self.registry, self.cfg, self.policy = llm, registry, cfg, policy
        self.messages: list[dict[str, Any]] = []

    def start(self, query: str, risk_profile: str) -> None:
        system = load_prompt("analyst", min_risk_reward=self.policy.min_risk_reward, risk_profile=risk_profile)
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]

    def add_feedback(self, issues: list[str], feedback: str) -> None:
        self.messages.append({"role": "user", "content": FEEDBACK_MSG.format(
            issues="; ".join(issues) or "ninguno", feedback=feedback or "-")})

    @property
    def evidence(self) -> list[str]:
        """Salidas de herramientas que vio el analista (se comparten con el verificador)."""
        return [m["content"] for m in self.messages if m["role"] == "tool" and "datos_calculados" in m["content"]]

    async def _call(self, ctx: RequestContext, with_tools: bool):
        # Las herramientas se declaran siempre: un historial con llamadas a herramientas sin `tools`
        # es rechazado por algunos proveedores. Para forzar la respuesta final se usa tool_choice="none".
        resp = await self.llm.chat(self.messages, role="main", tools=self.registry.schemas(),
                                   tool_choice="auto" if with_tools else "none",
                                   max_tokens=self.cfg.analyst_max_tokens, temperature=self.cfg.temperature)
        record_call(ctx.trace, self.name, resp)
        return resp

    async def propose(self, ctx: RequestContext) -> Proposal | None:
        """Corre el bucle de herramientas hasta obtener una propuesta válida (o None)."""
        steps = 0
        json_retries = 0
        with_tools = True
        while True:
            resp = await self._call(ctx, with_tools)
            if resp.tool_calls and with_tools:
                steps += 1
                self.messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
                results = await self.registry.execute(resp.tool_calls, ctx)
                for r in results:
                    self.messages.append({"role": "tool", "tool_call_id": r.call_id, "name": r.name,
                                          "content": r.content if r.ok else f"ERROR: {r.error}"})
                if steps >= self.cfg.max_tool_steps:
                    self.messages.append({"role": "user", "content": FORCE_FINAL_MSG})
                    with_tools = False
                continue

            self.messages.append({"role": "assistant", "content": resp.text})
            try:
                return Proposal.model_validate(parse_json_object(resp.text))
            except (ValueError, ValidationError) as exc:
                json_retries += 1
                ctx.trace.guardrail("salida", "esquema_analista", str(exc)[:200])
                if json_retries > 1:
                    logger.info("el analista no devolvió un JSON válido tras el reintento")
                    return None
                self.messages.append({"role": "user", "content": JSON_RETRY_MSG.format(error=str(exc)[:300])})
