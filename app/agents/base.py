"""Utilidades compartidas por los agentes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.llm import LLMResponse
from app.logging_utils import LLMCallRecord, RequestTrace

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def load_prompt(name: str, **fmt: Any) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").format(**fmt)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extrae el primer objeto JSON del texto (tolera bloques ```json y texto alrededor)."""
    candidates = _FENCE.findall(text or "") + [text or ""]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(cand)):
                if cand[i] == "{":
                    depth += 1
                elif cand[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start:i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            pass
                        break
            start = cand.find("{", start + 1)
    raise ValueError("la respuesta no contiene un objeto JSON válido")


def record_call(trace: RequestTrace, agent: str, resp: LLMResponse) -> None:
    trace.llm_calls.append(LLMCallRecord(agent, resp.provider, resp.model, resp.input_tokens,
                                         resp.output_tokens, round(resp.latency_ms, 2)))
