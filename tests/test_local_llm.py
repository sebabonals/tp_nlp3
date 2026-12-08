"""Modelos locales servidos con una API compatible con OpenAI (Ollama, LM Studio), sin red.

El servidor falso imita lo que hacen esos servidores y el cliente tiene que tolerar:
- ignora `tool_choice`;
- devuelve los argumentos de las herramientas como string JSON;
- si no se apaga con `reasoning_effort: "none"`, razona antes de responder. Ollama manda ese
  texto aparte (campo `reasoning`); otros servidores lo dejan en `content` entre `<think>`,
  con llaves adentro para que no se confunda con el JSON de la respuesta.
"""

import asyncio
import json
import logging

import httpx
import pytest

from app.agents.base import parse_json_object
from app.config import Settings
from app.llm import AnthropicClient, HeuristicFakeLLM, OpenAICompatibleClient, ToolCall, strip_reasoning
from app.schemas import AnalyzeRequest

MAIN, CHEAP = "qwen3:8b", "qwen3:4b"
REASONING = 'Reviso los indicadores: {"borrador": true}'
WARNING = "razona antes de responder"


def _to_internal(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                ToolCall(tc["id"], tc["function"]["name"], json.loads(tc["function"]["arguments"]))
                for tc in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _ollama_like(requests: list[dict], reasoning_in_content: bool):
    brain = HeuristicFakeLLM()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        role = "main" if body["model"] == MAIN else "cheap"
        # Como Ollama: `tool_choice` no se tiene en cuenta.
        resp = await brain.chat(_to_internal(body["messages"]), role=role, tools=body.get("tools"))
        msg: dict = {"role": "assistant", "content": resp.text}
        if body.get("reasoning_effort") != "none":
            if reasoning_in_content:
                msg["content"] = f"<think>{REASONING}</think>\n{resp.text}"
            else:
                msg["reasoning"] = REASONING
        if resp.tool_calls:
            msg["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                                 for tc in resp.tool_calls]
        return httpx.Response(200, json={"choices": [{"message": msg}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
    return handler


def _run(make_orchestrator, extra_body: str, reasoning_in_content: bool = False):  # noqa: ANN001
    requests: list[dict] = []
    s = Settings(_env_file=None, llm_provider="openai_compatible", llm_base_url="http://localhost:11434/v1",
                 llm_main_model=MAIN, llm_cheap_model=CHEAP, llm_extra_body=extra_body)
    transport = httpx.MockTransport(_ollama_like(requests, reasoning_in_content))
    client = OpenAICompatibleClient(s, httpx.AsyncClient(transport=transport))
    resp = asyncio.run(make_orchestrator(client).run(AnalyzeRequest(query="¿Conviene abrir un long en BTC ahora?")))
    return resp, requests


def test_local_model_end_to_end_without_reasoning(make_orchestrator, caplog):
    with caplog.at_level(logging.WARNING, logger="app.llm"):
        resp, requests = _run(make_orchestrator, '{"reasoning_effort": "none"}')
    assert resp.status == "approved" and resp.recommendation is not None
    assert all(r["reasoning_effort"] == "none" for r in requests)
    assert {r["model"] for r in requests} == {MAIN, CHEAP}
    assert any(m["role"] == "tool" for m in requests[1]["messages"])  # el 2.º turno lleva los resultados
    assert WARNING not in caplog.text


@pytest.mark.parametrize("reasoning_in_content", [False, True], ids=["campo_reasoning", "think_en_content"])
def test_local_model_end_to_end_with_reasoning(make_orchestrator, caplog, reasoning_in_content):
    with caplog.at_level(logging.WARNING, logger="app.llm"):
        resp, requests = _run(make_orchestrator, "", reasoning_in_content)
    assert resp.status == "approved" and resp.recommendation is not None
    assert all("reasoning_effort" not in r for r in requests)
    assert caplog.text.count(WARNING) == 1  # se avisa una sola vez, no en cada llamada


def test_strip_reasoning_variants():
    assert strip_reasoning('<think>uso {"a": 1}</think>\n{"decision": "long"}') == '{"decision": "long"}'
    assert strip_reasoning('pienso {"x": 1}</think>{"decision": "no_operar"}') == '{"decision": "no_operar"}'
    assert strip_reasoning('{"decision": "long"}<think>cortado por max_tokens') == '{"decision": "long"}'
    assert strip_reasoning("<THINK></THINK>  ok  ") == "ok"
    assert strip_reasoning("sin razonamiento") == "sin razonamiento"


def test_openai_compatible_extra_body_and_argument_formats():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '<think>{"borrador": true}</think>{"decision": "long"}',
            "tool_calls": [{"id": "c1", "function": {"name": "get_sentiment", "arguments": {"days": 2}}},
                           {"id": "c2", "function": {"name": "get_sentiment", "arguments": "[1, 2]"}}]}}]})

    s = Settings(_env_file=None, llm_extra_body='{"reasoning_effort": "none", "model": "pisado"}',
                 llm_main_model=MAIN)
    client = OpenAICompatibleClient(s, httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    r = asyncio.run(client.chat([{"role": "user", "content": "hola"}]))
    body = captured["body"]
    assert body["reasoning_effort"] == "none" and body["model"] == MAIN  # el extra no pisa el modelo
    assert parse_json_object(r.text) == {"decision": "long"}
    assert r.tool_calls[0].arguments == {"days": 2} and "__invalid_json__" in r.tool_calls[1].arguments


def test_llm_timeout_and_extra_body_validation():
    assert OpenAICompatibleClient(Settings(_env_file=None, llm_timeout_s=300))._timeout == 300
    assert AnthropicClient(Settings(_env_file=None))._timeout == 60
    for bad in ("{reasoning_effort: none}", "[1, 2]"):
        with pytest.raises(ValueError, match="LLM_EXTRA_BODY"):
            Settings(_env_file=None, llm_extra_body=bad)
    assert Settings(_env_file=None, llm_extra_body="  ").llm_extra_body_fields == {}
