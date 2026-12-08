import asyncio
import json

import httpx

from app.agents.base import parse_json_object
from app.cache import CandleCache, candle_bounds
from app.config import Settings
from app.llm import AnthropicClient, GeminiClient, OpenAICompatibleClient, ToolCall


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_candle_bounds():
    start, end = candle_bounds(4 * 3600 * 10 + 5)
    assert start == 4 * 3600 * 10 and end - start == 4 * 3600


def test_cache_expires_at_candle_close():
    clock = Clock(4 * 3600 * 100 + 60)
    cache = CandleCache(clock=clock)
    key = cache.make_key(query="BTC", risk_profile="moderado")
    cache.set(key, "valor")
    assert cache.get(key) == "valor"
    clock.t = 4 * 3600 * 101 + 1  # nueva vela
    assert cache.get(key) is None
    assert cache.make_key(query="BTC", risk_profile="moderado") != key


def test_cache_key_normalizes():
    cache = CandleCache(clock=Clock(0))
    assert cache.make_key(query=" BTC ") == cache.make_key(query="btc")


def test_parse_json_with_fences():
    assert parse_json_object('texto ```json\n{"a": {"b": 1}}\n``` fin') == {"a": {"b": 1}}
    assert parse_json_object('prefijo {"x": 2} sufijo') == {"x": 2}


MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hola"},
    {"role": "assistant", "content": "", "tool_calls": [ToolCall("t1", "get_sentiment", {"days": 7})]},
    {"role": "tool", "tool_call_id": "t1", "name": "get_sentiment", "content": "{}"},
]
TOOLS = [{"name": "get_sentiment", "description": "d", "parameters": {"type": "object", "title": "X",
                                                                      "properties": {}}}]


def _mock(response_json, captured):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["headers"] = request.headers
        return httpx.Response(200, json=response_json)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_anthropic_payload_and_parse():
    cap: dict = {}
    resp_json = {"content": [{"type": "text", "text": "ok"},
                             {"type": "tool_use", "id": "u1", "name": "get_sentiment", "input": {"days": 3}}],
                 "usage": {"input_tokens": 10, "output_tokens": 5}}
    s = Settings(_env_file=None, llm_api_key="k")
    r = asyncio.run(AnthropicClient(s, _mock(resp_json, cap)).chat(MESSAGES, tools=TOOLS))
    assert cap["body"]["system"] == "sys" and cap["headers"]["x-api-key"] == "k"
    assert cap["body"]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert r.tool_calls[0].arguments == {"days": 3} and r.input_tokens == 10 and r.model == "claude-sonnet-5-5"


def test_openai_compatible_payload_and_parse():
    cap: dict = {}
    resp_json = {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c1", "function": {"name": "get_sentiment", "arguments": '{"days": 2}'}}]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    s = Settings(_env_file=None, llm_base_url="http://localhost:1234/v1", llm_main_model="qwen")
    r = asyncio.run(OpenAICompatibleClient(s, _mock(resp_json, cap)).chat(MESSAGES, tools=TOOLS))
    assert cap["url"].endswith("/chat/completions") and cap["body"]["messages"][-1]["role"] == "tool"
    assert r.tool_calls[0].arguments == {"days": 2} and r.model == "qwen"


def test_gemini_payload_and_parse():
    cap: dict = {}
    resp_json = {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_sentiment", "args": {}}}]}}],
                 "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2}}
    s = Settings(_env_file=None, llm_main_model="gemini-flash")
    r = asyncio.run(GeminiClient(s, _mock(resp_json, cap)).chat(MESSAGES, tools=TOOLS))
    params = cap["body"]["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "title" not in params and "gemini-flash:generateContent" in cap["url"]
    assert r.tool_calls[0].name == "get_sentiment" and r.output_tokens == 2


# ------------------------------------------------------------------ robustez de la capa LLM

import pytest  # noqa: E402

from app.llm import LLMError  # noqa: E402


def _client(handler):  # noqa: ANN001
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_transport_error_becomes_llm_error_after_retries():
    attempts = []

    def handler(request):  # noqa: ANN001
        attempts.append(1)
        raise httpx.ConnectError("sin red", request=request)

    s = Settings(_env_file=None, llm_api_key="k")
    with pytest.raises(LLMError, match="reintentos agotados"):
        asyncio.run(AnthropicClient(s, _client(handler), retry_backoff_s=0).chat(MESSAGES))
    assert len(attempts) == 3


def test_retry_then_success_on_503():
    calls = []

    def handler(request):  # noqa: ANN001
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "usage": {}})

    s = Settings(_env_file=None)
    r = asyncio.run(AnthropicClient(s, _client(handler), retry_backoff_s=0).chat(MESSAGES))
    assert r.text == "ok" and len(calls) == 2


def test_http_400_includes_provider_message():
    def handler(request):  # noqa: ANN001
        return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "mal pedido"}})

    with pytest.raises(LLMError, match="HTTP 400: mal pedido"):
        asyncio.run(AnthropicClient(Settings(_env_file=None), _client(handler)).chat(MESSAGES))


def test_non_json_response_is_llm_error():
    def handler(request):  # noqa: ANN001
        return httpx.Response(200, text="<html>proxy</html>")

    with pytest.raises(LLMError, match="no es JSON"):
        asyncio.run(OpenAICompatibleClient(Settings(_env_file=None), _client(handler)).chat(MESSAGES))


def test_tool_choice_none_per_provider():
    s = Settings(_env_file=None)
    cap: dict = {}
    asyncio.run(AnthropicClient(s, _mock({"content": [], "usage": {}}, cap)).chat(MESSAGES, tools=TOOLS,
                                                                                tool_choice="none"))
    assert cap["body"]["tool_choice"] == {"type": "none"} and cap["body"]["tools"]
    asyncio.run(OpenAICompatibleClient(s, _mock({"choices": [{"message": {"content": "x"}}]}, cap)).chat(
        MESSAGES, tools=TOOLS, tool_choice="none"))
    assert cap["body"]["tool_choice"] == "none" and cap["body"]["tools"]
    asyncio.run(GeminiClient(s, _mock({"candidates": []}, cap)).chat(MESSAGES, tools=TOOLS, tool_choice="none"))
    assert cap["body"]["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"


def test_anthropic_empty_assistant_and_system():
    cap: dict = {}
    msgs = [{"role": "user", "content": "hola"}, {"role": "assistant", "content": ""},
            {"role": "user", "content": "de nuevo"}]
    asyncio.run(AnthropicClient(Settings(_env_file=None), _mock({"content": [], "usage": {}}, cap)).chat(msgs))
    assert "system" not in cap["body"]
    assert cap["body"]["messages"][1]["content"] == "(sin texto)"


def test_analyst_forced_final_keeps_tools_with_tool_choice_none(config, make_registry, ctx, scripted):
    from app.agents.analyst import AnalystAgent
    from app.llm import LLMResponse

    cfg = config.agents.model_copy(update={"max_tool_steps": 1})
    tool_turn = LLMResponse(tool_calls=[ToolCall("a", "get_sentiment", {"days": 7})])
    final = LLMResponse(text='{"decision": "no_operar", "confidence": "baja", "rationale": "x", '
                             '"sources": ["tool:get_sentiment"]}')
    llm = scripted(main=[tool_turn, final])
    agent = AnalystAgent(llm, make_registry(), cfg, config.policy)
    agent.start("¿long en BTC?", "moderado")
    proposal = asyncio.run(agent.propose(ctx))
    assert proposal.decision == "no_operar"
    assert llm.calls[0]["tool_choice"] == "auto"
    assert llm.calls[1]["tool_choice"] == "none" and llm.calls[1]["tools"]
