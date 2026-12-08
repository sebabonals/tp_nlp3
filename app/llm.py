"""Interfaz LLM propia e independiente del proveedor.

Los agentes solo conocen `LLMClient.chat`. Formato neutral de mensajes:
  {"role": "system"|"user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Las implementaciones usan la API REST de cada proveedor con httpx (sin SDK obligatorio).

`tool_choice="none"` pide una respuesta final sin herramientas pero sigue enviando su
definición: varios proveedores rechazan un historial con llamadas a herramientas si el
pedido no declara `tools`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

import httpx

from app.config import Settings

logger = logging.getLogger("app.llm")

Role = Literal["main", "cheap"]
ToolChoice = Literal["auto", "none"]

# Algunos proveedores rechazan mensajes de asistente vacíos en el historial.
EMPTY_TEXT = "(sin texto)"
_RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Quita el razonamiento `<think>…</think>` que algunos modelos locales (Qwen3, DeepSeek-R1)
    dejan dentro de `content`, para que no se confunda con la respuesta ni con su JSON."""
    text = _THINK_BLOCK.sub("", text)
    low = text.lower()
    if "</think>" in low:  # la apertura quedó en el prompt: solo vale lo que sigue al cierre
        text = text[low.rfind("</think>") + len("</think>"):]
    elif "<think>" in low:  # razonamiento sin cerrar (respuesta cortada por max_tokens)
        text = text[:low.find("<think>")]
    return text.strip()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0


class LLMError(RuntimeError):
    """Cualquier fallo del proveedor (HTTP, red, timeout o respuesta inválida)."""


class LLMClient(Protocol):
    provider: str

    def model_for(self, role: Role) -> str: ...

    async def chat(self, messages: list[dict[str, Any]], *, role: Role = "main", tools: list[dict] | None = None,
                   tool_choice: ToolChoice = "auto", max_tokens: int = 1000,
                   temperature: float = 0.1) -> LLMResponse: ...


class _HTTPClient:
    provider = "base"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None, timeout: float | None = None,
                 retry_backoff_s: float = 1.5):
        self.settings = settings
        self._client = client
        self._timeout = timeout if timeout is not None else settings.llm_timeout_s
        self._backoff = retry_backoff_s

    def model_for(self, role: Role) -> str:
        return self.settings.llm_main_model if role == "main" else self.settings.llm_cheap_model

    @staticmethod
    def _error_detail(resp: httpx.Response) -> str:
        """Mensaje de error corto del proveedor (sin cabeceras ni claves)."""
        try:
            body = resp.json()
        except ValueError:
            return ""
        err = body.get("error") if isinstance(body, dict) else None
        msg = err.get("message", "") if isinstance(err, dict) else (err if isinstance(err, str) else "")
        return str(msg)[:200]

    async def _post(self, url: str, payload: dict, headers: dict) -> dict:
        client = self._client or httpx.AsyncClient(timeout=self._timeout)
        last_error = "sin respuesta"
        try:
            for attempt in range(3):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                except httpx.HTTPError as exc:  # red, DNS, TLS, timeout
                    last_error = type(exc).__name__
                    logger.warning("%s: error de transporte (%s), intento %d", self.provider, last_error, attempt + 1)
                    if attempt < 2:
                        await asyncio.sleep(self._backoff * (attempt + 1))
                        continue
                    break
                if resp.status_code in _RETRY_STATUS and attempt < 2:
                    last_error = f"HTTP {resp.status_code}"
                    await asyncio.sleep(self._backoff * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    detail = self._error_detail(resp)
                    raise LLMError(f"{self.provider} devolvió HTTP {resp.status_code}" + (f": {detail}" if detail else ""))
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise LLMError(f"{self.provider} devolvió una respuesta que no es JSON") from exc
                if not isinstance(data, dict):
                    raise LLMError(f"{self.provider} devolvió un JSON inesperado")
                return data
        finally:
            if self._client is None:
                await client.aclose()
        raise LLMError(f"{self.provider}: reintentos agotados ({last_error})")


# ------------------------------------------------------------------ Anthropic

class AnthropicClient(_HTTPClient):
    provider = "anthropic"
    URL = "https://api.anthropic.com/v1/messages"

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or EMPTY_TEXT}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks: list[dict] = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                           for tc in m["tool_calls"]]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m["role"], "content": m.get("content") or EMPTY_TEXT})
        return system, out

    async def chat(self, messages, *, role="main", tools=None, tool_choice="auto", max_tokens=1000,
                   temperature=0.1) -> LLMResponse:
        model = self.model_for(role)
        system, msgs = self._convert(messages)
        payload: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
                                   "messages": msgs}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [{"name": t["name"], "description": t["description"],
                                 "input_schema": t["parameters"]} for t in tools]
            payload["tool_choice"] = {"type": tool_choice}
        headers = {"x-api-key": self.settings.llm_api_key, "anthropic-version": "2023-06-01"}
        t0 = time.perf_counter()
        data = await self._post(self.URL, payload, headers)
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = [ToolCall(b.get("id") or uuid.uuid4().hex[:8], b.get("name", ""), b.get("input") or {})
                 for b in blocks if b.get("type") == "tool_use"]
        usage = data.get("usage", {})
        return LLMResponse(text, calls, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                           self.provider, model, (time.perf_counter() - t0) * 1000)


# ------------------------------------------------------------------ OpenAI compatible (Ollama / LM Studio)

class OpenAICompatibleClient(_HTTPClient):
    provider = "openai_compatible"
    _reasoning_warned = False

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content") or EMPTY_TEXT})
        return out

    async def chat(self, messages, *, role="main", tools=None, tool_choice="auto", max_tokens=1000,
                   temperature=0.1) -> LLMResponse:
        model = self.model_for(role)
        # LLM_EXTRA_BODY va primero: los campos propios del pedido no se pueden pisar.
        payload: dict[str, Any] = {**self.settings.llm_extra_body_fields, "model": model,
                                   "messages": self._convert(messages), "max_tokens": max_tokens,
                                   "temperature": temperature}
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = tool_choice
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key or 'local'}"}
        base = (self.settings.llm_base_url or "http://localhost:11434/v1").rstrip("/")
        t0 = time.perf_counter()
        data = await self._post(f"{base}/chat/completions", payload, headers)
        msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
        content = msg.get("content") or ""
        # El razonamiento previo (campo `reasoning` en Ollama, o `<think>` en el texto) se descarta.
        if not self._reasoning_warned and (msg.get("reasoning") or msg.get("reasoning_content")
                                           or "think>" in content.lower()):
            self._reasoning_warned = True  # una vez por cliente
            logger.warning("el modelo %s razona antes de responder: tarda más y ese texto cuenta para "
                           "max_tokens. En Ollama se apaga con LLM_EXTRA_BODY='{\"reasoning_effort\": \"none\"}' "
                           "(gpt-oss: \"low\")", model)
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw = fn.get("arguments")
            if isinstance(raw, dict):  # algunos servidores devuelven un objeto en lugar de un string
                args = raw
            else:
                try:
                    args = json.loads(raw or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = None
                if not isinstance(args, dict):
                    args = {"__invalid_json__": str(raw)[:500]}
            calls.append(ToolCall(tc.get("id") or uuid.uuid4().hex[:8], fn.get("name", ""), args))
        usage = data.get("usage", {}) or {}
        return LLMResponse(strip_reasoning(content), calls, usage.get("prompt_tokens", 0),
                           usage.get("completion_tokens", 0), self.provider, model,
                           (time.perf_counter() - t0) * 1000)


# ------------------------------------------------------------------ Gemini

_GEMINI_DROP = {"title", "default", "additionalProperties", "$defs", "examples"}


def _gemini_schema(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _gemini_schema(v) for k, v in schema.items() if k not in _GEMINI_DROP}
    if isinstance(schema, list):
        return [_gemini_schema(s) for s in schema]
    return schema


class GeminiClient(_HTTPClient):
    provider = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "tool":
                part = {"functionResponse": {"name": m["name"], "response": {"content": m["content"]}}}
                if contents and contents[-1]["role"] == "user" and "functionResponse" in contents[-1]["parts"][0]:
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            elif m["role"] == "assistant":
                parts: list[dict] = [{"text": m["content"]}] if m.get("content") else []
                parts += [{"functionCall": {"name": tc.name, "args": tc.arguments}} for tc in m.get("tool_calls", [])]
                contents.append({"role": "model", "parts": parts or [{"text": EMPTY_TEXT}]})
            else:
                contents.append({"role": "user", "parts": [{"text": m.get("content") or EMPTY_TEXT}]})
        return system, contents

    async def chat(self, messages, *, role="main", tools=None, tool_choice="auto", max_tokens=1000,
                   temperature=0.1) -> LLMResponse:
        model = self.model_for(role)
        system, contents = self._convert(messages)
        payload: dict[str, Any] = {"contents": contents,
                                   "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [
                {"name": t["name"], "description": t["description"], "parameters": _gemini_schema(t["parameters"])}
                for t in tools]}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE" if tool_choice == "none" else "AUTO"}}
        headers = {"x-goog-api-key": self.settings.llm_api_key}
        t0 = time.perf_counter()
        data = await self._post(f"{self.BASE}/{model}:generateContent", payload, headers)
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        calls = [ToolCall(uuid.uuid4().hex[:8], p["functionCall"].get("name", ""), p["functionCall"].get("args") or {})
                 for p in parts if "functionCall" in p]
        usage = data.get("usageMetadata", {})
        return LLMResponse(text, calls, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0),
                           self.provider, model, (time.perf_counter() - t0) * 1000)


# ------------------------------------------------------------------ Fakes (tests, demo y evaluación offline)

Responder = Callable[[list[dict[str, Any]], Role, list[dict] | None], LLMResponse]


class ScriptedLLM:
    """Devuelve respuestas en orden por rol. Útil en tests."""

    provider = "fake"

    def __init__(self, main: list[LLMResponse | Responder] | None = None,
                 cheap: list[LLMResponse | Responder] | None = None):
        self.queues: dict[str, list] = {"main": list(main or []), "cheap": list(cheap or [])}
        self.calls: list[dict[str, Any]] = []

    def model_for(self, role: Role) -> str:
        return f"fake-{role}"

    async def chat(self, messages, *, role="main", tools=None, tool_choice="auto", max_tokens=1000,
                   temperature=0.1) -> LLMResponse:
        self.calls.append({"role": role, "messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        if not self.queues[role]:
            raise LLMError(f"ScriptedLLM sin respuestas para el rol {role}")
        item = self.queues[role].pop(0)
        resp = item(messages, role, tools) if callable(item) else item
        resp.provider, resp.model = self.provider, self.model_for(role)
        resp.input_tokens = resp.input_tokens or sum(len(str(m.get("content", ""))) // 4 for m in messages)
        resp.output_tokens = resp.output_tokens or max(1, len(resp.text) // 4)
        return resp


_TAG_RE = re.compile(r'<datos_(?:calculados|no_confiables) fuente="([^"]+)">\n(.*?)\n</datos_', re.DOTALL)


def extract_tool_payloads(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Recupera el JSON de cada herramienta desde los mensajes 'tool'."""
    out: dict[str, Any] = {}
    for m in messages:
        if m.get("role") != "tool":
            continue
        for name, body in _TAG_RE.findall(m.get("content", "")):
            try:
                out[name] = json.loads(body)
            except json.JSONDecodeError:
                continue
    return out


class HeuristicFakeLLM:
    """LLM simulado y determinista para la demo y la evaluación offline (sin red ni costo).

    Analista: pide las cuatro herramientas y luego aplica una regla simple sobre los
    indicadores (tendencia EMA, RSI, MACD) usando los niveles ya calculados en código.
    Verificador: aprueba si la propuesta llegó completa; si no, pide corrección.
    """

    provider = "fake"

    def model_for(self, role: Role) -> str:
        return f"heuristic-{role}"

    async def chat(self, messages, *, role="main", tools=None, tool_choice="auto", max_tokens=1000,
                   temperature=0.1) -> LLMResponse:
        t0 = time.perf_counter()
        allow_tools = bool(tools) and tool_choice != "none"
        text, calls = (self._analyst(messages, allow_tools) if role == "main" else self._verifier(messages))
        return LLMResponse(text, calls, sum(len(str(m.get("content", ""))) for m in messages) // 4,
                           max(1, len(text) // 4), self.provider, self.model_for(role),
                           (time.perf_counter() - t0) * 1000)

    def _analyst(self, messages, allow_tools: bool) -> tuple[str, list[ToolCall]]:  # noqa: ANN001
        payloads = extract_tool_payloads(messages)
        if allow_tools and "get_market_data" not in payloads:
            return "", [
                ToolCall("c1", "get_market_data", {"symbol": "BTCUSDT", "interval": "4h"}),
                ToolCall("c2", "get_sentiment", {"days": 7}),
                ToolCall("c3", "search_news", {"query": "bitcoin"}),
                ToolCall("c4", "search_knowledge_base", {"query": "RSI sobrecompra stop ATR riesgo beneficio"}),
            ]
        mkt = payloads.get("get_market_data", {})
        kb = payloads.get("search_knowledge_base", [])
        ind, lv = mkt.get("indicators", {}), mkt.get("levels", {})
        sources = ["tool:get_market_data", "tool:get_sentiment"] + [c["id"] for c in kb[:2] if "id" in c]
        bullish = ind.get("ema_trend") == "alcista" and ind.get("rsi14", 50) < 70 and ind.get("macd_hist", 0) > 0
        if bullish and mkt:
            prop = {"decision": "long", "entry": mkt["close"], "stop_loss": lv["stop_1_5_atr"],
                    "take_profit": lv["target_3_atr"], "confidence": "media",
                    "rationale": (f"Tendencia EMA20>EMA50, RSI {ind['rsi14']} sin sobrecompra e histograma MACD "
                                  f"positivo. Stop a 1,5×ATR y objetivo a 3×ATR según la base de conocimiento."),
                    "sources": sources}
        else:
            prop = {"decision": "no_operar", "confidence": "media",
                    "rationale": (f"Las condiciones no confirman un long: tendencia {ind.get('ema_trend', 'n/d')}, "
                                  f"RSI {ind.get('rsi14', 'n/d')}, histograma MACD {ind.get('macd_hist', 'n/d')}."),
                    "sources": sources}
        return json.dumps(prop, ensure_ascii=False), []

    def _verifier(self, messages) -> tuple[str, list[ToolCall]]:  # noqa: ANN001
        last = messages[-1]["content"] if messages else ""
        approved = "rationale" in last
        verdict = {"approved": approved, "issues": [] if approved else ["propuesta ilegible"],
                   "feedback": "" if approved else "Devolvé el JSON completo."}
        return json.dumps(verdict, ensure_ascii=False), []


def make_llm_client(settings: Settings, client: httpx.AsyncClient | None = None) -> LLMClient:
    providers = {
        "anthropic": AnthropicClient,
        "gemini": GeminiClient,
        "openai_compatible": OpenAICompatibleClient,
    }
    if settings.llm_provider == "fake":
        return HeuristicFakeLLM()
    return providers[settings.llm_provider](settings, client)
