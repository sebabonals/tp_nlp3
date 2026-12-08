"""Contratos Pydantic: solicitud, propuesta del analista, veredicto y respuesta."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_CONFIDENCE_ALIASES = {"low": "baja", "medium": "media", "high": "alta"}


class AnalyzeRequest(BaseModel):
    """Solicitud del usuario a POST /analyze."""

    query: str = Field(
        default="¿Conviene abrir un long en BTC ahora?",
        min_length=3,
        max_length=2000,  # el guardrail de entrada aplica el límite fino de config.yaml
    )
    risk_profile: Literal["conservador", "moderado", "agresivo"] = "moderado"
    notify: bool = False

    model_config = {"extra": "forbid"}


def compute_risk_reward(entry: float, stop_loss: float, take_profit: float) -> float:
    """R/R = (TP - entrada) / (entrada - SL). Se calcula en código, nunca en el LLM."""
    risk = entry - stop_loss
    if risk <= 0:
        return 0.0
    return round((take_profit - entry) / risk, 2)


class Proposal(BaseModel):
    """Propuesta del agente analista."""

    decision: Literal["long", "no_operar"]
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    risk_reward: float | None = None
    confidence: Literal["baja", "media", "alta"]
    rationale: str = Field(min_length=1, max_length=1500)
    sources: list[str] = Field(default_factory=list)

    @field_validator("decision", mode="before")
    @classmethod
    def _norm_decision(cls, v: Any) -> Any:
        """Acepta variantes de formato ("Long", "no operar", "NO-OPERAR"): no depende del proveedor."""
        if isinstance(v, str):
            return re.sub(r"[\s\-]+", "_", v.strip().lower())
        return v

    @field_validator("confidence", mode="before")
    @classmethod
    def _norm_confidence(cls, v: Any) -> Any:
        if isinstance(v, str):
            t = v.strip().lower()
            return _CONFIDENCE_ALIASES.get(t, t)
        return v

    @field_validator("sources", mode="before")
    @classmethod
    def _norm_sources(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @field_validator("entry", "stop_loss", "take_profit")
    @classmethod
    def _positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("los precios deben ser positivos")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "Proposal":
        prices = (self.entry, self.stop_loss, self.take_profit)
        if self.decision == "long":
            if any(p is None for p in prices):
                raise ValueError("con decision='long' se requieren entry, stop_loss y take_profit")
            # El valor que haya mandado el LLM se descarta: se recalcula en código.
            self.risk_reward = compute_risk_reward(*prices)  # type: ignore[arg-type]
        else:
            self.entry = self.stop_loss = self.take_profit = None
            self.risk_reward = None
        return self


class Verdict(BaseModel):
    """Veredicto del agente verificador."""

    approved: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""


class SourceRef(BaseModel):
    id: str
    kind: Literal["tool", "kb", "news"]
    label: str = ""


class LLMCallInfo(BaseModel):
    agent: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class DialogueTurn(BaseModel):
    """Un paso del diálogo entre agentes: propuesta, chequeo automático, veredicto o regla de salida."""

    round: int
    agent: Literal["analista", "chequeo", "verificador", "salida", "orquestador", "cache"]
    event: str
    decision: str | None = None
    confidence: str | None = None
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    risk_reward: float | None = None
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""
    detail: str = ""


class Telemetry(BaseModel):
    """Métricas de esta solicitud: las mismas que quedan en la auditoría (textos recortados)."""

    latency_ms: float
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    llm_calls: list[LLMCallInfo] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    tools_invoked: list[str] = Field(default_factory=list)
    tool_latency_ms: dict[str, float] = Field(default_factory=dict)  # suma por herramienta
    duplicate_tool_calls_avoided: int = 0
    kb_chunks_retrieved: int = 0
    kb_chunks_cited: int = 0
    heuristic_rejections: int = 0
    guardrails: list[str] = Field(default_factory=list)  # "punto/regla"
    dialogue: list[DialogueTurn] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    request_id: str
    status: Literal["approved", "no_recommendation"]
    recommendation: Proposal | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    rounds: int = 0
    cached: bool = False
    read_only: bool = False
    notified: bool = False
    disclaimer: str
    message: str = ""
    telemetry: Telemetry | None = None


class Candle(BaseModel):
    time: str  # apertura de la vela, ISO 8601 en UTC
    open: float
    high: float
    low: float
    close: float
    volume: float
    ema20: float | None = None
    ema50: float | None = None
    rsi14: float | None = None
    closed: bool = True  # False: vela en curso (los agentes no la usan para las señales)


class MarketResponse(BaseModel):
    """Velas e indicadores para graficar, calculados con el mismo código que usan los agentes."""

    symbol: str
    interval: str
    source: str
    candles: list[Candle]
    summary: dict[str, Any]  # lo que recibe el analista: última vela cerrada, indicadores y niveles


class EvaluationRun(BaseModel):
    key: str
    mode: Literal["live", "offline"]
    stamp: str  # fecha y hora de la corrida (UTC), tal como figura en la clave


class EvaluationResponse(BaseModel):
    runs: list[EvaluationRun]  # las más recientes primero
    selected: EvaluationRun
    results: dict[str, Any]  # salida de eval/run_eval.py


class Chunk(BaseModel):
    """Fragmento del RAG con metadatos."""

    id: str
    doc_id: str
    text: str
    source: str
    date: str = ""
    content_type: str = ""
    title: str = ""
    score: float = 0.0


class ToolResult(BaseModel):
    """Resultado de una herramienta tras pasar por el guardrail de herramientas."""

    call_id: str
    name: str
    ok: bool
    content: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    deduplicated: bool = False
    source_ids: list[str] = Field(default_factory=list)
