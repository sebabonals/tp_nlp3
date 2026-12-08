"""Configuración: secretos desde .env (pydantic-settings) y parámetros desde config.yaml."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


class Settings(BaseSettings):
    """Variables de entorno (secretos y selección de proveedor)."""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    api_keys: str = ""
    # Subconjunto de API_KEYS que puede disparar la acción final (webhook). Vacío: ninguna.
    notify_api_keys: str = ""
    llm_provider: Literal["anthropic", "gemini", "openai_compatible", "fake"] = "anthropic"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_main_model: str = "claude-sonnet-5-5"
    llm_cheap_model: str = "claude-haiku-5-5"
    # Segundos por llamada al LLM. Los modelos locales tardan más (300).
    llm_timeout_s: float = Field(60.0, gt=0)
    # Solo openai_compatible: objeto JSON con campos extra para el cuerpo de la solicitud,
    # por ejemplo {"think": false} para que Qwen3 en Ollama no razone antes de responder.
    llm_extra_body: str = ""
    webhook_kind: Literal["slack", "discord"] = "slack"
    webhook_url: str = ""
    notify_max_per_hour: int = 6
    min_risk_reward: float | None = None
    rate_limit_per_minute: int = 10       # POST /analyze por clave (cada análisis llama al LLM)
    read_rate_limit_per_minute: int = 60  # GET /market, /metrics y /evaluation por clave (no llaman al LLM)
    auth_fail_limit_per_minute: int = 20  # intentos con clave inválida por IP antes de responder 429
    max_body_bytes: int = 16_384
    log_level: str = "INFO"
    data_mode: Literal["live", "offline"] = "live"  # offline: datos sintéticos, sin red (demo y eval)

    # Almacenamiento de objetos (S3 / MinIO): índice, auditoría, resultados y modelos. Nada en disco.
    storage: Literal["minio", "memory"] = "minio"
    s3_endpoint: str = "localhost:9000"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_bucket: str = "api-agentes-btc"
    s3_secure: bool = True
    s3_region: str = ""
    s3_create_bucket: bool = False

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def notify_key_set(self) -> set[str]:
        """Solo cuentan las claves que además están en API_KEYS."""
        return {k.strip() for k in self.notify_api_keys.split(",") if k.strip()} & self.api_key_set

    @field_validator("llm_extra_body")
    @classmethod
    def _extra_body_is_json_object(cls, v: str) -> str:
        v = v.strip()
        if v:
            try:
                obj = json.loads(v)
            except json.JSONDecodeError as exc:
                raise ValueError(f"LLM_EXTRA_BODY no es JSON válido ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise ValueError('LLM_EXTRA_BODY tiene que ser un objeto JSON, por ejemplo {"reasoning_effort": "none"}')
        return v

    @property
    def llm_extra_body_fields(self) -> dict[str, Any]:
        return json.loads(self.llm_extra_body) if self.llm_extra_body else {}


class MarketConfig(BaseModel):
    symbol: str = "BTCUSDT"
    interval: str = "4h"
    limit: int = 200
    base_url: str = "https://data-api.binance.vision"


class NewsConfig(BaseModel):
    base_url: str = "https://cryptocurrency.cv"
    search_path: str = "/api/search"
    latest_path: str = "/api/news"
    cache_ttl_seconds: float = 600.0
    max_items: int = 8
    max_age_hours: int = 72
    summary_max_chars: int = 400


class SentimentConfig(BaseModel):
    base_url: str = "https://api.alternative.me/fng/"


class RagConfig(BaseModel):
    kb_dir: str = "data/kb"
    index_prefix: str = "rag/index"      # prefijo del índice vectorial en el almacén de objetos
    models_prefix: str = "models"        # prefijo de los modelos de Hugging Face en el almacén
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = "main"     # fijar un commit para reproducibilidad estricta
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_revision: str = "main"
    max_tokens_chunk: int = 200
    overlap: int = 60
    top_retrieve: int = 30
    top_final: int = Field(4, ge=1, le=10)
    per_doc_cap: int = 2
    rrf_k: float = 60.0
    min_rerank_score: float | None = None  # umbral de relevancia del cross-encoder (calibrar en la eval live)
    use_bm25: bool = True
    use_vector: bool = True
    use_rerank: bool = True


class ToolsConfig(BaseModel):
    timeout_seconds: float = 10.0
    max_calls_per_request: int = 8
    allowlist: list[str] = Field(default_factory=list)


class AgentsConfig(BaseModel):
    max_tool_steps: int = 5
    max_feedback_rounds: int = 2
    analyst_max_tokens: int = 1200
    verifier_max_tokens: int = 500
    temperature: float = 0.1


class InputConfig(BaseModel):
    max_query_chars: int = 500
    scope_keywords: list[str] = Field(default_factory=lambda: ["btc", "bitcoin"])


class PolicyConfig(BaseModel):
    min_risk_reward: float = 2.0
    require_price_order: bool = True
    require_known_sources: bool = True
    forbid_prescriptive_language: bool = True
    require_grounded_prices: bool = True
    price_tolerance_pct: float = Field(0.05, ge=0, le=5)
    prescriptive_patterns: list[str] = Field(default_factory=list)
    disclaimer: str = "Aviso: no constituye asesoramiento financiero."


class LoggingConfig(BaseModel):
    app_log: str | None = None          # None: solo consola (sin archivos en disco)
    audit_prefix: str = "audit/requests"  # prefijo de la auditoría en el almacén de objetos


class AppConfig(BaseModel):
    market: MarketConfig = MarketConfig()
    news: NewsConfig = NewsConfig()
    sentiment: SentimentConfig = SentimentConfig()
    rag: RagConfig = RagConfig()
    tools: ToolsConfig = ToolsConfig()
    agents: AgentsConfig = AgentsConfig()
    input: InputConfig = InputConfig()
    policy: PolicyConfig = PolicyConfig()
    logging: LoggingConfig = LoggingConfig()

    def resolve(self, path: str) -> Path:
        """Devuelve una ruta absoluta relativa a la raíz del proyecto."""
        p = Path(path)
        return p if p.is_absolute() else ROOT_DIR / p


def load_config(path: Path | str = DEFAULT_CONFIG_PATH, settings: Settings | None = None) -> AppConfig:
    """Lee config.yaml. Las variables de entorno con el mismo significado tienen prioridad."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    config = AppConfig.model_validate(data or {})
    if settings is not None and settings.min_risk_reward is not None:
        config.policy.min_risk_reward = settings.min_risk_reward
    return config


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_config() -> AppConfig:
    return load_config(settings=get_settings())
