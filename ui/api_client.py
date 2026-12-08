"""Cliente HTTP de la API para la pantalla.

La pantalla no llama a los agentes ni a las fuentes de datos por su cuenta: todo pasa por la API,
con su API key, sus límites por minuto y sus guardrails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

# Un análisis con un modelo local puede tardar minutos: varias llamadas al LLM, cada una con LLM_TIMEOUT_S.
ANALYZE_TIMEOUT_S = 600.0
READ_TIMEOUT_S = 30.0

_RULE_MESSAGES = {
    "injection": "La consulta se bloqueó porque parece un intento de cambiar las instrucciones de los agentes "
                 "(guardrail de entrada).",
    "alcance": "Los agentes solo analizan Bitcoin (BTC). Reformulá la consulta sobre BTC.",
    "longitud": "La consulta es demasiado larga.",
}
_STATUS_MESSAGES = {
    401: "La API rechazó la API key. Revisala en la barra lateral.",
    413: "La consulta es demasiado larga.",
    429: "Se alcanzó el límite de solicitudes por minuto. Esperá un momento y volvé a intentar.",
    500: "La API tuvo un error interno. Revisá la consola donde corre uvicorn.",
}


class ApiError(Exception):
    """Error de la API con un mensaje listo para mostrar."""

    def __init__(self, status: int | None, message: str, rule: str | None = None, detail: str = ""):
        super().__init__(message)
        self.status, self.message, self.rule, self.detail = status, message, rule, detail


def _error_from_response(resp: httpx.Response) -> ApiError:
    try:
        body = resp.json()
    except ValueError:
        body = {}
    detail = body.get("detail") if isinstance(body, dict) else None
    rule = body.get("rule") if isinstance(body, dict) else None
    detail_text = detail if isinstance(detail, str) else ""
    if rule in _RULE_MESSAGES:
        message = _RULE_MESSAGES[rule]
    elif resp.status_code == 422 and not rule:
        message = "La solicitud no tiene el formato que espera la API."
    else:
        message = _STATUS_MESSAGES.get(resp.status_code) or detail_text or f"La API respondió {resp.status_code}."
    return ApiError(resp.status_code, message, rule, detail_text)


@dataclass(frozen=True)
class ApiClient:
    base_url: str
    api_key: str
    analyze_timeout_s: float = ANALYZE_TIMEOUT_S

    def _request(self, method: str, path: str, timeout: float = READ_TIMEOUT_S, auth: bool = True,
                 **kwargs: Any) -> Any:
        headers = {"X-API-Key": self.api_key} if auth and self.api_key else {}
        try:
            with httpx.Client(base_url=self.base_url.rstrip("/"), timeout=timeout, headers=headers) as client:
                resp = client.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise ApiError(None, f"La API no respondió en {timeout:.0f} s.") from None
        except (httpx.UnsupportedProtocol, httpx.InvalidURL):
            raise ApiError(None, "La URL de la API tiene que empezar con http:// o https://.") from None
        except (httpx.HTTPError, ValueError):
            raise ApiError(None, f"No se pudo conectar con la API en {self.base_url}. ¿Está corriendo uvicorn?") from None
        if resp.status_code >= 400:
            raise _error_from_response(resp)
        try:
            return resp.json()
        except ValueError:
            raise ApiError(resp.status_code, "La API devolvió una respuesta que no es JSON.") from None

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=5, auth=False)

    def market(self, limit: int = 200) -> dict[str, Any]:
        return self._request("GET", "/market", params={"limit": limit})

    def metrics(self) -> dict[str, Any]:
        return self._request("GET", "/metrics")

    def evaluation(self, key: str | None = None) -> dict[str, Any]:
        return self._request("GET", "/evaluation", params={"key": key} if key else None)

    def analyze(self, query: str, risk_profile: str = "moderado", notify: bool = False) -> dict[str, Any]:
        body = {"query": query, "risk_profile": risk_profile, "notify": notify}
        return self._request("POST", "/analyze", json=body, timeout=self.analyze_timeout_s)
