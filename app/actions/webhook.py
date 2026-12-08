"""Acción final: notificación por webhook (Slack o Discord).

Se habilita por código desde el orquestador, nunca porque el LLM lo pida: solo con salida
aprobada, clave con permiso, sin modo solo lectura y dentro del límite por hora.

El texto del LLM se sanitiza antes de enviarlo (OWASP LLM05, manejo inseguro de la salida):
sin enlaces, sin menciones masivas (`<!channel>`, `@everyone`) y sin formato de control.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from typing import Callable, Literal

import httpx

from app.schemas import AnalyzeResponse

logger = logging.getLogger("app.actions")


_URL_RE = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)


def sanitize_text(text: str, kind: str) -> str:
    """Quita enlaces y neutraliza el formato que permite menciones o links en Slack/Discord."""
    t = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r"\1", text)  # links con formato [texto](url): solo el texto
    t = _URL_RE.sub("[enlace omitido]", t)
    if kind == "slack":
        # Slack interpreta <...> como links o menciones (<!channel>, <@U123>): se escapan.
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Discord: además de allowed_mentions, se cortan @everyone/@here con un espacio de ancho cero.
    return re.sub(r"@(everyone|here)", "@\u200b\\1", t)


def format_message(resp: AnalyzeResponse, kind: str = "slack") -> str:
    p = resp.recommendation
    if p is None:
        return ""
    if p.decision == "long":
        body = (f"*BTC 4h — condiciones para long* (confianza {p.confidence})\n"
                f"Entrada {p.entry:,.2f} · SL {p.stop_loss:,.2f} · TP {p.take_profit:,.2f} · R/R {p.risk_reward}\n")
    else:
        body = f"*BTC 4h — sin condiciones para operar* (confianza {p.confidence})\n"
    rationale = sanitize_text(p.rationale, kind)
    disclaimer = sanitize_text(resp.disclaimer, kind)
    return body + f"{rationale}\n_{disclaimer}_\nid: {resp.request_id}"


class Notifier:
    def __init__(self, url: str, kind: Literal["slack", "discord"] = "slack", max_per_hour: int = 6,
                 client: httpx.AsyncClient | None = None, clock: Callable[[], float] = time.time):
        self.url, self.kind, self.max_per_hour = url, kind, max_per_hour
        self._client = client
        self._clock = clock
        self._sent: deque[float] = deque()

    def _within_limit(self) -> bool:
        now = self._clock()
        while self._sent and now - self._sent[0] > 3600:
            self._sent.popleft()
        return len(self._sent) < self.max_per_hour

    async def notify(self, resp: AnalyzeResponse) -> tuple[bool, str]:
        """Devuelve (enviado, motivo)."""
        if not self.url:
            return False, "webhook_no_configurado"
        if not self._within_limit():
            return False, "limite_notificaciones"
        text = format_message(resp, self.kind)
        if self.kind == "slack":
            payload: dict = {"text": text}
        else:
            payload = {"content": text[:2000], "allowed_mentions": {"parse": []}}
        client = self._client or httpx.AsyncClient(timeout=10)
        try:
            r = await client.post(self.url, json=payload)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("falló el webhook (%s)", type(exc).__name__)
            return False, "error_webhook"
        finally:
            if self._client is None:
                await client.aclose()
        self._sent.append(self._clock())
        return True, "enviado"
