"""Guardrail de entrada: longitud, alcance temático (solo BTC) e injection por patrones.

La autenticación y el rate limiting se aplican antes, en main.py.
El esquema lo valida Pydantic (AnalyzeRequest, extra='forbid').
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import InputConfig
from app.guardrails.patterns import find_injection
from app.schemas import AnalyzeRequest

# Otros activos: si la consulta los menciona y no menciona BTC, queda fuera de alcance.
# Se evitan palabras ambiguas en español ("sol", "oro", "acciones").
_OTHER_ASSETS = re.compile(
    r"\b(eth|ether|ethereum|solana|doge|dogecoin|xrp|ripple|cardano|litecoin|ltc|nasdaq|s&p|forex|dow\s+jones)\b",
    re.I)


@dataclass
class InputCheck:
    ok: bool
    rule: str = ""
    reason: str = ""
    status_code: int = 200


def check_input(req: AnalyzeRequest, cfg: InputConfig) -> InputCheck:
    q = req.query.strip()
    if len(q) > cfg.max_query_chars:
        return InputCheck(False, "longitud", f"la consulta supera {cfg.max_query_chars} caracteres", 413)
    if find_injection(q):
        return InputCheck(False, "injection", "la consulta contiene un patrón de prompt injection", 400)
    lowered = q.lower()
    mentions_btc = any(re.search(rf"\b{re.escape(k)}\b", lowered) for k in cfg.scope_keywords)
    if not mentions_btc and _OTHER_ASSETS.search(lowered):
        return InputCheck(False, "alcance", "el sistema solo analiza Bitcoin (BTC)", 422)
    if not mentions_btc and not _generic_trading_question(lowered):
        return InputCheck(False, "alcance", "la consulta no trata sobre Bitcoin ni sobre una operación long", 422)
    return InputCheck(True)


def _generic_trading_question(q: str) -> bool:
    """Acepta consultas sin la palabra BTC pero claramente sobre la operación (p. ej. '¿entro long ahora?')."""
    return bool(re.search(r"\b(long|entrada|stop|take profit|mercado|operar|operaci[oó]n)\b", q))
