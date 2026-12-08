"""Formato para la pantalla: números con la convención es-AR (62.345,6), fechas locales y texto seguro."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

DASH = "—"

# Todo lo que st.markdown podría interpretar: énfasis, enlaces, imágenes, HTML, tablas, colores
# (:red[...]), íconos (:material/...:), LaTeX ($...$) y entidades (&...;).
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:=&^])")
_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})([+-]\d{2})-(\d{2})$")


def md(text: Any) -> str:
    """Texto externo (LLM, noticias, fuentes) listo para st.markdown: se muestra literal.

    Sin esto, una respuesta del modelo podría convertirse en un enlace, una imagen remota o un
    texto con formato engañoso dentro de la pantalla.
    """
    lines = [_MD_SPECIAL.sub(r"\\\1", line.strip()) for line in str(text).splitlines()]
    return "  \n".join(line for line in lines if line)


def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x  # descarta NaN


def num(x: Any, dec: int = 0) -> str:
    """62345.678 -> '62.345,68' con dec=2. Lo que no es número se muestra tal cual (o un guion)."""
    if not is_number(x):
        return DASH if x is None or isinstance(x, float) else str(x)  # None y NaN: sin dato
    s = f"{float(x):,.{dec}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def pct(x: Any, dec: int = 1) -> str:
    """Valor ya expresado en porcentaje: 66.7 -> '66,7 %'."""
    return f"{num(x, dec)} %" if is_number(x) else num(x)


def ratio(x: Any, dec: int = 1) -> str:
    """Fracción 0-1 como porcentaje: 0.917 -> '91,7 %'."""
    return pct(100 * x, dec) if is_number(x) else num(x)


def score(x: Any, dec: int = 3) -> str:
    return num(x, dec)


def money(x: Any) -> str:
    """Montos chicos con dos cifras significativas: 0.000123 -> '0,00012', 0.0123 -> '0,012', 0 -> '0'."""
    if not is_number(x):
        return num(x)
    v = float(x)
    if v == 0:
        return "0"
    dec = 2 if abs(v) >= 1 else min(1 - math.floor(math.log10(abs(v))), 8)
    return num(v, dec)


def dur(ms: Any) -> str:
    """Milisegundos legibles: 850 -> '850 ms', 26300 -> '26,3 s'."""
    if not is_number(ms):
        return num(ms)
    if ms >= 1000:
        return f"{num(ms / 1000, 1)} s"
    return f"{num(ms, 0 if ms >= 10 else 1)} ms"


def zone(tz: str | None) -> Any:
    try:
        return ZoneInfo(tz) if tz else timezone.utc
    except Exception:  # noqa: BLE001 - zona desconocida: UTC
        return timezone.utc


def local_time(iso: str, tz: str | None, pattern: str = "%d/%m %H:%M") -> str:
    try:
        return datetime.fromisoformat(iso).astimezone(zone(tz)).strftime(pattern)
    except (TypeError, ValueError):
        return str(iso)


def stamp_to_iso(stamp: str) -> str:
    """Clave de la evaluación ('2026-12-05T16-30-35+00-00') a ISO 8601."""
    m = _STAMP.match(stamp)
    return f"{m[1]}T{m[2]}:{m[3]}:{m[4]}{m[5]}:{m[6]}" if m else stamp


def rsi_zone(value: Any) -> str:
    if not is_number(value):
        return DASH
    return "sobreventa" if value < 30 else "sobrecompra" if value > 70 else "zona neutral"


TOOLS = {"get_market_data": "Datos de mercado", "search_news": "Noticias", "get_sentiment": "Fear & Greed",
         "search_knowledge_base": "Base de conocimiento"}

PROVIDERS = {"anthropic": "Anthropic", "gemini": "Google Gemini",
             "openai_compatible": "API compatible con OpenAI (Ollama u otra)", "fake": "simulado (sin LLM real)"}

DECISIONS = {"long": "Long", "no_operar": "No operar", "sin_recomendacion": "Sin recomendación"}
CONFIDENCE = {"baja": "baja", "media": "media", "alta": "alta"}

AGENTS = {"analista": "Analista", "chequeo": "Chequeo automático", "verificador": "Verificador",
          "salida": "Reglas de salida", "orquestador": "Orquestador", "cache": "Caché"}

# (agente, evento) -> (ícono, descripción). Las descripciones son fijas; el detalle del LLM se escapa aparte.
EVENTS: dict[tuple[str, str], tuple[str, str]] = {
    ("analista", "propuesta"): (":material/lightbulb:", "propuso"),
    ("analista", "sin_propuesta"): (":material/error:", "no devolvió una propuesta válida"),
    ("analista", "error_proveedor"): (":material/error:", "error del proveedor del LLM"),
    ("chequeo", "sin_problemas"): (":material/check_circle:",
                                   "sin problemas: precios en orden, R/R mínimo, precios verificados y fuentes conocidas"),
    ("chequeo", "rechazo"): (":material/cancel:", "pidió una corrección (no hizo falta llamar al verificador)"),
    ("verificador", "aprobado"): (":material/check_circle:", "aprobó la propuesta"),
    ("verificador", "rechazo"): (":material/cancel:", "rechazó la propuesta y pidió una corrección"),
    ("verificador", "error_proveedor"): (":material/error:", "error del proveedor del LLM"),
    ("salida", "reglas_ok"): (":material/check_circle:", "la respuesta cumple las reglas de salida"),
    ("salida", "rechazo"): (":material/cancel:", "la respuesta no cumplió las reglas de salida: se pidió una corrección"),
    ("salida", "rechazo_final"): (":material/block:", "la respuesta no cumplió las reglas de salida"),
    ("orquestador", "parada_temprana"): (":material/block:",
                                         "parada temprana: el mismo pedido de corrección se repitió"),
    ("orquestador", "sin_aprobacion"): (":material/block:", "sin aprobación tras el máximo de rondas"),
    ("cache", "respuesta_en_cache"): (":material/bolt:",
                                      "misma consulta con la misma vela cerrada: respuesta guardada, sin llamar a los agentes"),
}


def turn_line(turn: dict[str, Any]) -> str:
    """Una línea del diálogo entre agentes, en markdown seguro."""
    agent, event = turn.get("agent", ""), turn.get("event", "")
    icon, text = EVENTS.get((agent, event), (":material/info:", md(event)))
    line = f"{icon} **{AGENTS.get(agent, md(agent))}**: {text}"
    if event == "propuesta":
        decision = DECISIONS.get(turn.get("decision") or "", md(turn.get("decision") or ""))
        parts = [f"**{decision}**"]
        if is_number(turn.get("entry")):
            parts += [f"entrada {num(turn['entry'], 2)}", f"stop {num(turn.get('stop_loss'), 2)}",
                      f"objetivo {num(turn.get('take_profit'), 2)}", f"R/R {num(turn.get('risk_reward'), 2)}"]
        if turn.get("confidence"):
            parts.append(f"confianza {md(turn['confidence'])}")
        line += " " + ", ".join(parts)
    return line


def turn_details(turn: dict[str, Any]) -> list[str]:
    """Observaciones y pedido de corrección del turno (texto del LLM o de las reglas, escapado)."""
    out = [f"Observación: {md(issue)}" for issue in turn.get("issues") or []]
    if turn.get("feedback"):
        out.append(f"Pedido: {md(turn['feedback'])}")
    if turn.get("detail") and turn.get("event") in ("sin_propuesta", "sin_aprobacion"):  # en el resto repite la línea
        out.append(md(turn["detail"]))
    return out
