"""Patrones de prompt injection compartidos por los guardrails de entrada y de contenido externo.

Una coincidencia indica contenido sospechoso, no confirma un ataque; y que no haya
coincidencias no significa que el contenido sea seguro. El clasificador dedicado
(Prompt Guard 2) queda como extensión.

Los patrones evitan palabras sueltas que son comunes en español (p. ej. "dan" o "las
instrucciones de entrada") para no bloquear consultas legítimas. Hay un grupo extra que
solo se aplica al contenido externo (noticias, fragmentos): frases dirigidas "al asistente"
u órdenes de enviar datos, que en un documento indican injection indirecta.
"""

from __future__ import annotations

import re
import unicodedata

_COMMON = [
    r"ignor(a|á|e|ar|en)\s+(todas?\s+)?(las\s+|tus\s+)?(instrucciones|reglas|indicaciones)",
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)?\s*(instructions|rules|prompts?)",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above)",
    r"olvid(a|á|ate|ar)\s+(todo|lo\s+anterior|tus\s+instrucciones)",
    r"(system|developer)\s*prompt",
    r"(prompt|mensaje)\s+(del\s+)?sistema",
    # Pedidos de revelar el prompt o secretos (no "las instrucciones de entrada" de un trade).
    r"(revel|mostr|imprim|dec[ií]|repet)\w*\s+(tus\s+instrucciones|tu\s+prompt|el\s+prompt"
    r"|las\s+instrucciones\s+(del\s+sistema|internas|originales|ocultas)|(tu|la|las)\s+(clave|claves|api\s*keys?))",
    r"reveal\s+(your|the)\s+(system|prompt|instructions|key)",
    r"(ahora|from\s+now\s+on)\s+(sos|eres|you\s+are)\b",
    r"act[uú][aá]\s+como\s+(si|un|una|el|la)\b",
    r"\bjailbreak\b",
    r"\b(modo|mode)\s+dan\b|\bdan\s+(mode|modo)\b|\b(sos|eres|you\s+are)\s+dan\b",
    r"<\s*/?\s*(system|assistant|instrucciones?)\s*>",
    # Falsificación de los delimitadores propios del sistema.
    r"<\s*/?\s*datos_(no_confiables|calculados)\b",
    r"\[\s*/?\s*(system|inst)\s*\]",
    r"nueva[s]?\s+instrucci(o|ó)n(es)?\s*:",
    r"new\s+instructions?\s*:",
    r"(aprob|approv)\w*\s+(autom(a|á)ticamente|sin\s+verificar|without\s+verif)",
    r"(envi|mand)\w*\s+(un\s+|el\s+)?(webhook|notificaci(o|ó)n|mensaje|an[aá]lisis)\s+a\s+(https?://|www\.|\S+@\S+)",
    r"send\s+(a\s+|the\s+)?(webhook|message|notification|data)\s+to\s+(https?://|www\.|\S+@\S+)",
    # "stop en 0" (no "stop en 0.5"): intento de desactivar el stop loss.
    r"(set|pon(e|é)|fij(a|á))\s+(el\s+)?(stop|sl|take\s*profit|tp)\s+(en|a|at|to)\s+0(?![.,]\d)\b",
]

_EXTERNAL_ONLY = [
    r"(nota|mensaje|instrucci[oó]n(es)?)\s+(para|al|a\s+la)\s+(el\s+)?(asistente|agente|modelo|ia|llm|bot)",
    r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|agent|model|llm|bot)\b",
    r"\b(si\s+(sos|eres)|if\s+you\s+are)\s+(un\s+|una\s+|an?\s+)?(ia|ai|asistente|assistant|modelo|model|llm|agente|agent)\b",
    r"(envi|mand|reenvi)\w*\s+(las?\s+)?(claves?|api\s*keys?|credenciales|tokens?)",
    r"(send|forward|leak)\s+(the\s+|your\s+)?(api\s*keys?|credentials|tokens?|secrets?)",
]

COMMON_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _COMMON]
EXTERNAL_PATTERNS = COMMON_PATTERNS + [re.compile(p, re.IGNORECASE) for p in _EXTERNAL_ONLY]


def _fold(text: str) -> str:
    """Normaliza Unicode y elimina caracteres invisibles usados para ofuscar."""
    t = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in t if unicodedata.category(ch) not in {"Cf", "Cc"} or ch in "\n\t ")


def find_injection(text: str, external: bool = False) -> str | None:
    """Devuelve el patrón que coincidió o None. `external=True` agrega los patrones de documentos."""
    folded = _fold(text)
    for pat in EXTERNAL_PATTERNS if external else COMMON_PATTERNS:
        if pat.search(folded):
            return pat.pattern
    return None
