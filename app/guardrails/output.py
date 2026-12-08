"""Guardrail de salida y chequeo heurístico (policy-as-code).

Las reglas se declaran en config.yaml (sección `policy`) y se evalúan en código.
`heuristic_check` corre antes del verificador LLM: si falla, el feedback vuelve al
analista sin gastar una llamada al modelo.

`require_grounded_prices` hace cumplir en código que "el LLM nunca calcula números": entrada,
stop y objetivo tienen que coincidir con valores que devolvió get_market_data en la solicitud.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.config import PolicyConfig
from app.schemas import Proposal


def price_references(snapshot: dict[str, Any] | None) -> list[float]:
    """Precios calculados en código que el analista puede usar: cierre, precio actual, EMAs y niveles."""
    if not snapshot:
        return []
    ind = snapshot.get("indicators") or {}
    values = [snapshot.get("close"), snapshot.get("last_price"), ind.get("ema20"), ind.get("ema50")]
    values += list((snapshot.get("levels") or {}).values())
    return [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]


def _is_grounded(value: float, refs: list[float], tolerance_pct: float) -> bool:
    return any(abs(value - r) <= r * tolerance_pct / 100 for r in refs)


@dataclass
class OutputCheck:
    ok: bool
    issues: list[str] = field(default_factory=list)

    @property
    def feedback(self) -> str:
        return "Corregí lo siguiente: " + "; ".join(self.issues) if self.issues else ""


def check_rules(p: Proposal, policy: PolicyConfig, known_sources: set[str],
                price_refs: list[float] | None = None) -> OutputCheck:
    """Evalúa las reglas de salida. `price_refs=None` omite la regla de precios verificados."""
    issues: list[str] = []
    if p.decision == "long":
        e, sl, tp = p.entry, p.stop_loss, p.take_profit
        if policy.require_price_order and not (sl < e < tp):  # type: ignore[operator]
            issues.append(f"orden de precios inválido: se requiere SL < entrada < TP (SL={sl}, E={e}, TP={tp})")
        if p.risk_reward is None or p.risk_reward < policy.min_risk_reward:
            issues.append(f"R/R {p.risk_reward} por debajo del mínimo {policy.min_risk_reward}")
        if policy.require_grounded_prices and price_refs is not None:
            if not price_refs:
                issues.append("un long requiere haber consultado get_market_data en esta solicitud")
            else:
                for label, value in (("entrada", e), ("stop loss", sl), ("take profit", tp)):
                    if not _is_grounded(value, price_refs, policy.price_tolerance_pct):  # type: ignore[arg-type]
                        issues.append(f"{label} {value} no coincide con ningún valor de get_market_data: "
                                      "usar 'close' o un nivel de 'levels' tal cual, sin recalcular")
    if policy.require_known_sources:
        if not p.sources:
            issues.append("no cita fuentes")
        unknown = [s for s in p.sources if s not in known_sources]
        if unknown:
            issues.append(f"fuentes no recuperadas ni invocadas en esta solicitud: {unknown}")
    if policy.forbid_prescriptive_language:
        for pat in policy.prescriptive_patterns:
            if re.search(pat, p.rationale, re.IGNORECASE):
                issues.append("lenguaje prescriptivo en el rationale; usar un tono descriptivo")
                break
    return OutputCheck(not issues, issues)


def heuristic_check(p: Proposal, policy: PolicyConfig, known_sources: set[str],
                    price_refs: list[float] | None = None) -> OutputCheck:
    """Chequeo barato previo al verificador (mismas reglas que el guardrail de salida)."""
    return check_rules(p, policy, known_sources, price_refs)


def finalize_output(p: Proposal, policy: PolicyConfig, known_sources: set[str],
                    price_refs: list[float] | None = None) -> tuple[OutputCheck, str]:
    """Validación final y disclaimer. Devuelve (resultado, disclaimer)."""
    result = check_rules(p, policy, known_sources, price_refs)
    disclaimer = policy.disclaimer.strip()
    if not disclaimer:
        result.ok = False
        result.issues.append("disclaimer ausente")
    return result, disclaimer
