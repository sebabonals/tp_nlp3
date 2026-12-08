"""Gráficos de la pantalla (Altair).

Colores, validados con el validador de paletas (fondo claro y fondo oscuro de Streamlit):
- Velas: polaridad (cierre por encima o por debajo de la apertura) con el par azul/rojo, que se
  distingue con daltonismo. El par habitual verde/rojo es justo el que se confunde.
- Medias móviles: dos grises de distinta luminosidad, con leyenda. Con cuatro tonos (velas y dos
  medias) el conjunto no pasa la prueba de daltonismo, y las medias son contexto, no el dato principal.
- Zonas de la recomendación: colores de estado (verde objetivo, rojo riesgo), siempre con texto.
Los textos usan los colores de texto, nunca el de la serie.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from ui import fmt

# Separador de miles con punto en los ejes (Vega formatea en inglés).
THOUSANDS = "replace(format(datum.value, ',.0f'), regexp(',', 'g'), '.')"


@dataclass(frozen=True)
class Theme:
    up: str
    down: str
    ema20: str
    ema50: str
    series: str
    text: str
    text_soft: str
    rule: str
    good: str
    critical: str
    surface: str  # fondo de la página: borde de los textos que pasan por encima de una línea


LIGHT = Theme(up="#257de0", down="#ec4647", ema20="#3d3d3d", ema50="#8a8a8a", series="#257de0",
              text="#191919", text_soft="#666666", rule="#c2c2c2", good="#0aac23", critical="#dc3c3d",
              surface="#ffffff")
DARK = Theme(up="#338ced", down="#eb6263", ema20="#d9d9d9", ema50="#7a7a7a", series="#338ced",
             text="#efefef", text_soft="#9c9c9c", rule="#474747", good="#0aac23", critical="#dc3c3d",
             surface="#171614")


def theme_for(kind: str | None) -> Theme:
    return DARK if kind == "dark" else LIGHT


# ------------------------------------------------------------------ datos

def candle_step(df: pd.DataFrame) -> pd.Timedelta:
    """Duración de una vela (la diferencia más común entre aperturas); 4 h si hay una sola."""
    return pd.Timedelta(df["t"].diff().median()) if len(df) > 1 else pd.Timedelta(hours=4)


def candles_frame(candles: list[dict[str, Any]], tz: str | None) -> pd.DataFrame:
    """Velas de GET /market con las columnas que usan los gráficos y la tabla."""
    df = pd.DataFrame(candles)
    df["t"] = pd.to_datetime(df["time"], utc=True)
    step = candle_step(df)
    df["t_mid"] = df["t"] + step / 2
    df["t0"], df["t1"] = df["t"] + step * 0.15, df["t"] + step * 0.85  # cuerpo: 70 % del intervalo
    df["sentido"] = np.where(df["close"] >= df["open"], "Sube", "Baja")
    lo, hi = df[["open", "close"]].min(axis=1), df[["open", "close"]].max(axis=1)
    min_body = (df["high"].max() - df["low"].min()) * 0.002  # las velas sin cambio se ven como una raya
    df["body_lo"], df["body_hi"] = lo, np.maximum(hi, lo + min_body)
    df["hora"] = df["t"].dt.tz_convert(fmt.zone(tz)).dt.strftime("%d/%m %H:%M")
    for col in ("open", "high", "low", "close", "ema20", "ema50"):
        df[f"{col}_txt"] = df[col].map(lambda v: fmt.num(v, 2))
    df["rsi_txt"] = df["rsi14"].map(lambda v: fmt.num(v, 1))
    df["estado"] = np.where(df["closed"], "cerrada", "en curso")
    return df


def right_margin(n: int, with_levels: bool) -> int:
    """Velas vacías a la derecha: lugar para las etiquetas y la zona de la recomendación."""
    return max(round(n * (0.10 if with_levels else 0.05)), 8)


def x_extent(df: pd.DataFrame, extra: int) -> alt.Chart:
    """Capa invisible que fija el rango del eje x: de la primera vela a `extra` velas después de la última.

    Así el gráfico de precio y el del RSI quedan alineados. Un dominio explícito repetido en varias capas
    hace que Vega-Lite avise de un conflicto, y en una sola capa deja el eje mal armado.
    """
    step = candle_step(df)
    ends = pd.DataFrame({"t_mid": [df["t"].iloc[0], df["t"].iloc[-1] + step * (1 + extra)]})
    return alt.Chart(ends).mark_rule(opacity=0).encode(x=_x("t_mid"))


def _x(field: str) -> alt.X:
    return alt.X(f"{field}:T", title=None, scale=alt.Scale(nice=False),
                 axis=alt.Axis(format="%d/%m", labelAngle=0, grid=False, tickCount=8))


TOOLTIP = [alt.Tooltip("hora:N", title="Vela (hora local)"), alt.Tooltip("close_txt:N", title="Cierre"),
           alt.Tooltip("open_txt:N", title="Apertura"), alt.Tooltip("high_txt:N", title="Máximo"),
           alt.Tooltip("low_txt:N", title="Mínimo"), alt.Tooltip("ema20_txt:N", title="EMA 20"),
           alt.Tooltip("ema50_txt:N", title="EMA 50"), alt.Tooltip("rsi_txt:N", title="RSI 14"),
           alt.Tooltip("estado:N", title="Vela")]


def _text_layers(data: pd.DataFrame, encoding: dict[str, Any], th: Theme, color: str, **mark: Any) -> list[alt.Chart]:
    """Texto con un borde del color del fondo debajo, para que se lea aunque pase por encima de una línea."""
    base = alt.Chart(data)
    halo = base.mark_text(color=th.surface, stroke=th.surface, strokeWidth=4, strokeJoin="round", **mark)
    return [halo.encode(**encoding), base.mark_text(color=color, **mark).encode(**encoding)]


def _cursor_layers(df: pd.DataFrame, x: alt.X, y: alt.Y, th: Theme, tooltip: list[alt.Tooltip]) -> list[alt.Chart]:
    """Línea vertical que sigue al puntero y se engancha a la vela más cercana, con un solo tooltip."""
    cursor = alt.selection_point(nearest=True, on="pointerover", fields=["t_mid"], empty=False, clear="pointerout")
    base = alt.Chart(df)
    hit = base.mark_point(size=600, opacity=0).encode(x=x, y=y, tooltip=tooltip).add_params(cursor)
    line = base.mark_rule(color=th.text_soft, strokeWidth=1).encode(
        x=x, opacity=alt.when(cursor).then(alt.value(1.0)).otherwise(alt.value(0.0)))
    return [line, hit]


# ------------------------------------------------------------------ precio

LEVELS = [("entry", "Entrada"), ("stop_loss", "Stop"), ("take_profit", "Objetivo")]


def price_chart(df: pd.DataFrame, th: Theme, levels: dict[str, float] | None = None,
                height: int = 340) -> alt.LayerChart:
    """Velas con EMA20 y EMA50. Con `levels` (entrada, stop y objetivo), dibuja la recomendación a la derecha."""
    extra = right_margin(len(df), bool(levels))

    def y(field: str) -> alt.Y:
        return alt.Y(f"{field}:Q", title="Precio (USDT)", scale=alt.Scale(zero=False, nice=False, padding=10),
                     axis=alt.Axis(labelExpr=THOUSANDS, minExtent=64, tickCount=6))

    opacity = alt.when(alt.datum.closed).then(alt.value(1.0)).otherwise(alt.value(0.4))
    candle_scale = alt.Scale(domain=["Sube", "Baja"], range=[th.up, th.down])
    base = alt.Chart(df)
    wicks = base.mark_rule(strokeWidth=1).encode(
        x=_x("t_mid"), y=y("low"), y2="high:Q", opacity=opacity,
        color=alt.Color("sentido:N", scale=candle_scale, legend=None))
    bodies = base.mark_bar(cornerRadius=1).encode(
        x=_x("t0"), x2="t1:T", y=y("body_lo"), y2="body_hi:Q", opacity=opacity,
        color=alt.Color("sentido:N", scale=candle_scale, title=None,
                        legend=alt.Legend(orient="top", direction="horizontal", symbolType="square")))

    ema = (df.melt(id_vars=["t_mid"], value_vars=["ema20", "ema50"], var_name="serie", value_name="valor")
           .dropna(subset=["valor"]))
    ema["serie"] = ema["serie"].map({"ema20": "EMA 20", "ema50": "EMA 50"})
    lines = alt.Chart(ema).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        x=_x("t_mid"), y=y("valor"),
        color=alt.Color("serie:N", title=None,
                        scale=alt.Scale(domain=["EMA 20", "EMA 50"], range=[th.ema20, th.ema50]),
                        legend=alt.Legend(orient="top", direction="horizontal", symbolType="stroke")))
    layers: list[Any] = [x_extent(df, extra), wicks, bodies, lines]

    last = df.iloc[-1]
    span = float(df["high"].max() - df["low"].min()) or 1.0
    if not levels and fmt.is_number(last["ema20"]) and abs(last["ema20"] - last["ema50"]) > 0.06 * span:
        ends = pd.DataFrame({"t_mid": [last["t_mid"]] * 2, "valor": [last["ema20"], last["ema50"]],
                             "label": ["EMA 20", "EMA 50"]})
        layers.append(alt.Chart(ends).mark_text(align="left", dx=8, fontSize=11, color=th.text_soft).encode(
            x=_x("t_mid"), y=y("valor"), text="label:N"))

    if levels:
        layers += _level_layers(df, th, levels, extra, y)
    layers += _cursor_layers(df, _x("t_mid"), y("close"), th, TOOLTIP)
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=height)


def _level_layers(df: pd.DataFrame, th: Theme, levels: dict[str, float], extra: int, y: Any) -> list[alt.Chart]:
    step = candle_step(df)
    start = df["t_mid"].iloc[-1]
    end = start + step * extra
    entry, stop, target = levels["entry"], levels["stop_loss"], levels["take_profit"]
    zones = pd.DataFrame([
        {"x0": start, "x1": end, "y0": entry, "y1": target, "zona": "Objetivo"},
        {"x0": start, "x1": end, "y0": stop, "y1": entry, "zona": "Riesgo"},
    ])
    zone_layer = alt.Chart(zones).mark_rect(opacity=0.14).encode(
        x=_x("x0"), x2="x1:T", y=y("y0"), y2="y1:Q",
        color=alt.Color("zona:N", scale=alt.Scale(domain=["Objetivo", "Riesgo"], range=[th.good, th.critical]),
                        legend=None))
    rows = pd.DataFrame([{"x0": start, "x1": end, "y": levels[key], "nivel": label,
                          "valor": fmt.num(levels[key], 2), "dy": 8 if key == "stop_loss" else -8}
                         for key, label in LEVELS])
    rules = alt.Chart(rows).mark_rule(strokeWidth=2, strokeCap="round").encode(
        x=_x("x0"), x2="x1:T", y=y("y"),
        color=alt.Color("nivel:N", legend=None,
                        scale=alt.Scale(domain=["Entrada", "Stop", "Objetivo"], range=[th.text, th.critical, th.good])),
        tooltip=[alt.Tooltip("nivel:N", title="Nivel"), alt.Tooltip("valor:N", title="Precio")])
    above = alt.Chart(rows[rows["dy"] < 0]).mark_text(align="right", baseline="bottom", dy=-4, fontSize=11,
                                                     color=th.text).encode(x=_x("x1"), y=y("y"), text="nivel:N")
    below = alt.Chart(rows[rows["dy"] > 0]).mark_text(align="right", baseline="top", dy=4, fontSize=11,
                                                     color=th.text).encode(x=_x("x1"), y=y("y"), text="nivel:N")
    return [zone_layer, rules, above, below]


# ------------------------------------------------------------------ RSI

def rsi_chart(df: pd.DataFrame, th: Theme, with_levels: bool = False, height: int = 150) -> alt.LayerChart:
    """RSI 14 con las referencias 30 y 70, alineado con el gráfico de precio."""

    def y(field: str) -> alt.Y:
        return alt.Y(f"{field}:Q", title="RSI 14", scale=alt.Scale(domain=[0, 100]),
                     axis=alt.Axis(values=[0, 30, 50, 70, 100], minExtent=64))

    ref_rules = alt.Chart(pd.DataFrame({"y": [30, 70]})).mark_rule(color=th.rule, strokeWidth=1).encode(y=y("y"))
    # Cada etiqueta del lado de su zona: "sobrecompra" arriba de 70 y "sobreventa" debajo de 30.
    enc = {"x": alt.value(0), "y": y("y"), "text": "label:N"}
    labels = (_text_layers(pd.DataFrame({"y": [70], "label": ["70: sobrecompra"]}), enc, th, th.text_soft,
                           align="left", baseline="bottom", dx=4, dy=-3, fontSize=11)
              + _text_layers(pd.DataFrame({"y": [30], "label": ["30: sobreventa"]}), enc, th, th.text_soft,
                             align="left", baseline="top", dx=4, dy=3, fontSize=11))
    line = alt.Chart(df).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round", color=th.series).encode(
        x=_x("t_mid"), y=y("rsi14"))
    tooltip = [alt.Tooltip("hora:N", title="Vela (hora local)"), alt.Tooltip("rsi_txt:N", title="RSI 14")]
    cursor = _cursor_layers(df.dropna(subset=["rsi14"]), _x("t_mid"), y("rsi14"), th, tooltip)
    extent = x_extent(df, right_margin(len(df), with_levels))
    return alt.layer(extent, ref_rules, line, *labels, *cursor).properties(height=height)


# ------------------------------------------------------------------ desempeño

STAGES = [("input", "Guardrail de entrada"), ("analyst", "Analista (LLM y herramientas)"),
          ("heuristic", "Chequeo automático"), ("verifier", "Verificador (LLM)"),
          ("output", "Reglas de salida"), ("action", "Notificación")]


def stage_chart(stage_ms: dict[str, float], th: Theme) -> alt.LayerChart | None:
    """Tiempo medio por etapa del flujo, en el orden en que se ejecutan."""
    rows = [{"etapa": label, "ms": stage_ms[key], "txt": fmt.dur(stage_ms[key])}
            for key, label in STAGES if fmt.is_number(stage_ms.get(key))]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    top = float(df["ms"].max()) * 1.3 or 1.0
    y = alt.Y("etapa:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, ticks=False, domain=False))
    x = alt.X("ms:Q", title="Tiempo medio por consulta (ms)", scale=alt.Scale(domain=[0, top]),
              axis=alt.Axis(labelExpr=THOUSANDS, tickCount=5))
    bars = alt.Chart(df).mark_bar(size=18, cornerRadiusEnd=4, color=th.series).encode(
        y=y, x=x, tooltip=[alt.Tooltip("etapa:N", title="Etapa"), alt.Tooltip("txt:N", title="Tiempo medio")])
    labels = alt.Chart(df).mark_text(align="left", baseline="middle", dx=6, fontSize=12, color=th.text).encode(
        y=y, x=x, text="txt:N")
    return alt.layer(bars, labels).properties(height=34 * len(df) + 40)
