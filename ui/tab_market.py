"""Solapa "Mercado y consulta": gráfico de BTC, consulta a los agentes y su respuesta."""

from __future__ import annotations

import itertools
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from ui import charts, fmt, tab_performance
from ui.api_client import ApiClient, ApiError

PROFILES = {"conservador": "Conservador", "moderado": "Moderado", "agresivo": "Agresivo"}
DEFAULT_QUERY = "¿Conviene abrir un long en BTC ahora?"
MAX_QUERY_CHARS = 500  # el límite fino lo aplica el guardrail de entrada de la API (config.yaml)
HISTORY_SIZE = 20
SOURCE_KINDS = {"tool": "Herramienta", "kb": "Base de conocimiento", "news": "Noticia"}


@st.cache_data(ttl=60, show_spinner=False, max_entries=20)
def load_market(base_url: str, api_key: str, limit: int) -> dict[str, Any]:
    """La clave es parte de la llave de la caché: cada clave ve solo lo que pidió con ella. Solo memoria."""
    return ApiClient(base_url, api_key).market(limit)


def render(client: ApiClient, th: charts.Theme, tz: str | None) -> None:
    market_section(client, th, tz)
    st.divider()
    query_section(client)
    last = st.session_state.get("last")
    if last:
        response_section(last, tz)
    history_section(tz)


# ------------------------------------------------------------------ mercado

def _levels_from_last() -> dict[str, float] | None:
    last = st.session_state.get("last") or {}
    rec = (last.get("response") or {}).get("recommendation") or {}
    if rec.get("decision") == "long" and all(fmt.is_number(rec.get(k)) for k in ("entry", "stop_loss", "take_profit")):
        return {k: float(rec[k]) for k in ("entry", "stop_loss", "take_profit")}
    return None


def market_section(client: ApiClient, th: charts.Theme, tz: str | None) -> None:
    head, control = st.columns([3, 2], vertical_alignment="bottom")
    limit = control.segmented_control("Velas", options=[100, 200, 500], default=200, key="candles",
                                      format_func=lambda n: f"{n} velas", label_visibility="collapsed")
    try:
        market = load_market(client.base_url, client.api_key, limit or 200)
    except ApiError as exc:
        head.subheader("Bitcoin")
        st.error(fmt.md(exc.message), icon=":material/error:")
        return

    s, ind, lv = market["summary"], market["summary"]["indicators"], market["summary"]["levels"]
    head.subheader(f"Bitcoin ({fmt.md(market['symbol'])}), velas de {fmt.md(market['interval'])}")
    df = charts.candles_frame(market["candles"], tz)
    closed = df[df["closed"]]
    per_day = max(round(pd.Timedelta(hours=24) / charts.candle_step(df)), 1)
    prev = closed["close"].iloc[-1 - per_day] if len(closed) > per_day else None
    change = (s["last_price"] / prev - 1) * 100 if prev else None

    cols = st.columns(5)
    cols[0].metric("Precio (USDT)", fmt.num(s["last_price"]),
                   delta=f"{'+' if (change or 0) >= 0 else ''}{fmt.num(change, 2)} % en 24 h" if change is not None else None,
                   delta_color="off", border=True,
                   help=f"Último precio, incluida la vela en curso: {fmt.num(s['last_price'], 2)}. "
                        "La variación compara con el cierre de hace 24 horas.")
    cols[1].metric("RSI 14", fmt.num(ind["rsi14"], 1), delta=fmt.rsi_zone(ind["rsi14"]), delta_color="off",
                   delta_arrow="off", border=True,
                   help="Sobre la última vela cerrada. Menos de 30: sobreventa. Más de 70: sobrecompra.")
    bullish = ind["ema_trend"] == "alcista"
    cols[2].metric("Tendencia", "Alcista" if bullish else "Bajista",
                   delta="EMA 20 > EMA 50" if bullish else "EMA 20 < EMA 50",
                   delta_color="off", delta_arrow="off", border=True,
                   help="Comparación de las medias móviles exponenciales de 20 y 50 velas.")
    atr_pct = 100 * ind["atr14"] / s["close"] if s.get("close") else None
    cols[3].metric("ATR 14", fmt.num(ind["atr14"]), delta=f"{fmt.num(atr_pct, 2)} % del precio",
                   delta_color="off", delta_arrow="off", border=True,
                   help="Rango verdadero promedio: cuánto se mueve el precio en una vela típica. "
                        "Los stops candidatos se ubican a 1,5 y 2 ATR.")
    vol = ind["vol_ratio_20"]
    cols[4].metric("Volumen relativo", f"{fmt.num(vol, 2)} ×",
                   delta=("sobre la media" if vol >= 1 else "bajo la media") if fmt.is_number(vol) else None,
                   delta_color="off", delta_arrow="off", border=True,
                   help="Volumen de la última vela cerrada dividido por el promedio de las 20 anteriores.")

    levels = _levels_from_last()
    show_levels = False
    if levels:
        show_levels = st.toggle("Mostrar entrada, stop y objetivo de la última recomendación", value=True,
                                key="show_levels")
    st.altair_chart(charts.price_chart(df, th, levels if show_levels else None), width="stretch")
    st.altair_chart(charts.rsi_chart(df, th, with_levels=show_levels), width="stretch")
    last_closed = fmt.local_time(s["candle_open_time"], tz, "%d/%m %H:%M")
    st.caption(f"Fuente: {fmt.md(market['source'])}. Horas locales. Azul: la vela cerró por encima de su apertura; "
               f"rojo: por debajo. La vela en curso se ve más clara: los agentes usan solo velas cerradas "
               f"(la última abrió el {last_closed}). Stops candidatos: {fmt.num(lv['stop_1_5_atr'], 0)} (1,5 ATR) y "
               f"{fmt.num(lv['stop_2_atr'], 0)} (2 ATR); objetivos: {fmt.num(lv['target_3_atr'], 0)} (3 ATR) y "
               f"{fmt.num(lv['target_4_atr'], 0)} (4 ATR).")
    with st.expander("Ver los datos en una tabla", icon=":material/table:"):
        table = df.iloc[::-1][["hora", "open", "high", "low", "close", "volume", "ema20", "ema50", "rsi14", "estado"]]
        number = st.column_config.NumberColumn
        st.dataframe(table, hide_index=True, height=320, column_config={
            "hora": "Vela (hora local)", "open": number("Apertura", format="localized"),
            "high": number("Máximo", format="localized"), "low": number("Mínimo", format="localized"),
            "close": number("Cierre", format="localized"), "volume": number("Volumen (BTC)", format="localized"),
            "ema20": number("EMA 20", format="localized"), "ema50": number("EMA 50", format="localized"),
            "rsi14": number("RSI 14", format="%.1f"), "estado": "Vela"})


# ------------------------------------------------------------------ consulta

def query_section(client: ApiClient) -> None:
    st.subheader("Consultá a los agentes")
    with st.form("consulta"):
        query = st.text_area("Consulta", value=DEFAULT_QUERY, max_chars=MAX_QUERY_CHARS, height=90,
                             help="El sistema solo analiza longs en BTC. Las consultas fuera de tema o que intentan "
                                  "cambiar las instrucciones de los agentes se rechazan.")
        left, right = st.columns([2, 3], vertical_alignment="bottom")
        profile = left.segmented_control("Perfil de riesgo", options=list(PROFILES), default="moderado",
                                         format_func=PROFILES.get, key="profile")
        notify = right.checkbox("Notificar al webhook si la recomendación es long", value=False,
                                help="Solo funciona con una clave de NOTIFY_API_KEYS y con WEBHOOK_URL configurado.")
        submitted = st.form_submit_button("Analizar", type="primary", icon=":material/send:")
    if not submitted:
        return
    text = (query or "").strip()
    if len(text) < 3:
        st.warning("Escribí una consulta.", icon=":material/edit:")
        return
    entry: dict[str, Any] = {"query": text, "profile": profile or "moderado", "notify": notify,
                             "at": datetime.now(timezone.utc).isoformat()}
    with st.spinner("Los agentes están analizando. Con un modelo local puede tardar uno o dos minutos."):
        try:
            entry["response"] = client.analyze(text, entry["profile"], notify)
        except ApiError as exc:
            entry["error"] = {"status": exc.status, "message": exc.message, "rule": exc.rule, "detail": exc.detail}
    tab_performance.load_metrics.clear()  # la consulta (aun bloqueada) ya cuenta en las métricas en vivo
    st.session_state["last"] = entry
    history = st.session_state.setdefault("history", [])
    history.insert(0, entry)
    del history[HISTORY_SIZE:]
    st.rerun()  # vuelve a dibujar el gráfico con los niveles de la recomendación


# ------------------------------------------------------------------ respuesta

def response_section(entry: dict[str, Any], tz: str | None) -> None:
    when = fmt.local_time(entry["at"], tz, "%d/%m %H:%M")
    st.caption(f"Última consulta ({when}, perfil {PROFILES.get(entry['profile'], '')}): {fmt.md(entry['query'])}")
    if "error" in entry:
        err = entry["error"]
        st.error(fmt.md(err["message"]), icon=":material/error:")
        if err.get("detail") and err["detail"] != err["message"]:
            st.caption(f"Detalle de la API: {fmt.md(err['detail'])}")
        return
    resp = entry["response"]
    with st.container(border=True):
        _verdict(resp)
        _flags(resp)
        st.caption(fmt.md(resp.get("disclaimer", "")))
    telemetry = resp.get("telemetry")
    if telemetry:
        _dialogue(telemetry)
        _request_metrics(telemetry)


def _verdict(resp: dict[str, Any]) -> None:
    rec = resp.get("recommendation")
    if resp["status"] != "approved" or not rec:
        st.badge("Sin recomendación", icon=":material/block:", color="orange")
        st.markdown(fmt.md(resp.get("message") or "Los agentes no llegaron a una recomendación aprobada."))
        return
    rounds = resp.get("rounds", 0)
    approved = f"Aprobada por el verificador {'en la primera ronda' if rounds == 1 else f'tras {rounds} rondas'}."
    if rec["decision"] == "long":
        st.badge("Long", icon=":material/trending_up:", color="blue")
        st.caption(approved)
        entry, stop, target = rec["entry"], rec["stop_loss"], rec["take_profit"]
        cols = st.columns(5)
        # Precios sin decimales para que entren en la tarjeta; el valor exacto queda en la ayuda.
        cols[0].metric("Entrada (USDT)", fmt.num(entry), border=True, help=f"Exacto: {fmt.num(entry, 2)}")
        cols[1].metric("Stop loss (USDT)", fmt.num(stop), delta=f"{fmt.num(100 * (stop / entry - 1), 2)} %",
                       delta_color="off", border=True, help=f"Exacto: {fmt.num(stop, 2)}")
        cols[2].metric("Objetivo (USDT)", fmt.num(target), delta=f"+{fmt.num(100 * (target / entry - 1), 2)} %",
                       delta_color="off", border=True, help=f"Exacto: {fmt.num(target, 2)}")
        cols[3].metric("Riesgo/beneficio", fmt.num(rec.get("risk_reward"), 2), border=True,
                       help="(objetivo − entrada) / (entrada − stop). Se calcula en código, no lo calcula el LLM.")
        cols[4].metric("Confianza", fmt.CONFIDENCE.get(rec["confidence"], fmt.DASH), border=True)
    else:
        st.badge("No operar", icon=":material/pause_circle:", color="gray")
        st.caption(approved)
    st.markdown("**Razonamiento del analista**")
    st.markdown(fmt.md(rec.get("rationale", "")))
    sources = resp.get("sources") or []
    if sources:
        st.markdown("**Fuentes citadas**")
        st.markdown("\n".join(f"- {SOURCE_KINDS.get(s.get('kind'), 'Fuente')}: {fmt.md(s.get('label') or s.get('id'))}"
                              for s in sources))


def _flags(resp: dict[str, Any]) -> None:
    if resp.get("cached"):
        st.info("Respuesta de la caché: la misma consulta ya se respondió con la última vela cerrada.",
                icon=":material/bolt:")
    if resp.get("read_only"):
        st.warning("Se detectó contenido externo sospechoso (noticias o base de conocimiento): el análisis corrió "
                   "en modo solo lectura y no se envían notificaciones.", icon=":material/shield:")
    if resp.get("notified"):
        st.success("Se envió la notificación al webhook.", icon=":material/notifications:")
    if resp.get("message") and resp["status"] == "approved":
        st.caption(fmt.md(resp["message"]))


def _dialogue(t: dict[str, Any]) -> None:
    turns = t.get("dialogue") or []
    rounds = max((d.get("round", 0) for d in turns), default=0)
    summary = f"{len(turns)} {'paso' if len(turns) == 1 else 'pasos'}"
    if rounds:
        summary += f", {rounds} {'ronda' if rounds == 1 else 'rondas'}"
    with st.expander(f"Diálogo entre agentes ({summary})", icon=":material/forum:"):
        st.caption("El analista propone; un chequeo en código revisa precios, R/R y fuentes antes de gastar una "
                   "llamada al verificador; el verificador aprueba o pide una corrección; las reglas de salida "
                   "revisan la respuesta final.")
        for rnd, group in itertools.groupby(turns, key=lambda d: d.get("round", 0)):
            st.markdown(f"**Ronda {rnd}**" if rnd else "**Antes de los agentes**")
            for turn in group:
                st.markdown(fmt.turn_line(turn))
                for line in fmt.turn_details(turn):
                    st.caption(line)


def _request_metrics(t: dict[str, Any]) -> None:
    calls = t.get("llm_calls") or []
    with st.expander("Métricas de esta consulta", icon=":material/speed:"):
        cols = st.columns(5)
        cols[0].metric("Tiempo total", fmt.dur(t.get("latency_ms")), border=True)
        cols[1].metric("Tokens", fmt.num(t.get("input_tokens", 0) + t.get("output_tokens", 0)), border=True,
                       help=f"Entrada {fmt.num(t.get('input_tokens'))} + salida {fmt.num(t.get('output_tokens'))}, "
                            "sumando todas las llamadas al LLM.")
        cols[2].metric("Llamadas al LLM", fmt.num(len(calls)), border=True)
        # Con 5 tarjetas por fila entran títulos de unos 14 caracteres; el detalle va en la ayuda.
        cols[3].metric("Contexto útil", f"{fmt.num(t.get('kb_chunks_cited'))} de {fmt.num(t.get('kb_chunks_retrieved'))}",
                       border=True, help="Cobertura de contexto útil: fragmentos de la base de conocimiento citados por "
                                         "la propuesta aprobada, de los recuperados.")
        cols[4].metric("Duplicadas", fmt.num(t.get("duplicate_tool_calls_avoided", 0)), border=True,
                       help="Llamadas repetidas evitadas: herramientas pedidas dos veces con los mismos argumentos "
                            "se ejecutan una sola vez.")
        if calls:
            st.markdown("**Llamadas al LLM**")
            st.dataframe(pd.DataFrame([{"Agente": tab_performance.AGENT_NAMES.get(c["agent"], c["agent"]),
                                        "Modelo": f"{c['provider']}:{c['model']}",
                                        "Tokens de entrada": c["input_tokens"], "Tokens de salida": c["output_tokens"],
                                        "Tiempo": fmt.dur(c["latency_ms"])} for c in calls]), hide_index=True,
                         column_config={"Tokens de entrada": st.column_config.NumberColumn(format="localized"),
                                        "Tokens de salida": st.column_config.NumberColumn(format="localized")})
        stages = t.get("stage_latency_ms") or {}
        tools = t.get("tool_latency_ms") or {}
        left, right = st.columns(2)
        if stages:
            left.markdown("**Tiempo por etapa**")
            names = dict(charts.STAGES)
            left.dataframe(pd.DataFrame([{"Etapa": names.get(k, k), "Tiempo": fmt.dur(v)} for k, v in stages.items()]),
                           hide_index=True)
        if tools:
            right.markdown("**Tiempo por herramienta**")
            right.dataframe(pd.DataFrame([{"Herramienta": fmt.TOOLS.get(k, k), "Tiempo": fmt.dur(v)}
                                          for k, v in tools.items()]), hide_index=True)
        if t.get("guardrails"):
            st.markdown("**Guardrails activados:** " + ", ".join(fmt.md(g) for g in t["guardrails"]))


# ------------------------------------------------------------------ historial

def history_section(tz: str | None) -> None:
    history = st.session_state.get("history") or []
    if len(history) < 2:
        return
    rows = []
    for e in history:
        resp = e.get("response") or {}
        rec = resp.get("recommendation") or {}
        if "error" in e:
            result = f"Error: {e['error']['message']}"
        elif resp.get("status") == "approved":
            result = fmt.DECISIONS.get(rec.get("decision"), "")
        else:
            result = "Sin recomendación"
        tel = resp.get("telemetry") or {}
        rows.append({"Hora": fmt.local_time(e["at"], tz, "%H:%M:%S"), "Consulta": e["query"],
                     "Perfil": PROFILES.get(e["profile"], ""), "Resultado": result,
                     "Tiempo": fmt.dur(tel.get("latency_ms")) if tel else fmt.DASH,
                     "Caché": "sí" if resp.get("cached") else ""})
    with st.expander(f"Consultas de esta sesión ({len(history)})", icon=":material/history:"):
        st.caption("Quedan solo en memoria mientras la pestaña siga abierta; no se escriben en disco.")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
