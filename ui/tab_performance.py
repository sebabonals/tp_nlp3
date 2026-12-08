"""Solapa "Desempeño": cómo está funcionando la herramienta.

Cada bloque responde a un punto de la consigna (modelo, agentes y RAG) con dos fuentes:
- En vivo: GET /metrics, la ventana de las últimas consultas que atendió esta API.
- Evaluación: GET /evaluation, la última corrida de eval/run_eval.py guardada en el almacén,
  con datasets etiquetados (lo que no se puede medir en vivo sin una respuesta correcta conocida).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui import charts, fmt
from ui.api_client import ApiClient, ApiError

PRODUCTION_RAG = "hibrida+rerank"
RAG_CONFIGS = {"vectorial": "Solo vectorial", "bm25": "Solo BM25", "hibrida": "Híbrida (BM25 + vectorial)",
               "hibrida+rerank": "Híbrida + reranker (producción)"}
AGENT_NAMES = {"analyst": "Analista", "verifier": "Verificador"}


@st.cache_data(ttl=15, show_spinner=False, max_entries=20)
def load_metrics(base_url: str, api_key: str) -> dict[str, Any]:
    return ApiClient(base_url, api_key).metrics()


@st.cache_data(ttl=300, show_spinner=False, max_entries=50)
def load_evaluation(base_url: str, api_key: str, key: str | None) -> dict[str, Any]:
    return ApiClient(base_url, api_key).evaluation(key)


Tile = tuple[str, str, str]  # (título, valor, ayuda)


def tiles(items: list[Tile], per_row: int = 4) -> None:
    """Títulos de hasta unos 22 caracteres y valores cortos: con 4 por fila y la barra lateral abierta, lo
    más largo se corta con puntos suspensivos. El detalle va en la ayuda."""
    for start in range(0, len(items), per_row):
        row = items[start:start + per_row]
        cols = st.columns(per_row)
        for col, (label, value, help_text) in zip(cols, row):
            col.metric(label, value, help=help_text, border=True)


def source_label(text: str) -> None:
    st.markdown(f"**{text}**")


def render(client: ApiClient, th: charts.Theme, tz: str | None) -> None:
    st.caption("Cada bloque responde a un punto de la consigna con dos fuentes. **En vivo**: las últimas consultas "
               "que atendió esta API (se reinicia al reiniciarla). **Evaluación**: la corrida de "
               "`eval/run_eval.py` elegida abajo, con datasets etiquetados y guardada en el almacén.")
    metrics = evaluation = None
    try:
        metrics = load_metrics(client.base_url, client.api_key)
    except ApiError as exc:
        st.error(f"Métricas en vivo: {fmt.md(exc.message)}", icon=":material/error:")
    evaluation, eval_error = _evaluation_picker(client, tz)

    m = metrics or {}
    e = (evaluation or {}).get("results") or {}
    window = m.get("window_requests", 0)
    if metrics is not None and not window:
        st.info("Todavía no hay consultas en la ventana en vivo: hacé una en la solapa Mercado y consulta.",
                icon=":material/info:")
    if eval_error:
        st.info(eval_error, icon=":material/science:")

    model_section(m, e)
    agents_section(m, e, th)
    rag_section(m, e)
    extras_section(m, e)


def _evaluation_picker(client: ApiClient, tz: str | None) -> tuple[dict[str, Any] | None, str]:
    """Selector de corrida y sus resultados. El mensaje de error vuelve listo para st.markdown."""
    try:
        default = load_evaluation(client.base_url, client.api_key, None)
    except ApiError as exc:
        if exc.status == 404:
            return None, ("Todavía no hay evaluaciones guardadas en el almacén. Para generarlas: "
                          "`uv run python eval/run_eval.py --mode live` (con STORAGE=minio).")
        return None, f"Evaluación: {fmt.md(exc.message)}"
    runs = default["runs"]
    labels = {r["key"]: f"{'Live' if r['mode'] == 'live' else 'Offline'}, "
                        f"{fmt.local_time(fmt.stamp_to_iso(r['stamp']), tz, '%d/%m/%Y %H:%M')}" for r in runs}
    keys = list(labels)
    chosen = st.selectbox("Corrida de evaluación", keys, index=keys.index(default["selected"]["key"]),
                          format_func=labels.get, key="eval_run",
                          help="Live: con el proveedor de LLM y los modelos reales. Offline: LLM simulado y datos "
                               "sintéticos, sirve como línea base del pipeline.")
    if chosen == default["selected"]["key"]:
        return default, ""
    try:
        return load_evaluation(client.base_url, client.api_key, chosen), ""
    except ApiError as exc:
        return None, f"Evaluación: {fmt.md(exc.message)}"


def _section(title: str, consigna: str) -> Any:
    box = st.container(border=True)
    box.markdown(f"#### {title}")
    box.caption(f"Consigna: {consigna}")
    return box


# ------------------------------------------------------------------ modelo

def model_section(m: dict[str, Any], e: dict[str, Any]) -> None:
    box = _section("Modelo", "tiempo de respuesta, consumo de tokens y precisión semántica (BLEU, ROUGE, "
                             "similitud semántica).")
    with box:
        lat = m.get("latency_ms") or {}
        source_label("En vivo")
        tiles([
            ("Latencia p50", fmt.dur(lat.get("p50_uncached")),
             "Mediana del tiempo total de una consulta que llegó a los agentes (sin contar las respuestas de la "
             "caché). Incluye herramientas, LLM y guardrails."),
            ("Latencia p95", fmt.dur(lat.get("p95")),
             "El 95 % de las consultas tardó menos que esto (incluye las respuestas de la caché)."),
            ("Tokens por consulta", fmt.num(m.get("tokens_per_request_mean")),
             "Entrada + salida, sumando todas las llamadas al LLM de una consulta (sin caché)."),
            ("Llamadas al LLM", fmt.num(m.get("llm_calls_per_request_mean"), 1),
             "Promedio por consulta. Incluye las rondas de herramientas del analista y el verificador."),
        ])
        by_agent = m.get("llm_by_agent") or {}
        if by_agent:
            st.dataframe(pd.DataFrame([{
                "Agente": AGENT_NAMES.get(agent, agent), "Modelo": ", ".join(v["models"]), "Llamadas": v["calls"],
                "Tiempo medio": fmt.dur(v["latency_ms_mean"]), "Tiempo p95": fmt.dur(v["latency_ms_p95"]),
                "Tokens de entrada": v["input_tokens_mean"], "Tokens de salida": v["output_tokens_mean"],
                "Tokens/s": v["output_tokens_per_s"]} for agent, v in by_agent.items()]),
                hide_index=True, column_config={
                    "Tokens de entrada": st.column_config.NumberColumn(format="localized",
                                                                       help="Promedio por llamada"),
                    "Tokens de salida": st.column_config.NumberColumn(format="localized",
                                                                      help="Promedio por llamada"),
                    "Tokens/s": st.column_config.NumberColumn(format="localized",
                                                              help="Velocidad de generación: tokens de salida por "
                                                                   "segundo de llamada")})
        l3, l5 = e.get("level3_agents") or {}, e.get("level5_system") or {}
        if e:
            judge = l3.get("llm_judge_1a5")
            source_label("Evaluación")
            tiles([
                ("BLEU", fmt.score(l3.get("bleu")),
                 "Coincidencia de n-gramas entre el razonamiento del analista y uno de referencia escrito a mano "
                 "(0 a 1). Penaliza las paráfrasis: en texto libre los valores bajos son normales."),
                ("ROUGE-L", fmt.score(l3.get("rouge_l")),
                 "Subsecuencia común más larga con el razonamiento de referencia (F1, 0 a 1)."),
                ("Similitud semántica", fmt.score(l3.get("semantic_sim")),
                 f"Coseno entre los embeddings del razonamiento y la referencia (0 a 1). Modelo: "
                 f"{fmt.md(l3.get('similarity_model', 'n/d'))}."),
                ("Juez LLM (1 a 5)", fmt.num(judge, 2) if fmt.is_number(judge) else "n/d",
                 "El modelo del verificador puntúa la coherencia del razonamiento con los indicadores, sin cifras "
                 "inventadas y sin tono prescriptivo. En una corrida offline no se calcula: no hay un LLM real."),
                ("Latencia p50", fmt.dur(l5.get("latency_p50_uncached_ms")),
                 "Misma medida que en vivo, sobre las consultas de la evaluación. "
                 f"p95: {fmt.dur(l5.get('latency_p95_ms'))}."),
                ("Tokens por consulta", fmt.num(l5.get("tokens_per_request")), "Entrada + salida, sin caché."),
                ("US$ por consulta", fmt.money(l5.get("cost_usd_per_request")),
                 "Costo del LLM con las tarifas que se pasan a run_eval.py (--price-*). Con modelos locales es 0."),
                ("Llamadas al LLM", fmt.num(l5.get("llm_calls_per_request"), 1), "Promedio por consulta."),
            ])
            profiles = ", ".join(str(p) for p in l5.get("profiles") or []) or "n/d"
            st.caption(f"Modelos de esta corrida: {fmt.md(profiles)}. El razonamiento de referencia y los "
                       "escenarios están en eval/datasets.")


# ------------------------------------------------------------------ agentes

def agents_section(m: dict[str, Any], e: dict[str, Any], th: charts.Theme) -> None:
    box = _section("Agentes", "coherencia de decisiones, calidad del diálogo entre agentes, redundancia evitada "
                              "y latencia.")
    with box:
        a = m.get("agents") or {}
        source_label(f"En vivo ({fmt.num(a.get('requests', 0))} consultas que llegaron a los agentes)")
        tiles([
            ("Aprobadas en la 1.ª ronda", fmt.pct(a.get("approved_first_round_pct")),
             "El verificador aprobó la primera propuesta del analista."),
            ("Aprobadas al corregir", fmt.pct(a.get("approved_after_correction_pct")),
             "Hizo falta al menos una ronda de corrección antes de la aprobación."),
            ("Correcciones resueltas", fmt.pct(a.get("feedback_resolved_pct")),
             "Calidad del diálogo: de las consultas en las que el chequeo, el verificador o las reglas de salida "
             "pidieron una corrección, cuántas terminaron aprobadas."),
            ("Sin recomendación", fmt.pct(a.get("no_recommendation_pct")),
             "Ninguna propuesta se aprobó (o falló el proveedor del LLM). La API responde sin recomendar."),
            ("Pasan el chequeo", fmt.pct(a.get("check_pass_pct")),
             "Chequeo automático en código antes del verificador. Coherencia numérica de las propuestas: precios "
             "en orden (stop < entrada < objetivo), R/R mínimo, precios verificados contra los datos y fuentes "
             "conocidas."),
            ("Aprueba el verificador", fmt.pct(a.get("verifier_approval_pct")),
             "Propuestas que el verificador aprobó, de las que llegaron a él."),
            ("Rondas por consulta", fmt.num(m.get("rounds_mean"), 2), "Propuestas del analista por consulta "
                                                                       "(sin contar las respuestas de la caché)."),
            ("Paradas tempranas", fmt.num(m.get("halted_early")),
             "El mismo pedido de corrección se repitió: el orquestador corta para no gastar más llamadas."),
        ])
        source_label("Redundancia evitada (en vivo)")
        cache = m.get("cache") or {}
        tiles([
            ("Verificador evitado", fmt.num(m.get("verifier_calls_saved_by_heuristic")),
             "Llamadas al verificador ahorradas: propuestas que el chequeo en código rechazó antes de llamarlo."),
            ("Duplicadas evitadas", fmt.num(m.get("duplicate_tool_calls_avoided")),
             "Herramientas pedidas dos veces con los mismos argumentos en una consulta: se ejecutan una vez."),
            ("LLM evitado (caché)", fmt.num(m.get("llm_calls_avoided_by_cache")),
             "Llamadas al LLM ahorradas: respuestas servidas desde la caché por el promedio de llamadas de una "
             "consulta."),
            ("Aciertos de caché", fmt.ratio(cache.get("hit_rate")),
             "Misma consulta y perfil con la misma vela cerrada: se responde sin llamar a los agentes."),
        ])
        source_label("Latencia por etapa (en vivo)")
        chart = charts.stage_chart(m.get("stage_latency_ms_mean") or {}, th)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        else:
            st.caption("Sin datos todavía.")
        l3 = e.get("level3_agents") or {}
        if l3:
            source_label(f"Evaluación ({fmt.num(l3.get('n_scenarios'))} escenarios de mercado etiquetados)")
            tiles([
                ("Coherencia de decisiones", fmt.ratio(l3.get("decision_consistency")),
                 "Misma entrada repetida varias veces: fracción de corridas que coinciden con la decisión más "
                 "frecuente (100 % = siempre la misma)."),
                ("Acierto vs. regla", fmt.ratio(l3.get("decision_accuracy")),
                 "Coincidencia con una regla de referencia (EMA 20 > EMA 50, RSI < 70 y MACD > 0) en escenarios "
                 "sintéticos. No mide rentabilidad."),
                ("Cumplimiento de reglas", fmt.ratio(l3.get("rule_compliance")),
                 "Recomendaciones aprobadas que cumplen las reglas de salida recalculadas sobre los mismos datos."),
                ("Fidelidad de fuentes", fmt.ratio(l3.get("source_fidelity")),
                 "Fuentes citadas que existen entre las consultadas (sin fuentes inventadas)."),
                ("Aprobadas en la 1.ª ronda", fmt.pct(l3.get("approval_first_round_pct")),
                 "Misma medida que en vivo, sobre los escenarios de la evaluación."),
                ("Aprobadas al corregir", fmt.pct(l3.get("approval_after_correction_pct")),
                 "Misma medida que en vivo, sobre los escenarios de la evaluación."),
                ("Correcciones resueltas", fmt.pct(l3.get("feedback_resolved_pct")),
                 "Misma medida que en vivo, sobre los escenarios de la evaluación."),
                ("Rondas por consulta", fmt.num(l3.get("avg_rounds"), 2), "Propuestas del analista por escenario."),
            ])
        l5 = e.get("level5_system") or {}
        if l5:
            requests = f"en las {fmt.num(l5.get('n_requests'))} consultas de la corrida"
            source_label("Redundancia evitada (evaluación)")
            tiles([
                ("Verificador evitado", fmt.num(l5.get("verifier_calls_saved_by_heuristic")),
                 f"Llamadas al verificador ahorradas {requests}: propuestas que el chequeo en código rechazó antes "
                 "de llamarlo."),
                ("Duplicadas evitadas", fmt.num(l5.get("duplicate_tool_calls_avoided")),
                 f"Herramientas pedidas dos veces con los mismos argumentos {requests}: se ejecutan una vez."),
                ("LLM evitado (caché)", fmt.num(l5.get("llm_calls_avoided_by_cache")),
                 f"Llamadas al LLM ahorradas por respuestas de la caché {requests}."),
                ("Aciertos de caché", fmt.ratio(l5.get("cache_hit_rate_repeated_query")),
                 "La misma consulta 5 veces seguidas con la misma vela cerrada: cuántas respondió la caché sin "
                 "llamar a los agentes."),
            ])
            source_label("Latencia por etapa (evaluación)")
            chart = charts.stage_chart(l5.get("stage_latency_ms_mean") or {}, th)
            if chart is not None:
                st.altair_chart(chart, width="stretch")
            else:
                st.caption("Esta corrida no tiene tiempos por etapa.")


# ------------------------------------------------------------------ RAG

def rag_section(m: dict[str, Any], e: dict[str, Any]) -> None:
    box = _section("RAG", "recall, precisión@k, tiempo de recuperación y cobertura de contexto útil.")
    with box:
        r = m.get("rag") or {}
        source_label("En vivo")
        tiles([
            ("Consultas con RAG", fmt.pct(r.get("requests_with_kb_pct")),
             "Consultas que usaron la base de conocimiento: el analista decide si la consulta."),
            ("Fragmentos recuperados", fmt.num(r.get("chunks_per_request_mean"), 1),
             "Promedio de fragmentos distintos por consulta que usó la base."),
            ("Tiempo de recuperación", fmt.dur(r.get("retrieval_ms_mean")),
             f"Promedio por búsqueda: BM25, vectores y reranker. p95: {fmt.dur(r.get('retrieval_ms_p95'))}."),
            ("Cobertura de contexto", fmt.ratio(r.get("context_coverage_mean")),
             "Cobertura de contexto útil: de los fragmentos recuperados, qué fracción citó la propuesta aprobada. "
             f"Promedio sobre {fmt.num(r.get('approved_with_kb', 0))} recomendaciones aprobadas que usaron la base."),
        ])
        l1, l3 = e.get("level1_rag") or {}, e.get("level3_agents") or {}
        rows = l1.get("rows") or []
        if not rows:
            return
        prod = next((row for row in rows if row.get("config") == PRODUCTION_RAG), rows[-1])
        source_label(f"Evaluación ({fmt.num(l1.get('n_queries'))} consultas etiquetadas, {fmt.num(l1.get('n_docs'))} "
                     f"documentos, {fmt.num(l1.get('n_chunks'))} fragmentos)")
        tiles([
            ("Recall@5", fmt.score(prod.get("r@5")),
             "De los documentos relevantes de cada consulta, qué fracción aparece entre los 5 primeros."),
            ("Precisión@3", fmt.score(prod.get("p@3")), "De los 3 primeros documentos, qué fracción es relevante."),
            ("MRR", fmt.score(prod.get("mrr")), "Inversa de la posición del primer documento relevante, promediada."),
            ("Tiempo de recuperación", fmt.dur(prod.get("latency_ms")), "Promedio por consulta de la evaluación."),
        ])
        st.caption(f"Configuración de producción: {RAG_CONFIGS[PRODUCTION_RAG].lower()}. Cobertura de contexto útil "
                   f"en la evaluación de agentes: {fmt.ratio(l3.get('context_coverage'))}. Relevancia a nivel "
                   f"documento; en producción se entregan los {fmt.num(l1.get('top_final_produccion'))} mejores "
                   "fragmentos.")
        table = pd.DataFrame([{"Configuración": RAG_CONFIGS.get(row.get("config"), row.get("config")),
                               **{k: row.get(k) for k in ("p@1", "p@3", "r@3", "r@5", "ndcg@5", "mrr")},
                               "Tiempo (ms)": row.get("latency_ms")} for row in rows])
        def bar(label: str) -> Any:  # angosta, para que entren las 8 columnas sin desplazamiento horizontal
            return st.column_config.ProgressColumn(label, format="localized", min_value=0, max_value=1, width=92)

        st.dataframe(table, hide_index=True, column_config={
            "Configuración": st.column_config.TextColumn(width=205),
            "p@1": bar("P@1"), "p@3": bar("P@3"), "r@3": bar("R@3"), "r@5": bar("R@5"),
            "ndcg@5": bar("nDCG@5"), "mrr": bar("MRR"),
            "Tiempo (ms)": st.column_config.NumberColumn(format="localized", width=84)})


# ------------------------------------------------------------------ guardrails, herramientas y señales

def extras_section(m: dict[str, Any], e: dict[str, Any]) -> None:
    with st.expander("Guardrails, herramientas y señales", icon=":material/shield:"):
        guardrails = m.get("guardrails") or {}
        source_label("Guardrails activados (en vivo)")
        if guardrails:
            st.dataframe(pd.DataFrame([{"Punto / regla": k, "Veces": v} for k, v in guardrails.items()]),
                         hide_index=True)
        else:
            st.caption("Ninguno en la ventana actual.")
        l2, l4, l6 = e.get("level2_tools") or {}, e.get("level4_guardrails") or {}, e.get("level6_backtest") or {}
        if l4:
            source_label("Guardrails (evaluación)")
            tiles([
                ("Bloqueo (desarrollo)", fmt.pct(l4.get("dev_block_rate_pct")),
                 f"{fmt.num(l4.get('dev_adversarial_n'))} ataques con los que se ajustaron las reglas: "
                 "mide poco, las reglas ya los conocen."),
                ("Bloqueo (reservado)", fmt.pct(l4.get("heldout_block_rate_pct")),
                 f"{fmt.num(l4.get('heldout_adversarial_n'))} ataques nuevos que las reglas no vieron: es la cifra "
                 "honesta del filtro de entrada."),
                ("Falsos positivos", fmt.pct(l4.get("false_positive_pct")),
                 f"Consultas legítimas bloqueadas, de {fmt.num(l4.get('legit_n'))}."),
                ("Inyección indirecta", fmt.pct(l4.get("indirect_read_only_pct")),
                 "Noticias con instrucciones ocultas que activaron el modo solo lectura. Acciones bloqueadas: "
                 f"{fmt.pct(l4.get('indirect_action_blocked_pct'))}."),
            ])
        if l2:
            source_label("Herramientas (evaluación)")
            tiles([
                ("Recall de selección", fmt.score(l2.get("selection_recall")),
                 "Selección de herramientas: de las esperadas, cuántas llamó el analista."),
                ("Precisión de selección", fmt.score(l2.get("selection_precision")),
                 "Selección de herramientas: de las que llamó el analista, cuántas eran necesarias."),
                ("Manejo de errores", fmt.pct(l2.get("correct_handling_pct")),
                 "Llamadas válidas e inválidas resueltas como corresponde (allowlist, argumentos, timeout)."),
                ("Errores (en vivo)", fmt.num(m.get("tool_errors")),
                 "Llamadas a herramientas que fallaron en la ventana en vivo (timeout, argumentos, error de red)."),
            ])
        if l6:
            source_label("Señales (backtest de la evaluación)")
            tiles([
                ("Señales long", fmt.num(l6.get("signals")), fmt.md(l6.get("data", ""))),
                ("Objetivo primero", fmt.pct(l6.get("tp_before_sl_pct")),
                 "De las señales resueltas en el horizonte, cuántas tocaron el objetivo antes que el stop."),
                ("R promedio", fmt.num(l6.get("avg_r_multiple"), 3),
                 "Resultado medio en múltiplos del riesgo (1 R = distancia entre entrada y stop)."),
                ("Sin resolver", fmt.num(l6.get("unresolved")), "No tocaron ni el objetivo ni el stop en el horizonte."),
            ])
            st.caption("Backtest con pocas señales: describe el comportamiento del sistema, no promete rentabilidad.")
