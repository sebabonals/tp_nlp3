# Guion de la presentación (15 minutos)

La consigna pide exponer los resultados más relevantes y cómo se aplicaría la solución en un contexto real.

| Minutos | Bloque | Contenido |
|---|---|---|
| 0:00–1:30 | Problema | Decidir un long en BTC mezcla datos numéricos, noticias y criterio. Objetivo: una recomendación estructurada, trazable y que no invente números. No es asesoramiento financiero. |
| 1:30–4:00 | Arquitectura | Diagrama de `docs/arquitectura.md`. Principio: el LLM propone y el host controla. Analista ⇄ herramientas, chequeo en código, verificador, guardrail de salida y acción final con permiso. |
| 4:00–7:00 | Demo en vivo | `docker compose --profile demo up demo` y la pantalla (`UI_API_URL=http://127.0.0.1:8001 UI_API_KEY=demo uv run --group ui streamlit run ui/app.py`). Mostrar en la pantalla: el gráfico; una consulta normal con fuentes citadas, los niveles sobre el gráfico y el diálogo entre agentes; una injection bloqueada; la solapa "Desempeño". Con curl: 401 sin clave. Una noticia maliciosa que deja el análisis en solo lectura. |
| 7:00–9:30 | RAG | Base de conocimiento con metadatos. Tabla de las 4 configuraciones del retriever (vectorial, BM25, híbrida, híbrida + reranking). Por qué BM25 importa con números exactos ("RSI 70", "1.5×ATR"). Limitación de modelos en inglés sobre corpus en español. |
| 9:30–12:00 | Seguridad y evaluación | Precios verificados: un número inventado por el LLM se rechaza en código. Guardrails: desarrollo vs. held-out (la detección por patrones es débil; la defensa en profundidad no depende de ella). Agentes: rondas, consistencia, BLEU/ROUGE, LLM-as-judge. Costos: caché por vela y verificador económico. |
| 12:00–14:00 | Contexto real | Uso como asistente de un analista o mesa de trading: notificación a Slack con permiso explícito, auditoría para cumplimiento, cambio de proveedor de LLM por configuración, despliegue en contenedores (Kubernetes como siguiente paso). Qué faltaría: Prompt Guard, datos on-chain, backtest más largo y aprobación humana antes de cualquier ejecución. |
| 14:00–15:00 | Cierre | Resultados clave, limitaciones y próximos pasos. |

Consejos:
- Grabar la demo como respaldo por si falla la red.
- Llevar los números de `results_live.md` y de la línea base offline.
