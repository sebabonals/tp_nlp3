# Informe técnico — API Agentes BTC

> Esqueleto con las secciones que exige la consigna (Clase 1). Completar con los resultados de `--mode live` y exportar a `docs/informe.pdf`, por ejemplo con `pandoc informe_esqueleto.md -o informe.pdf`.

## 1. Objetivo del proyecto

Sistema multiagente de apoyo a la decisión que evalúa si las condiciones de mercado de BTC (velas de 4h) justifican una operación long y, en ese caso, propone entrada, stop loss y take profit con una relación riesgo/beneficio mínima de 2. Uso académico; no es asesoramiento financiero.

## 2. Arquitectura general

- Diagrama de flujo: ver `docs/arquitectura.md` (exportar el diagrama mermaid como imagen).
- Descripción de componentes: tabla de `docs/arquitectura.md`.
- Principio rector: el LLM propone y el host controla. Ninguna acción ni número depende solo de lo que diga el modelo.

## 3. Implementación técnica

- **Herramientas:** FastAPI, Pydantic, pandas, httpx, rank_bm25, sentence-transformers (`all-MiniLM-L6-v2`), cross-encoder `ms-marco-MiniLM-L-6-v2`, SDK `minio` (S3), uv, Docker, MinIO (S3 local; imagen `coollabsio/minio` RELEASE.2025-10-15 fijada por digest).
- **Almacenamiento:** nada en disco. El índice vectorial (numpy, `.npz` con huella), los modelos, la auditoría y los resultados de la eval van a un bucket S3 (MinIO o AWS). MinIO dejó de publicar imágenes y archivó su edición comunitaria (2025-2026); se usa la reconstrucción de Coolify del último release (2025-10-15, que corrige CVE-2025-62506). Al no recibir más parches, se limita a uso local con puertos en 127.0.0.1.
- **Módulos principales:** orquestador (máquina de estados), agentes analista y verificador, registro de herramientas, RAG híbrido, guardrails, caché, webhook, auditoría y monitoreo (`/metrics`).
- **Pantalla:** Streamlit y Altair. Muestra el gráfico de BTC, recibe consultas con su respuesta y el diálogo entre agentes, y tiene una solapa "Desempeño" con las métricas de la consigna. Es un cliente más de la API, solo en 127.0.0.1.
- **Datos:** Binance (`data-api.binance.vision`, solo datos públicos), Free Crypto News API (cryptocurrency.cv, uso gratuito de la API hosteada; el código del proyecto es "source-available"), Fear & Greed Index (alternative.me).
- **RAG:**
  - base de conocimiento de 19 documentos y 22 fragmentos;
  - fragmentos de 200 tokens con solapamiento de 60;
  - BM25 + vectorial fusionados con RRF (k=60), con tope de 2 fragmentos por documento;
  - reranking con cross-encoder y top-4 final;
  - metadatos de fuente, fecha y tipo, propagados hasta la respuesta.
- **Agentes:**
  - ciclo draft → review → execute;
  - chequeo heurístico previo en código, que incluye la verificación de precios;
  - máximo 2 correcciones y parada temprana si el feedback se repite.
- **Señales:** indicadores sobre la última vela cerrada, para evitar el sesgo de anticipación de la vela en curso.

**Limitación de los modelos (decisión del proyecto):** los modelos de embeddings y de reranking están entrenados en inglés, como en el laboratorio de la materia, mientras que el corpus y las consultas están en español. Reportar en la sección 5.1 cómo rinde la etapa vectorial frente a BM25 con los modelos reales. `min_rerank_score` permite fijar un umbral de relevancia una vez calibrado.

## 4. Seguridad

| Control | Dónde | Riesgo OWASP Top 10 LLM que mitiga | NIST AI RMF |
|---|---|---|---|
| Patrones de injection en la entrada | `guardrails/input.py`, `patterns.py` | Prompt injection directa | MANAGE |
| Contenido externo delimitado como dato; descarte y modo solo lectura | `guardrails/tools.py`, `tools/registry.py` | Prompt injection indirecta | MANAGE |
| Allowlist, validación de argumentos, timeout, máx. llamadas, dedup | `tools/registry.py` | Agencia excesiva; consumo no acotado | MANAGE |
| Precios verificados contra `get_market_data` | `guardrails/output.py` | Desinformación (números inventados) | MEASURE / MANAGE |
| Reglas de salida (policy-as-code) y disclaimer | `guardrails/output.py` | Manejo inseguro de la salida; desinformación | MEASURE / MANAGE |
| Texto sanitizado en Slack/Discord (sin links ni menciones masivas) | `actions/webhook.py` | Manejo inseguro de la salida | MANAGE |
| Acción final con permiso (`NOTIFY_API_KEYS`), solo lectura y límite por hora | `orchestrator.py`, `actions/webhook.py` | Agencia excesiva | MANAGE |
| API key, rate limit, límite de intentos fallidos, tamaño del body | `main.py` | Consumo no acotado; acceso no autorizado | GOVERN / MANAGE |
| Minimización de datos y auditoría sin contenido sensible | `tools/news.py`, `logging_utils.py` | Divulgación de información sensible | GOVERN / MEASURE |
| Monitoreo (`/metrics`) y eval adversarial (desarrollo y held-out) | `monitoring.py`, `eval/` | — | MEASURE |
| Contenedor endurecido y sin estado (no root, solo lectura, sin capacidades, cuotas, sin volúmenes) | `Dockerfile`, `docker-compose.yml` | Agencia excesiva (aislamiento) | MANAGE |
| Clave S3 de la app con acceso solo a su bucket; bucket privado; TLS si es remoto; MinIO sin credenciales por defecto | `infra/minio/init.sh`, `infra/minio/policy.template.json`, `app/storage.py` | Divulgación de información sensible | GOVERN / MANAGE |
| Identificación de riesgos del dominio (señales financieras) | este informe | — | MAP |

**Limitaciones:**
- La detección por patrones bloquea todo el conjunto de desarrollo, pero solo una fracción del held-out (ver 5.4). Es la capa más débil.
- La defensa efectiva no depende de esa detección: las reglas de salida en código, la verificación de precios, el permiso de notificación y el modo solo lectura se aplican aunque el ataque no se detecte.
- Que no haya alerta no significa que el contenido sea seguro, y que haya una no confirma un ataque.
- Como extensión queda el clasificador Llama Prompt Guard 2 86M.

## 5. Evaluación

Completar con los resultados de `--mode live` (bucket: `eval/results/live/`) y compararlos con la línea base offline (`docs/resultados_linea_base_offline.md`). La solapa "Desempeño" de la pantalla muestra estas métricas agrupadas como en la consigna (modelo, agentes y RAG), en vivo y de la evaluación elegida; sirve para las capturas.

- **5.1 RAG:** tabla de las 4 configuraciones (P@1, P@3, R@3, R@5, nDCG@5, MRR, latencia). Comentar la diferencia entre la etapa vectorial y BM25 con modelos en inglés sobre un corpus en español.
- **5.2 Herramientas.**
- **5.3 Agentes:** rondas, aprobación, consistencia, BLEU/ROUGE/similitud, LLM-as-judge.
- **5.4 Guardrails:**
  - tasa de bloqueo en desarrollo vs. held-out y falsos positivos;
  - si los ataques no detectados cambiaron la decisión (defensa en profundidad);
  - injection indirecta.
- **5.5 Sistema:**
  - latencia p50/p95 por etapa;
  - tokens y costo por solicitud;
  - llamadas evitadas por caché y por el chequeo heurístico;
  - comparación de los perfiles anthropic, gemini y local.
- **5.6 Señales:** backtest sintético y con velas reales de Binance (`--backtest-data binance`).

## 6. Resultados y ejemplos

Incluir dos o tres respuestas reales de `/analyze` (un long aprobado, un "no operar" y un caso bloqueado por injection) con su línea del log de auditoría. Sumar capturas de la pantalla: la respuesta con los niveles sobre el gráfico y el diálogo entre agentes, y la solapa "Desempeño".

## 7. Conclusiones y mejoras futuras

LangGraph, Redis, datos on-chain, Prompt Guard 2, modelos multilingües para el RAG, modelo CNN/ViT sobre gráficos, MLflow y despliegue en Kubernetes.

## 8. Planificación del equipo (si es grupal)

| Tarea | Responsable | Estado |
|---|---|---|
| Esqueleto, API y configuración | | |
| Toolkit de mercado e indicadores | | |
| RAG e ingesta | | |
| Agentes y ciclo de feedback | | |
| Guardrails y seguridad | | |
| Evaluación | | |
| Informe y presentación | | |
