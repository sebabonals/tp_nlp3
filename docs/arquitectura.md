# Arquitectura

## Flujo

```mermaid
flowchart TD
    U[Usuario] -->|POST /analyze + X-API-Key| API[FastAPI<br/>auth, permisos, rate limit,<br/>intentos fallidos, tamaño de body]
    U -.->|navegador| P[Pantalla Streamlit<br/>ui/, 127.0.0.1:8501]
    P -->|GET /market, POST /analyze,<br/>GET /metrics, GET /evaluation| API
    API --> GI[Guardrail de entrada<br/>esquema, longitud, alcance BTC, injection]
    GI -->|rechazo 4xx| U
    GI --> C{Caché<br/>vela 4h vigente}
    C -->|hit| GO
    C -->|miss| A[Agente analista<br/>modelo principal]
    A <-->|tool calling| R[Registro de herramientas<br/>allowlist, args, timeout, máx. llamadas, dedup]
    R --> M[get_market_data<br/>Binance + pandas]
    R --> N[search_news<br/>Free Crypto News]
    R --> S[get_sentiment<br/>Fear & Greed]
    R --> K[search_knowledge_base<br/>BM25 + vectorial + RRF + cross-encoder]
    K -.índice y modelos.- S3[(Almacén S3<br/>MinIO / AWS)]
    N & K --> X[Control de contenido externo<br/>datos no confiables, injection → solo lectura]
    A --> H[Chequeo heurístico en código]
    H -->|falla: feedback sin LLM<br/>reglas + precios verificados| A
    H --> V[Agente verificador<br/>modelo económico]
    V -->|feedback ≤ 2 rondas, parada temprana| A
    V --> GO[Guardrail de salida<br/>policy-as-code + disclaimer]
    GO --> ACT{Acción final}
    ACT -->|aprobado, notify, clave con permiso,<br/>sin solo lectura, límite/h| W[Webhook Slack/Discord<br/>texto sanitizado]
    ACT --> U
    L[Auditoría por solicitud<br/>+ log de la app a consola] -.- API & A & V & R & GO
    L -.JSON por solicitud.-> S3
    L -.-> MET[GET /metrics<br/>monitoring.py]
```

## Estados del orquestador

`INPUT → CACHE → ANALYZE → HEURISTIC → VERIFY → (FEEDBACK → ANALYZE)* → OUTPUT → ACTION → DONE`, con salida a `NO_RECOMMENDATION` desde cualquier estado. Cada transición está en `app/orchestrator.py`; para migrar a LangGraph, cada estado pasa a ser un nodo y cada condición una arista condicional.

## Componentes

| Módulo | Responsabilidad | Interfaz reemplazable |
|---|---|---|
| `app/main.py` | API, autenticación por API key, permisos de notificación, rate limit, límite de intentos fallidos y de tamaño de body, `/market`, `/metrics` y `/evaluation` | — |
| `app/services.py` | composición de dependencias según `DATA_MODE` y `LLM_PROVIDER` | — |
| `app/monitoring.py` | agregados del log de auditoría (para `/metrics` y la eval) | — |
| `app/config.py` | `.env` (secretos) + `config.yaml` (parámetros) | — |
| `app/orchestrator.py` | máquina de estados, rondas, parada temprana, acción final | — |
| `app/cache.py` | caché en memoria con TTL hasta el cierre de la vela de 4h | `CandleCache` (→ Redis) |
| `app/llm.py` | clientes Anthropic, Gemini y OpenAI-compatible + fakes | `LLMClient` |
| `app/agents/` | analista (tool calling, reintento JSON) y verificador | prompts en `.md` |
| `app/tools/registry.py` | allowlist, validación Pydantic, timeout, límite, dedup, paralelismo | `ToolSpec` |
| `app/tools/*.py` | mercado, noticias, sentimiento, base de conocimiento | `MarketDataSource`, `NewsSource`, `SentimentSource` |
| `app/rag/` | fragmentación, ingesta, retriever con etapas activables, índice numpy persistido en S3, modelos en S3 | `Embedder`, `VectorStore`, `Reranker` |
| `app/storage.py` | almacén de objetos: S3 (MinIO, AWS u otro compatible) o memoria; nada en disco | `ObjectStore` |
| `app/guardrails/` | entrada, contenido externo, salida (policy-as-code, precios verificados) | patrones en `patterns.py` |
| `app/actions/webhook.py` | notificación Slack/Discord con límite por hora y texto sanitizado | `Notifier` |
| `app/logging_utils.py` | logging con niveles a consola + auditoría sanitizada (un JSON por solicitud en S3, en segundo plano) | `AuditLogger` |
| `ui/` | pantalla de Streamlit, cliente de la API: gráfico de velas con EMA y RSI, consultas con el diálogo entre agentes y la solapa "Desempeño" (modelo, agentes y RAG); texto externo escapado; solo en 127.0.0.1 | `ApiClient` (solo HTTP) |

## Optimización de costos y latencia

- Caché por vela de 4h: una consulta repetida dentro de la misma vela no llama al LLM.
- Modelo principal para el analista y modelo económico para el verificador.
- Chequeo heurístico en código antes del verificador (reglas y precios verificados): los errores obvios no consumen una llamada.
- `max_tokens` fijo por agente, temperatura baja y contexto limitado al top-k del reranker.
- Herramientas del mismo turno en paralelo (`asyncio.gather`) y llamadas duplicadas deduplicadas.

## Almacenamiento

El sistema no escribe datos en el disco local. Todo va al bucket S3 configurado (`STORAGE=minio`):

| Prefijo en el bucket | Contenido |
|---|---|
| `rag/index/<huella>.npz` | índice vectorial (ids + matriz); la huella cambia si cambia el modelo o la base de conocimiento |
| `models/<repo>/<revision>/` | modelos de Hugging Face (configuración, tokenizador y safetensors) |
| `audit/requests/AAAA/MM/DD/` | un JSON por solicitud |
| `eval/results/<modo>/` | resultados de cada corrida de la evaluación (`.json` y `.md`) |

Los modelos se bajan del bucket a una carpeta temporal, se cargan en RAM y la carpeta se borra (en Docker, `/tmp` es tmpfs en RAM). El servidor S3 puede ser remoto (MinIO, AWS S3) o local con el perfil `minio` de docker-compose (consola web en 127.0.0.1:9001). La clave de la app es un usuario de MinIO con una política que solo permite leer y escribir en su bucket; las credenciales de administrador solo las usa `minio-init`.
