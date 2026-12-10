# API Agentes BTC

Sistema multiagente que analiza Bitcoin (BTCUSDT, velas de 4 h) y devuelve una recomendación estructurada para una operación **long**: si conviene entrar y, en ese caso, entrada, stop loss, take profit y relación riesgo/beneficio.

Proyecto final de PLN III (CEIA, FIUBA). **Herramienta académica de apoyo a la decisión: no ejecuta órdenes ni es asesoramiento financiero.**

> El diseño, la evaluación y los resultados están en el documento técnico. Este README solo explica **cómo reproducir el sistema en tu computadora** y **qué hay en cada carpeta**.

---

## 1. Qué necesitás

| Requisito | Para qué |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Crea el entorno y descarga Python 3.11 (fijado en `.python-version`). No hace falta instalar Python aparte. |
| Internet | Binance, noticias y Fear & Greed (modo real), y la descarga de los modelos de RAG (~200 MB, una sola vez). |
| Un LLM | Una clave de Anthropic o de Gemini, **o** un modelo local con [Ollama](https://ollama.com) (sin costo). |
| Un almacén S3 (MinIO) | Guarda el índice del RAG, los modelos y la auditoría. La forma más simple de tenerlo es el MinIO del `docker-compose.yml`; por eso hace falta Docker **solo para eso**. |
| Docker (opcional) | Solo para el MinIO local. La API y la pantalla corren directo en tu computadora. |

Probado en macOS (Apple Silicon); `uv.lock` también resuelve Linux y Windows. Los comandos están escritos para bash/zsh.

Instalar uv, si no lo tenés (`uv --version` para comprobarlo):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 2. Instalación

```bash
git clone <url-del-repositorio>
cd <carpeta-del-repositorio>
uv sync
```

`uv sync` crea `.venv/` con las versiones y los hashes exactos de `uv.lock`. No hace falta activar el entorno: `uv run` lo usa solo.

---

## 3. Probarlo en 2 minutos: demo sin claves, sin red y sin Docker

Sirve para comprobar que todo funciona antes de configurar nada. Usa un LLM simulado, velas sintéticas y guarda todo en memoria.

```bash
API_KEYS=demo LLM_PROVIDER=fake DATA_MODE=offline STORAGE=memory uv run uvicorn app.main:app
```

En otra terminal:

```bash
curl -X POST localhost:8000/analyze \
  -H "X-API-Key: demo" -H "Content-Type: application/json" \
  -d '{"query": "¿Conviene abrir un long en BTC ahora?", "risk_profile": "moderado"}'
```

También podés abrir `http://127.0.0.1:8000/docs`, tocar **Authorize**, pegar `demo` y probar los endpoints desde el navegador.

Los números de esta demo no son reales (latencias y tokens simulados). Para ver el sistema funcionando de verdad, seguí con el punto 4.

---

## 4. Ejecución completa en local

### 4.1 Configurar `.env`

```bash
cp .env.example .env && chmod 600 .env
```

Completá en `.env`:

| Variable | Qué poner |
|---|---|
| `API_KEYS` | Una o más claves para consultar la API (inventalas, por ejemplo `clave1`). |
| `NOTIFY_API_KEYS` | **Dejala vacía**, salvo que vayas a usar el webhook de Slack/Discord. El ejemplo trae `clave1`. |
| `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MAIN_MODEL`, `LLM_CHEAP_MODEL` | El LLM (ver 4.2). |
| `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD` | Credenciales del MinIO local. Se generan con los dos comandos de abajo. |

Estos comandos generan las cuatro credenciales y las agregan al final de `.env`, sin mostrarlas. **Corré cada uno una sola vez**, porque si lo repetís cambian las claves:

```bash
printf '\nS3_ACCESS_KEY=app-%s\nS3_SECRET_KEY=%s\n' "$(openssl rand -hex 6)" "$(openssl rand -hex 24)" >> .env
```
```bash
printf '\nMINIO_ROOT_USER=admin-%s\nMINIO_ROOT_PASSWORD=%s\n' "$(openssl rand -hex 4)" "$(openssl rand -hex 24)" >> .env
```

Si una variable aparece dos veces en `.env`, vale la última. Los comentarios van siempre en líneas propias.

### 4.2 Elegir el LLM

| `LLM_PROVIDER` | Cuándo | Modelos |
|---|---|---|
| `openai_compatible` | **Local y sin costo** (Ollama o LM Studio) | `qwen3:8b` |
| `anthropic` | Con clave de Anthropic | `claude-sonnet-5-5` / `claude-haiku-5-5` |
| `gemini` | Con clave de Google AI Studio | Flash / Flash-Lite |
| `fake` | Demo y tests | simulado |

**Opción local con Ollama** (el modelo corre en tu máquina, ocupa unos 5 GB y un análisis tarda de medio minuto a un par de minutos):

1. Instalá [Ollama](https://ollama.com) y bajá el modelo:

   ```bash
   ollama pull qwen3:8b
   ```

2. Subí el contexto a 16 k, porque el valor por defecto es chico y el analista necesita unos 5.000 tokens. En la app de Ollama, *Context length* en 16k; sin la app:

   ```bash
   OLLAMA_CONTEXT_LENGTH=16384 ollama serve
   ```

3. En `.env`:

   ```
   LLM_PROVIDER=openai_compatible
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_MAIN_MODEL=qwen3:8b
   LLM_CHEAP_MODEL=qwen3:8b
   LLM_TIMEOUT_S=300
   LLM_EXTRA_BODY='{"reasoning_effort": "none"}'
   ```

Con LM Studio: `LLM_BASE_URL=http://localhost:1234/v1`, el nombre del modelo como lo muestra la app, contexto en 16 k y `LLM_EXTRA_BODY` vacío. Con Anthropic o Gemini alcanza con `LLM_PROVIDER`, `LLM_API_KEY` y los nombres de los modelos.

### 4.3 Levantar el almacén S3 (MinIO)

```bash
docker compose --profile minio up -d minio minio-init
```

`minio-init` crea el bucket y un usuario que solo puede leer y escribir en él. La consola web queda en `http://127.0.0.1:9001` (usuario y contraseña: `MINIO_ROOT_*`).

Si falla con `minio-credenciales didn't complete successfully`, falta alguna de las cuatro credenciales o es muy corta. El detalle:

```bash
docker compose --profile minio logs minio-credenciales
```

**Sin Docker:** podés apuntar a cualquier S3 compatible (otro MinIO, AWS S3) completando `S3_ENDPOINT`, `S3_SECURE=true`, `S3_BUCKET` y las claves en `.env`. La clave de la app tiene que poder leer y escribir en ese bucket.

### 4.4 Construir el índice del RAG

```bash
uv run python -m app.rag.ingest
```

La primera vez descarga los dos modelos de Hugging Face (~200 MB), los guarda en el bucket y sube el índice vectorial. Las siguientes veces se cargan desde el bucket.

### 4.5 Levantar la API

```bash
uv run uvicorn app.main:app
```

Al terminar de cargar, muestra `API lista (...)` y escucha en `http://127.0.0.1:8000`, solo accesible desde tu computadora. Se corta con Ctrl+C. Los cambios en `.env` o `config.yaml` se aplican al reiniciarla.

Para desarrollar: `--reload --reload-dir app`. No uses `--reload` sin `--reload-dir`, porque uvicorn vigilaría los miles de archivos de `.venv/`.

### 4.6 Levantar la pantalla (opcional)

En **otra terminal**, desde la misma carpeta:

```bash
uv run --group ui streamlit run ui/app.py
```

Abrí `http://127.0.0.1:8501`. La pantalla usa la primera clave de `API_KEYS` (o `UI_API_KEY`) y la API en `UI_API_URL` (por defecto `http://127.0.0.1:8000`). Tiene dos solapas: **Mercado y consulta** (gráfico, consulta, respuesta y diálogo entre agentes) y **Desempeño** (métricas en vivo y resultados de la evaluación).

La carpeta `.streamlit/` es necesaria: hace que la pantalla escuche solo en `127.0.0.1`. Corré siempre el comando desde la raíz del repositorio.

### 4.7 Hacer una consulta

```bash
curl -X POST localhost:8000/analyze \
  -H "X-API-Key: clave1" -H "Content-Type: application/json" \
  -d '{"query": "¿Conviene abrir un long en BTC ahora?", "risk_profile": "moderado"}'
```

| Endpoint | Para qué |
|---|---|
| `POST /analyze` | El análisis multiagente. La respuesta incluye la telemetría y el diálogo entre agentes. |
| `GET /market` | Velas con EMA 20/50 y RSI 14, y el resumen que recibe el analista. |
| `GET /metrics` | Métricas de las últimas 1.000 consultas (latencia, tokens, caché, guardrails). |
| `GET /evaluation` | Resultados de la evaluación guardados en el bucket. |
| `GET /health` | Estado del servicio. |
| `GET /docs` | Documentación interactiva, con botón **Authorize** para pegar la clave. |

Errores habituales: `401` clave inválida, `429` límite por minuto, `400` consulta bloqueada por injection, `422` fuera de alcance (no BTC), `502` Binance no responde, `503` el almacén S3 no responde.

### 4.8 Ver la auditoría

Cada consulta deja un JSON en el bucket. Se lee por consola, sin escribir en disco:

```bash
uv run python -m app.audit_dump                       # hoy (UTC)
uv run python -m app.audit_dump --date 2026-12-09 --limit 20
```

También se puede explorar en la consola de MinIO (`http://127.0.0.1:9001`), bucket `api-agentes-btc`, carpeta `audit/requests/`. La auditoría no guarda el texto de la consulta ni secretos.

---

## 5. Tests y evaluación

**Tests** (sin red ni LLM real, no dejan archivos):

```bash
uv run --group ui pytest
```

Sin `--group ui` se saltean los tests de la pantalla.

**Evaluación** en seis niveles (RAG, herramientas, agentes, guardrails, sistema y señales):

```bash
uv run python eval/run_eval.py                       # offline: LLM simulado, rápido
```
```bash
uv run python eval/run_eval.py --mode live --backtest-data binance --backtest-step 48
```

El modo `live` usa el LLM configurado en `.env` y hace unos 80–120 análisis; con un modelo local puede tardar cerca de una hora. Los resultados se suben al bucket y aparecen en la solapa **Desempeño** (la API tiene que estar levantada con tu `.env`, no con la demo). `--no-upload` evita subirlos y `--out DIR` los escribe además en una carpeta.

---

## 6. Qué hay en el repositorio

```
.
├── app/            El sistema (API, agentes, herramientas, RAG, guardrails, almacenamiento)
├── ui/             Pantalla de Streamlit
├── data/kb/        Base de conocimiento del RAG
├── eval/           Evaluación y sus datasets
├── tests/          Tests automáticos
├── docs/           Documentación complementaria
├── infra/minio/    Inicialización del MinIO local
├── .streamlit/     Configuración de la pantalla
├── config.yaml     Parámetros no secretos
├── .env.example    Plantilla de variables y secretos
├── docker-compose.yml, Dockerfile
├── pyproject.toml, uv.lock, requirements.txt, .python-version
└── pytest.ini
```

### `app/`: el sistema

| Archivo / carpeta | Qué hace |
|---|---|
| `main.py` | API FastAPI: endpoints, API keys, permisos y límites por minuto. |
| `orchestrator.py` | Orquestador: la máquina de estados que lleva cada consulta de la entrada a la acción final. |
| `agents/` | Los dos agentes con LLM: `analyst.py` (usa herramientas y propone) y `verifier.py` (revisa la propuesta). `prompts/` tiene sus instrucciones en Markdown y `base.py`, utilidades comunes. |
| `tools/` | Lo que el analista puede invocar: `market_data.py` (velas de Binance e indicadores), `news.py`, `sentiment.py` (Fear & Greed), `knowledge_base.py` (RAG). `registry.py` es el registro que valida y limita cada llamada. |
| `rag/` | Recuperación híbrida: `documents.py` (lectura y fragmentación), `retriever.py` (BM25, vectorial, fusión RRF y cross-encoder), `model_store.py` (modelos guardados en el bucket), `ingest.py` (construye el índice) y `simple_models.py` (modelos livianos para el modo offline). |
| `guardrails/` | Controles de seguridad: `input.py` (consulta), `patterns.py` (patrones de injection), `tools.py` (contenido externo) y `output.py` (reglas de salida y precios verificados). |
| `actions/webhook.py` | Acción final: aviso a Slack o Discord, solo con permiso. |
| `llm.py` | Cliente de los proveedores de LLM (Anthropic, Gemini, compatible con OpenAI/Ollama y simulado). |
| `storage.py` | Acceso al almacén S3/MinIO (o memoria). |
| `cache.py` | Caché de respuestas por vela de 4 h, en memoria. |
| `logging_utils.py` | Log de la app y registro de auditoría por consulta. |
| `monitoring.py` | Cálculo de las métricas de `GET /metrics`. |
| `audit_dump.py` | Utilidad para leer la auditoría desde la consola. |
| `config.py`, `schemas.py`, `services.py` | Lectura de `.env` y `config.yaml`, esquemas de los datos y armado de los componentes. |

### `ui/`: la pantalla

| Archivo | Qué hace |
|---|---|
| `app.py` | Punto de entrada: barra lateral y solapas. |
| `tab_market.py` | Solapa "Mercado y consulta". |
| `tab_performance.py` | Solapa "Desempeño". |
| `api_client.py` | Cliente HTTP de la API (la pantalla no accede a nada más). |
| `charts.py`, `fmt.py` | Gráficos y formato seguro de números, fechas y textos. |

### Otras carpetas

| Carpeta / archivo | Contenido |
|---|---|
| `data/kb/` | 19 documentos Markdown, cada uno con un encabezado (id, título, fuente, fecha, tipo) y un cuerpo breve. Se dividen en 22 fragmentos. |
| `eval/` | `run_eval.py` (corre la evaluación), `metrics.py` (P@k, MRR, nDCG, BLEU, ROUGE, etc.) y `datasets/` (consultas del RAG, escenarios de mercado, ataques de desarrollo y reservados, injection indirecta, consultas legítimas y selección de herramientas). |
| `tests/` | Un archivo por componente: API, caché y LLM, configuración, guardrails, herramientas, RAG, almacenamiento, orquestador y pantalla. |
| `docs/` | `arquitectura.md`, `informe_esqueleto.md`, `presentacion_guion.md` y `resultados_linea_base_offline.md`. |
| `infra/minio/` | `init.sh` crea el bucket y el usuario de la app; `policy.template.json` es su política (solo ese bucket). |
| `config.yaml` | Parámetros no secretos: RAG, herramientas, rondas de los agentes, reglas de salida y prefijos del bucket. |
| `.env.example` | Plantilla del `.env`, que contiene los secretos y no se versiona. |
| `docker-compose.yml`, `Dockerfile` | Contenedores: la API y el MinIO local. Opcionales. |
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependencias con versiones y hashes exactos, y Python 3.11. `requirements.txt` es una exportación para quien no use uv. |

---

## 7. Qué se guarda y dónde

El sistema **no escribe datos en tu disco**. Todo va al bucket S3:

| Prefijo | Contenido |
|---|---|
| `rag/index/` | Índice vectorial; se recalcula solo si cambia el modelo o la base de conocimiento. |
| `models/` | Modelos de Hugging Face, descargados una sola vez. |
| `audit/requests/AAAA/MM/DD/` | Un JSON por consulta. |
| `eval/results/` | Resultados de cada corrida de la evaluación. |

Fuera del bucket quedan `.venv/` (el entorno) y, si usás Ollama, el modelo en `~/.ollama`.

Para limpiar:

```bash
rm -rf .venv                                        # el entorno
uv cache prune                                      # la caché de descargas de uv
docker compose --profile minio down -v              # el MinIO local y sus datos
ollama rm qwen3:8b                                  # el modelo local
```

---

## 8. Solución de problemas

| Síntoma | Causa y solución |
|---|---|
| `API_KEYS está vacío` en el log | Falta `API_KEYS` en `.env`: todas las consultas dan 401. |
| La API no arranca y menciona el almacén | MinIO no está corriendo o las credenciales no coinciden con las de `.env` (punto 4.3). |
| `no hay resultados de evaluación` (404) | Todavía no corriste `eval/run_eval.py` con `STORAGE=minio`. |
| Las respuestas del modelo local fallan o salen vacías | Revisá que el contexto de Ollama esté en 16 k y que `LLM_EXTRA_BODY` sea `{"reasoning_effort": "none"}`. |
| La pantalla no arranca | Corré `streamlit` desde la raíz del repositorio y comprobá que exista `.streamlit/config.toml`. |
| Binance o las noticias no responden | La consulta termina con el error correspondiente (502). Para trabajar sin red, usá `DATA_MODE=offline`. |
| Quiero usar la API desde Docker | `docker compose --profile minio up --build` levanta la API y el MinIO; la API queda en `127.0.0.1:8000`. Para un Ollama del host, usá `host.docker.internal` en `LLM_BASE_URL`. |

---

## 9. Seguridad al correrlo en tu máquina

- La API y la pantalla escuchan solo en `127.0.0.1`. No uses `--host 0.0.0.0`.
- `.env` tiene tus claves: `chmod 600 .env` y no lo subas (está en `.gitignore`).
- Usá una clave de LLM exclusiva y con límite de gasto.
- La app usa un usuario de MinIO limitado a su bucket; las credenciales de administrador solo sirven para la consola web.
- La imagen de MinIO (`coollabsio/minio`, versión 2025-10-15) es la reconstrucción de un proyecto archivado, sin parches futuros: usala solo en local.
