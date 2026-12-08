# API Agentes BTC

Sistema multiagente que analiza Bitcoin (BTCUSDT, velas de 4h) y devuelve una recomendación estructurada para una operación **long**: si conviene entrar, entrada, stop loss, take profit y relación riesgo/beneficio.

Proyecto final de PLN III (CEIA, FIUBA). **Herramienta académica de apoyo a la decisión: no ejecuta órdenes ni es asesoramiento financiero.** Toda respuesta incluye un disclaimer.

## Arquitectura

```
Usuario → API FastAPI (API key, permisos, rate limit) → Guardrail de entrada → Orquestador (máquina de estados)
  → Caché por vela de 4h
  → Agente analista ⇄ Registro de herramientas (allowlist, validación, timeout, dedup) ⇄ Toolkit
       get_market_data · search_news · get_sentiment · search_knowledge_base (RAG híbrido)
  → Chequeo heurístico en código (reglas + precios verificados)
  → Agente verificador (máx. 2 rondas de corrección, parada temprana)
  → Guardrail de salida (policy-as-code) + disclaimer
  → Acción final: webhook Slack/Discord (solo con permiso, sin modo solo lectura, texto sanitizado)
Transversal: auditoría por solicitud en S3, log de la app a consola y GET /metrics (monitoreo)
Pantalla de Streamlit (opcional): un cliente más de la API (GET /market, POST /analyze, GET /metrics, GET /evaluation)
```

Principio rector: **el LLM propone y el host controla.**
- Los números (RSI, EMA, MACD, ATR, niveles de stop y objetivo, R/R) se calculan en código sobre la última vela cerrada.
- El LLM solo elige entre esos valores y explica. Si propone un precio que no salió de `get_market_data`, el guardrail lo rechaza.

Detalle de cada componente en [`docs/arquitectura.md`](docs/arquitectura.md). Las reglas de diseño están en [`CLAUDE.md`](CLAUDE.md).

## Almacenamiento: nada en disco

El sistema no escribe datos en tu computadora. Todo lo que genera va a un bucket S3:

| Prefijo en el bucket | Contenido |
|---|---|
| `rag/index/<huella>.npz` | índice vectorial; se recalcula solo si cambia el modelo o la base de conocimiento |
| `models/<repo>/<revision>/` | modelos de Hugging Face; se descargan de Hugging Face una sola vez |
| `audit/requests/AAAA/MM/DD/` | un JSON por solicitud (auditoría) |
| `eval/results/<modo>/` | resultados de cada corrida de la evaluación |

- **Modelos:** se bajan del bucket a una carpeta temporal, se cargan en RAM y la carpeta se borra; no queda caché de Hugging Face. En Docker, `/tmp` es tmpfs (RAM).
- **Log de la app:** va a consola; un archivo rotativo es opcional (`logging.app_log` en `config.yaml`).
- **Servidor S3:** cualquier servicio compatible. Dos opciones:
  - **Remoto** (un MinIO en un NAS o servidor, o AWS S3): configurás `S3_ENDPOINT` con TLS en `.env`. Así los datos no ocupan tu disco.
  - **Local con MinIO** (perfil `minio` de docker compose), con consola web en `http://127.0.0.1:9001`. Los datos quedan en un único volumen de Docker que se borra con un comando. MinIO dejó de publicar imágenes de su edición comunitaria, así que se usa la reconstrucción de Coolify (`coollabsio/minio`, último release 2025-10-15); ver "Confianza en la imagen de MinIO".
- **Seguridad:** la app usa un usuario de MinIO que solo puede leer y escribir en su bucket. No puede crear buckets, tocar otros ni administrar el servidor; lo crea `minio-init`. Las credenciales de administrador (`MINIO_ROOT_*`) no las usa la app.

## Instalación (con uv)

> **Antes de empezar: carpeta y archivos ocultos.**
> - Todos los comandos se corren **dentro de la carpeta `api-agentes-btc/`** que crea el zip.
> - El proyecto tiene cuatro archivos ocultos imprescindibles (`.env.example`, `.gitignore`, `.dockerignore` y `.python-version`) y una carpeta oculta, `.streamlit/`. El Finder de macOS no los muestra y no los copia si arrastrás el contenido de la carpeta (Cmd + Shift + punto los hace visibles).
> - Comprobá que estén con `ls -la`. Si faltan, recuperalos del zip (ajustá la ruta):
>
>   ```bash
>   unzip -j ~/Downloads/api-agentes-btc.zip 'api-agentes-btc/.env.example' 'api-agentes-btc/.gitignore' 'api-agentes-btc/.dockerignore' 'api-agentes-btc/.python-version' -d .
>   ```
>   ```bash
>   mkdir -p .streamlit && unzip -p ~/Downloads/api-agentes-btc.zip 'api-agentes-btc/.streamlit/config.toml' > .streamlit/config.toml
>   ```
>
> - Si falta alguno, pasa esto:
>   - sin `.gitignore`, `git add .` subiría tu `.env` con las claves;
>   - sin `.dockerignore`, el `.env` entraría a la imagen de Docker;
>   - sin `.python-version`, uv no fija Python 3.11;
>   - sin `.streamlit/`, la pantalla no arranca, porque Streamlit escucharía en toda la red.

El entorno se gestiona con [uv](https://docs.astral.sh/uv/). `pyproject.toml` declara las dependencias y `uv.lock` fija versiones y hashes exactos para macOS, Linux y Windows. Son 95 paquetes en total. La API y los tests usan unos 65 en macOS (los 15 de CUDA son solo de Linux x86). La pantalla de Streamlit agrega 13 más (grupo `ui`), que se instalan solo si la usás.

1. Instalar uv, si no está instalado (`uv --version` para comprobarlo):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Crear el entorno. uv descarga Python 3.11 (fijado en `.python-version`) y crea `.venv/`:

   ```bash
   uv sync
   ```

3. Configurar `.env`:

   ```bash
   cp .env.example .env && chmod 600 .env
   ```

   Para el S3 local con MinIO hay **cuatro variables obligatorias**: `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `MINIO_ROOT_USER` y `MINIO_ROOT_PASSWORD`. Estos dos comandos las generan y las agregan al final de `.env`, sin mostrarlas en pantalla:

   ```bash
   printf '\nS3_ACCESS_KEY=app-%s\nS3_SECRET_KEY=%s\n' "$(openssl rand -hex 6)" "$(openssl rand -hex 24)" >> .env
   ```
   ```bash
   printf '\nMINIO_ROOT_USER=admin-%s\nMINIO_ROOT_PASSWORD=%s\n' "$(openssl rand -hex 4)" "$(openssl rand -hex 24)" >> .env
   ```

   Las líneas vacías que vienen de `.env.example` quedan sin efecto, porque si una variable aparece dos veces vale la última. Corré cada comando una sola vez: si lo repetís, cambian las claves.

4. Levantar el S3 local (si no usás uno remoto). `minio-init` crea el bucket y el usuario de la app:

   ```bash
   docker compose --profile minio up -d minio minio-init
   ```

5. Construir el índice. La primera vez descarga los modelos de Hugging Face (~200 MB) y los guarda en el bucket:

   ```bash
   uv run python -m app.rag.ingest
   ```

No hace falta activar el entorno: `uv run` usa `.venv/` automáticamente. En Apple Silicon el torch de PyPI trae soporte MPS: los embeddings y el cross-encoder usan `mps` automáticamente y, si no está disponible, CPU.

## Docker (recomendado por la materia)

Sigue las recomendaciones de la Clase IV y del ejemplo `Teoria3/Codigo/dockerfile.uv`:
- imagen `slim` y build multi-stage;
- uv con `uv sync --frozen`, que instala exactamente el `uv.lock` y **verifica los hashes**;
- la idea de la Clase V de ejecutar en contenedores mínimos, aislados y con cuotas.

El contenedor de la API **no tiene estado ni volúmenes**.

```bash
docker compose --profile minio up --build         # API + S3 local (MinIO)
```
```bash
docker compose up --build                         # API contra un S3/MinIO remoto (.env)
```

La API queda en `http://127.0.0.1:8000`. Otros comandos:

```bash
docker compose --profile demo up --build demo     # demo sin claves ni S3 (puerto 8001)
```
```bash
docker compose run --rm api python -m app.rag.ingest   # reconstruir el índice
```
```bash
docker compose run --rm api python -m app.audit_dump   # ver la auditoría de hoy
```

**Seguridad del contenedor** (`docker-compose.yml`):

| Medida | Efecto |
|---|---|
| Usuario `app` (uid 1000), no root | el proceso no tiene privilegios dentro del contenedor |
| `read_only: true` + `tmpfs: /tmp` | nada se puede escribir salvo `/tmp` en RAM; sin volúmenes |
| `cap_drop: ALL` + `no-new-privileges` | sin capacidades de Linux ni escalada de privilegios (también en minio y minio-init) |
| `mem_limit`, `cpus`, `pids_limit` | cuotas de recursos |
| Puertos en `127.0.0.1` | la API (8000), el S3 local (9000) y la consola de MinIO (9001) no quedan expuestos a la red |
| MinIO sin credenciales por defecto | `minio-credenciales` (sin red ni privilegios) verifica las cuatro credenciales antes de arrancar; si falta alguna, MinIO no arranca en lugar de usar `minioadmin` |
| Sin carpetas del host montadas | el contenedor de la API no ve tus archivos |
| `.dockerignore` | `.env`, tests, eval, docs e infra no entran a la imagen; las claves llegan por `env_file` |
| Imagen de MinIO fijada por tag y digest | se descarga exactamente la imagen revisada (ver abajo) |
| Telemetría apagada | `HF_HUB_DISABLE_TELEMETRY`, `DO_NOT_TRACK` |

**Confianza en la imagen de MinIO.** Las imágenes oficiales (`minio/minio`) ya no existen. MinIO dejó de publicar imágenes y binarios de su edición comunitaria en 2025, archivó el proyecto y borró sus imágenes de Docker Hub en 2026.
- **Qué imagen se usa:** `coollabsio/minio`, la reconstrucción que publica el equipo de Coolify a partir del código de los releases. Replica el Dockerfile oficial: base UBI9-micro, `minio` y `mc`.
- **Qué versión:** `RELEASE.2025-10-15T17-29-55Z`, el último release. Corrige **CVE-2025-62506** (escalada de privilegios, severidad alta); las versiones anteriores son vulnerables, incluida la 2025-04-22 que aparece en muchos ejemplos.
- **Cómo está fijada:** por tag y digest (`@sha256:69b55a1c…`).
- **Límite importante:** el proyecto está archivado y no va a recibir más parches. Por eso conviene usarlo solo en local o en una red privada. Para algo expuesto o duradero conviene un servicio S3 mantenido (AWS S3, o Garage, que es compatible).
- **Si la imagen se viera comprometida:** el compose limita el daño. Los contenedores tienen sistema de archivos de solo lectura y no tienen capacidades de Linux, los puertos solo escuchan en 127.0.0.1 y la clave de la app solo accede a su bucket.

**Problemas frecuentes con MinIO**
- `service "minio-credenciales" didn't complete successfully: exit 1`: falta o es corta alguna de las cuatro credenciales en `.env`. El detalle lo da:

  ```bash
  docker compose --profile minio logs minio-credenciales
  ```

  Generalas con los comandos del paso 3 de la instalación y volvé a correr `docker compose --profile minio up -d minio minio-init`. Si ya las habías puesto, revisá dos cosas:
  - `docker compose` lee el `.env` de la carpeta de `docker-compose.yml`;
  - si una variable aparece dos veces, vale la última línea: una `MINIO_ROOT_USER=` vacía más abajo pisa la tuya.
- `container api-agentes-btc-minio-1 is unhealthy`: mirá la causa con `docker compose --profile minio logs minio`. Con versiones anteriores de este compose, aparecía así cuando faltaban las credenciales.
- Si tu `.env` es de cuando el proyecto usaba Garage: agregá `MINIO_ROOT_USER` y `MINIO_ROOT_PASSWORD`, y cambiá a `S3_ENDPOINT=localhost:9000` y `S3_ENDPOINT_DOCKER=minio:9000` (Garage usaba el puerto 3900). Las `S3_ACCESS_KEY`/`S3_SECRET_KEY` que ya tenías sirven. Las líneas `GARAGE_*` sobran y `S3_REGION` conviene dejarla en `us-east-1`.
- Si llegaste a levantar Garage, borrá lo que dejó: los contenedores con `docker compose --profile minio down --remove-orphans`, el volumen con `docker volume rm api-agentes-btc_garage-data` y la imagen con `docker image rm $(docker image ls -q dxflrs/garage)`.
- Las versiones anteriores de este compose dejaban volúmenes anónimos vacíos (nombres de 64 caracteres hexadecimales). Se borran con `docker volume prune`, que solo quita volúmenes anónimos que ningún contenedor usa (no toca `minio-data`) y pide confirmación.

Notas:
- Docker en Mac no tiene acceso a MPS: dentro del contenedor los modelos corren en CPU. Para desarrollar con MPS, usá uv directamente.
- Docker en Apple Silicon construye para arm64, donde el torch de PyPI ya es solo CPU. En hosts x86_64 la imagen trae CUDA (varios GB). Para evitarlo: `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu`.
- Para usar Ollama o LM Studio del host, cambiá `localhost` por `host.docker.internal` en `LLM_BASE_URL`, por ejemplo `http://host.docker.internal:11434/v1` (ver "Modelos abiertos y sin costo").
- En `.env` los comentarios van en líneas propias: `docker compose` no quita un comentario al final de un valor.

## Uso

Con MinIO corriendo (paso 4 de la instalación):

```bash
uv run uvicorn app.main:app
```

Al arrancar, la API lee `.env` y `config.yaml`, verifica el bucket y carga el índice y los dos modelos desde MinIO a la RAM. Cuando termina muestra `API lista (...)` y queda escuchando en `http://127.0.0.1:8000`, que solo es accesible desde tu computadora. Se corta con Ctrl+C. Los cambios en `.env` o `config.yaml` se aplican la próxima vez que la levantes.

Hay tres formas de usarla:
- **La pantalla de Streamlit**, con el gráfico, las consultas y las métricas: ver "Pantalla (Streamlit)".
- **La documentación interactiva** en `http://127.0.0.1:8000/docs`. Tocá **Authorize**, pegá una de las claves de `API_KEYS` y después usá *Try it out* en cada endpoint.
- **curl**, como en los ejemplos de abajo.

Para desarrollar, `--reload --reload-dir app` reinicia el servidor cada vez que guardás un `.py` de `app/`. No uses `--reload` sin `--reload-dir`: uvicorn revisaría también los ~12.500 archivos `.py` de `.venv/` cuatro veces por segundo, lo que en una prueba ocupó cerca del 70% de un núcleo.

```bash
curl -X POST localhost:8000/analyze \
  -H "X-API-Key: clave1" -H "Content-Type: application/json" \
  -d '{"query": "¿Conviene abrir un long en BTC ahora?", "risk_profile": "moderado", "notify": false}'
```

Respuesta (resumida):

```json
{
  "status": "approved",
  "recommendation": {"decision": "long", "entry": 64250.1, "stop_loss": 62980.4, "take_profit": 66789.5,
                     "risk_reward": 2.0, "confidence": "media", "rationale": "...",
                     "sources": ["tool:get_market_data", "atr_stops::0"]},
  "sources": [{"id": "tool:get_market_data", "kind": "tool", "label": "Binance (datos públicos de mercado): BTCUSDT 4h, vela ..."},
              {"id": "atr_stops::0", "kind": "kb", "label": "[Wilder, J. W. (1978); Kaufman, P. (2013)..., 2013-01-01]"}],
  "rounds": 1, "cached": false, "read_only": false, "notified": false,
  "disclaimer": "Aviso: este análisis es generado automáticamente..."
}
```

La respuesta trae además `request_id`, `message` y `telemetry`. `telemetry` tiene las métricas de esa solicitud (tiempo total y por etapa, llamadas al LLM con sus tokens, herramientas, fragmentos recuperados y citados) y el diálogo entre agentes. Es lo que muestra la pantalla.

Monitoreo: agregados de las últimas 1000 solicitudes, en memoria (se reinician con la API). Incluye:
- estados y latencia p50/p95, total y por etapa;
- tokens, llamadas y velocidad de cada agente;
- aprobaciones y rondas de los agentes, y redundancia evitada;
- uso del RAG: tiempo de recuperación y cobertura de contexto;
- caché, guardrails por regla, almacén y subidas de auditoría fallidas.

Lo que todavía no se puede calcular (por ejemplo, la latencia antes de la primera consulta) vuelve como `null`, no como 0.

```bash
curl -H "X-API-Key: clave1" localhost:8000/metrics
```

Velas para graficar (entre 100 y 1000, con EMA 20/50 y RSI 14) y el resumen de la última vela cerrada que recibe el analista:

```bash
curl -H "X-API-Key: clave1" "localhost:8000/market?limit=200"
```

Resultados de la evaluación guardados en el bucket. Por defecto devuelve la última corrida live; `?key=` elige otra de la lista `runs`. Si todavía no se corrió `eval/run_eval.py`, responde 404:

```bash
curl -H "X-API-Key: clave1" localhost:8000/evaluation
```

Las lecturas (`/market`, `/metrics` y `/evaluation`) no llaman al LLM y tienen su propio límite por clave: `READ_RATE_LIMIT_PER_MINUTE`, 60 por defecto.

Auditoría guardada en el bucket, por consola y sin escribir en disco:

```bash
uv run python -m app.audit_dump --date 2026-11-29
```

Códigos de error:
- `401`: sin API key válida.
- `429`: límite por minuto, o demasiados intentos con clave inválida desde la misma IP.
- `400`: injection en la consulta.
- `413`: consulta o cuerpo demasiado largos.
- `422`: fuera de alcance (no BTC) o esquema inválido.
- `404`: `/evaluation` sin corridas guardadas.
- `502`: no se pudieron obtener las velas de Binance.
- `503`: no responde el almacén S3.

### Control de acceso

- `API_KEYS`: claves que pueden consultar.
- `NOTIFY_API_KEYS`: subconjunto que además puede disparar el webhook con `"notify": true`. Vacío significa que ninguna puede, y es el valor por defecto. Si una clave sin permiso pide notificar, no se envía nada, se informa en `message` y queda registrado como guardrail `accion_final/sin_permiso`.

### Demo sin red, claves ni S3

```bash
API_KEYS=demo LLM_PROVIDER=fake DATA_MODE=offline STORAGE=memory uv run uvicorn app.main:app
```

`LLM_PROVIDER=fake` usa un LLM simulado y determinista. `DATA_MODE=offline` usa velas sintéticas, noticias y sentimiento fijos, y modelos livianos. `STORAGE=memory` no persiste nada.

### Perfiles de LLM

| `LLM_PROVIDER` | Uso | Analista / verificador |
|---|---|---|
| `anthropic` | corridas de evaluación | `claude-sonnet-5-5` / `claude-haiku-5-5` |
| `gemini` | desarrollo sin costo (free tier de AI Studio) | Flash / Flash-Lite (IDs vigentes en AI Studio) |
| `openai_compatible` | modelos abiertos locales y sin costo (Ollama, LM Studio) | `qwen3:8b` / `qwen3:8b` (ver abajo) |
| `fake` | tests, demo y evaluación offline | simulado |

Todos se acceden a través de `app/llm.py` con httpx; los agentes no dependen de ningún SDK. Los errores de red, los timeouts y las respuestas inválidas del proveedor se reintentan y, si persisten, terminan en "sin recomendación" en lugar de un error 500.

### Modelos abiertos y sin costo (Ollama)

El modelo corre en tu computadora: no se paga por uso y las consultas no salen de tu máquina. A cambio:
- ocupa disco (unos 5 GB un modelo de 8B, en `~/.ollama`);
- es más lento: un análisis tarda del orden de medio minuto a un par de minutos, según el modelo y la máquina.

1. Instalá [Ollama](https://ollama.com), con la app o con `brew install ollama`. El servidor escucha solo en `127.0.0.1:11434`; no lo expongas con `OLLAMA_HOST=0.0.0.0`.
2. Subí el contexto a 16k. El contexto por defecto de Ollama suele ser chico (4096 tokens), el analista necesita unos 5000 (hasta ~8000 con rondas de corrección) y lo que no entra se recorta del prompt.
   - Con la app: en su configuración, *Context length* en 16k.
   - Sin la app (no las uses juntas, compiten por el puerto):

     ```bash
     OLLAMA_CONTEXT_LENGTH=16384 ollama serve
     ```
3. Bajá el modelo:

   ```bash
   ollama pull qwen3:8b
   ```
4. Configurá `.env`:

   ```
   LLM_PROVIDER=openai_compatible
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_MAIN_MODEL=qwen3:8b
   LLM_CHEAP_MODEL=qwen3:8b
   LLM_TIMEOUT_S=300
   LLM_EXTRA_BODY='{"reasoning_effort": "none"}'
   ```

Notas:
- **Mismo modelo en los dos roles:** así hay uno solo en memoria.
- **`LLM_EXTRA_BODY`:** se agrega al cuerpo de cada pedido.
  - `{"reasoning_effort": "none"}` le pide al modelo que no razone antes de responder. Ese razonamiento hace mucho más lenta cada respuesta y cuenta para el límite de tokens, así que puede dejar la respuesta vacía.
  - En el endpoint `/v1` de Ollama, `{"think": false}` no tiene efecto.
  - Si el modelo razona igual, la API descarta ese texto y lo avisa una vez en el log.
- **Otra opción con 16 GB:** `qwen3.5:9b`, más nuevo pero algo más lento. Si `qwen3:8b` falla seguido con el JSON, probalo.
- **Con más memoria (24 GB o más):**
  - `qwen3:14b` (~9 GB);
  - `gpt-oss:20b` (~14 GB). Su razonamiento no se apaga, solo se reduce con `LLM_EXTRA_BODY='{"reasoning_effort": "low"}'`.
- **LM Studio:**
  - `LLM_BASE_URL=http://localhost:1234/v1`;
  - el nombre del modelo tal como lo muestra LM Studio;
  - contexto en 16k al cargarlo;
  - `LLM_EXTRA_BODY` vacío.
- **Desde Docker:** `LLM_BASE_URL=http://host.docker.internal:11434/v1`.
- **Calidad:** los modelos chicos fallan más con las herramientas y el JSON. El sistema lo tolera (reintenta el JSON y, si no puede, responde "sin recomendación"), pero las métricas de la eval live van a ser peores que con Claude. Esa comparación de perfiles va en la sección 5.5 del informe.
- **Eval live:** hace unos 120 análisis. Con un modelo local conviene `--backtest-step 48`, que baja el backtest de ~60 análisis a ~16 (unos 77 en total; con `qwen3:8b` en una Mac, del orden de 45 minutos). En la Mac, `caffeinate -i` delante del comando evita que se suspenda mientras corre. Los resultados se guardan al final, y el backtest con `--backtest-data binance` necesita internet en ese momento.
- **Borrar el modelo:**

  ```bash
  ollama rm qwen3:8b
  ```

### Fuentes de datos

| Herramienta | Fuente | Notas |
|---|---|---|
| `get_market_data` | Binance `data-api.binance.vision` | endpoint oficial solo para datos públicos de mercado; sin cuenta ni claves |
| `search_news` | Free Crypto News API (cryptocurrency.cv) | `/api/search?q=` con fallback a `/api/news?limit=` filtrado por BTC; caché de 10 min; la API hosteada es de uso gratuito y el código del proyecto es "source-available" |
| `get_sentiment` | Fear & Greed Index (alternative.me) | diario |
| `search_knowledge_base` | `data/kb/` (19 documentos, 22 fragmentos) | índice vectorial en el bucket |

## Pantalla (Streamlit)

Una pantalla para ver el gráfico de BTC, consultar a los agentes y seguir cómo está funcionando la herramienta. Es un cliente más de la API: todo pasa por sus endpoints, con la misma API key, los mismos límites y los mismos guardrails. No lee el bucket ni llama al LLM por su cuenta.

1. Levantá la API en una terminal (ver "Uso"):

   ```bash
   uv run uvicorn app.main:app
   ```

2. En otra terminal, desde la carpeta del proyecto:

   ```bash
   uv run --group ui streamlit run ui/app.py
   ```

3. Abrí `http://127.0.0.1:8501`.

La primera vez, `--group ui` instala Streamlit en `.venv/`. Streamlit no forma parte de la imagen de Docker de la API.

La pantalla busca la API en `UI_API_URL` (por defecto `http://127.0.0.1:8000`) y consulta con la clave de `UI_API_KEY`. Si `UI_API_KEY` está vacía, usa la primera de `API_KEYS`. Las dos se leen del mismo `.env` y se pueden cambiar en la barra lateral.

Para probarla sin claves ni S3, con la demo:

```bash
API_KEYS=demo LLM_PROVIDER=fake DATA_MODE=offline STORAGE=memory uv run uvicorn app.main:app
```
```bash
UI_API_KEY=demo uv run --group ui streamlit run ui/app.py
```

Con la API en Docker funciona igual, porque el puerto 8000 está publicado en 127.0.0.1. Para la demo de Docker (puerto 8001):

```bash
UI_API_URL=http://127.0.0.1:8001 UI_API_KEY=demo uv run --group ui streamlit run ui/app.py
```

### Solapa "Mercado y consulta"

- **Barra lateral:** estado de la API, proveedor y modelos del LLM, origen de los datos (Binance o sintéticos) y un botón para actualizar.
- **Indicadores de la última vela cerrada:** precio, RSI 14 con su zona, tendencia (EMA 20 contra EMA 50), ATR 14 y volumen relativo.
- **Gráfico:** velas de 4 h (100, 200 o 500) con EMA 20 y EMA 50, y el RSI 14 debajo con las zonas de 30 y 70. Al pasar el mouse muestra los valores de cada vela. Los mismos datos están en una tabla.
- **Consulta:** cuadro de texto, perfil de riesgo y la opción de notificar al webhook. La notificación solo sale si la clave tiene permiso.
- **Respuesta:**
  - la decisión;
  - si es un long: entrada, stop, objetivo, R/R y confianza, con los niveles dibujados sobre el gráfico;
  - el razonamiento del analista, las fuentes citadas y el disclaimer;
  - un aviso si vino de la caché o si corrió en modo solo lectura;
  - si un guardrail bloquea la consulta, el motivo.
- **Diálogo entre agentes:** cada paso, ronda por ronda: la propuesta del analista, el chequeo en código, el veredicto del verificador, las reglas de salida y los pedidos de corrección.
- **Métricas de esta consulta:**
  - tiempo total, tokens y llamadas al LLM (agente, modelo, tokens y tiempo de cada una);
  - contexto útil: fragmentos citados, de los recuperados;
  - herramientas duplicadas evitadas;
  - tiempo por etapa y por herramienta.
- **Consultas de esta sesión:** las últimas 20, solo en memoria.

### Solapa "Desempeño"

Tres bloques, uno por cada punto de la consigna: modelo, agentes y RAG. Cada uno tiene dos fuentes:
- **En vivo** (`GET /metrics`): las últimas consultas que atendió esta API. Se actualiza después de cada consulta.
- **Evaluación** (`GET /evaluation`): una corrida de `eval/run_eval.py` guardada en el bucket, que se elige en un selector. Cubre lo que en vivo no se puede medir porque hace falta una respuesta correcta conocida, como BLEU, ROUGE, recall y precisión@k.

| Consigna | En vivo | Evaluación |
|---|---|---|
| **Modelo:** tiempo de respuesta | latencia p50 (sin caché) y p95; tiempo medio y p95 de cada agente | latencia p50 y p95 |
| **Modelo:** consumo de tokens | tokens y llamadas al LLM por consulta; tokens de entrada, de salida y por segundo de cada agente | tokens, llamadas y US$ por consulta |
| **Modelo:** precisión semántica | no aplica | BLEU, ROUGE-L, similitud semántica y juez LLM (este último solo en corridas live) |
| **Agentes:** coherencia de decisiones | propuestas que pasan el chequeo en código y que aprueba el verificador | misma entrada repetida, acierto contra una regla técnica, cumplimiento de reglas y fidelidad de fuentes |
| **Agentes:** calidad del diálogo | aprobadas en la 1.ª ronda o al corregir, correcciones resueltas, sin recomendación, rondas y paradas tempranas | las mismas medidas sobre los escenarios etiquetados |
| **Agentes:** redundancia evitada | llamadas al verificador ahorradas por el chequeo, herramientas duplicadas, llamadas al LLM evitadas por la caché y aciertos de caché | las mismas medidas, sobre todas las consultas de la corrida |
| **Agentes:** latencia | gráfico de latencia por etapa | gráfico de latencia por etapa |
| **RAG:** recall y precisión@k | no aplica | Recall@5, Precisión@3 y MRR de la configuración de producción, y la tabla de las cuatro configuraciones (P@1, P@3, R@3, R@5, nDCG@5, MRR) |
| **RAG:** tiempo de recuperación | promedio y p95 por búsqueda | promedio por consulta |
| **RAG:** cobertura de contexto útil | fragmentos citados de los recuperados en las recomendaciones aprobadas, consultas que usaron la base y fragmentos por consulta | cobertura en la evaluación de agentes |

Al final, un desplegable agrega guardrails, herramientas y señales:
- guardrails activados en vivo;
- tasas de bloqueo en desarrollo y held-out, falsos positivos e inyección indirecta;
- selección de herramientas;
- backtest de señales.

Cada número tiene una ayuda, junto al título, que explica qué mide. Notas:
- **LLM simulado:** con `LLM_PROVIDER=fake`, la latencia y los tokens por segundo no son realistas. Para cifras reales, usá Ollama o una API y corré la evaluación con `--mode live`.
- **Ventana en vivo:** las métricas en vivo se reinician al reiniciar la API.
- **Sin evaluaciones:** con `STORAGE=memory` no hay evaluaciones guardadas, y la parte "Evaluación" muestra cómo generarlas.

### Seguridad de la pantalla

- Escucha solo en `127.0.0.1:8501` y no manda telemetría de uso (`.streamlit/config.toml`). Si esa configuración falta, o si `streamlit` se corre desde otra carpeta, la pantalla no arranca: Streamlit escucharía en toda la red y cualquiera podría usar la API con la clave que la pantalla completa sola.
- El texto que viene de afuera se muestra literal: la respuesta del LLM, las fuentes y los mensajes de error. Un enlace o una imagen remota en la respuesta del modelo no se vuelve clicable ni se carga. No se usa HTML propio (`unsafe_allow_html`).
- La API key va en un campo de contraseña y solo se envía a la URL de la API.
- No escribe en disco. El historial y las cachés viven en memoria: 15 s las métricas, 1 min las velas y 5 min las evaluaciones.

## Configuración

- `.env`: secretos, permisos, proveedor de LLM y almacén S3 (ver `.env.example`). No se versiona.
- `config.yaml`: parámetros no secretos. Incluye:
  - RAG: fragmentos de 200 tokens con solapamiento de 60, `top_retrieve` 30, `top_final` 4, `per_doc_cap` 2, RRF k=60, `min_rerank_score` opcional, prefijos del bucket, revisiones de los modelos;
  - límites de herramientas y rondas de los agentes;
  - reglas de salida (policy-as-code), incluida `require_grounded_prices`.

**Limitación conocida de los modelos del RAG.** `all-MiniLM-L6-v2` y `ms-marco-MiniLM-L-6-v2` están entrenados en inglés, como en el laboratorio de la materia, pero la base de conocimiento y las consultas están en español. Se mantienen por decisión del proyecto. La eval live muestra cuánto aporta la etapa vectorial frente a BM25.

## Tests

```bash
uv run --group ui pytest
```

214 tests, sin red ni LLM real y sin dejar archivos (`-p no:cacheprovider`). Sin el grupo `ui` (por ejemplo, después de un `uv sync`) Streamlit no está instalado: `uv run pytest` saltea los 16 tests de la pantalla completa y pasan los otros 198. Cubren:
- **API y acceso:**
  - permisos, intentos fallidos, tamaño de body y límite de lecturas;
  - `/metrics`, incluido `null` cuando no hay datos;
  - `/market`, `/evaluation` y el botón Authorize de `/docs`;
  - la telemetría y el diálogo entre agentes de cada respuesta;
  - el webhook (sanitización) y la memoria acotada.
- **Datos de mercado:** indicadores y exclusión de la vela abierta.
- **RAG:** chunking, las cuatro configuraciones del retriever y el umbral de relevancia.
- **Almacenamiento:**
  - el almacén S3 con un cliente simulado, incluido NoSuchKey y sin claves en los errores;
  - el índice que se carga sin recalcular y cuya huella cambia si cambia la base de conocimiento;
  - los modelos en el bucket (se descargan una vez y no pueden escribir fuera de la carpeta temporal);
  - la auditoría en segundo plano con fallas.
- **Herramientas:** el registro (allowlist, timeout, dedup, límite de llamadas, paralelismo) y la API de noticias.
- **Guardrails:** falsos positivos corregidos, patrones de documentos, precios verificados y fuzzing.
- **Agentes:** los tres clientes LLM (reintentos, `tool_choice`, mensajes vacíos) y el ciclo analista-verificador.
- **Modelos locales:** un análisis completo contra un servidor simulado al estilo de Ollama. Ese servidor ignora `tool_choice` y razona antes de responder salvo que se le pida `reasoning_effort: "none"`; el razonamiento llega en el campo `reasoning` o con `<think>` en el texto. También `LLM_EXTRA_BODY` y `LLM_TIMEOUT_S`.
- **Pantalla** (`test_ui_units.py` sin Streamlit, `test_ui_app.py` con Streamlit):
  - el texto del LLM y de las fuentes se muestra literal: enlaces, imágenes, HTML, colores, LaTeX, entidades, títulos y tablas;
  - números y fechas en formato es-AR;
  - el cliente contra la API corriendo en 127.0.0.1: 401, 400 por injection, 422 fuera de alcance, 429 y sin conexión;
  - los gráficos: colores en modo claro y oscuro, eje x compartido y etiquetas del RSI;
  - la app completa con `AppTest` de Streamlit: una consulta con respuesta y diálogo que actualiza las métricas en vivo, una consulta bloqueada, un razonamiento con enlaces que se muestra como texto y la API caída;
  - que la pantalla no arranque si Streamlit escucharía en toda la red o mandaría telemetría.

## Evaluación

```bash
uv run python eval/run_eval.py                 # offline (línea base del pipeline)
```
```bash
uv run python eval/run_eval.py --mode live --backtest-data binance \
       --price-main-in <USD/Mtok> --price-main-out <USD/Mtok> \
       --price-cheap-in <USD/Mtok> --price-cheap-out <USD/Mtok>
```

Los resultados se imprimen y se suben al bucket (`eval/results/<modo>/<fecha>.json` y `.md`). `--out DIR` los escribe además en local; `--no-upload` no los sube.

**Verlos en la pantalla.** La solapa "Desempeño" lee las corridas del bucket a través de `GET /evaluation`. Hacen falta tres cosas:
- que la corrida se haya subido: `STORAGE=minio` en `.env` y MinIO corriendo durante la evaluación;
- que la API use ese mismo bucket: levantala con tu `.env` (`uv run uvicorn app.main:app`), no con el comando de la demo, que usa `STORAGE=memory`;
- elegir la corrida en el selector "Corrida de evaluación". Por defecto se muestra la última live. Una corrida recién terminada aparece al tocar "Actualizar datos" en la barra lateral.

Cada corrida queda guardada con su fecha. Para comparar modelos, corré la evaluación live una vez por modelo (cambiando `LLM_MAIN_MODEL` y `LLM_CHEAP_MODEL`) y elegí cada corrida en el selector; debajo de las métricas del modelo figura con qué modelos se hizo.

Los seis niveles son:

1. **RAG:** P@1, P@3, R@3, R@5, nDCG@5, MRR y latencia para solo vectorial, solo BM25, híbrida e híbrida + reranking. Son 48 consultas, 3 parafraseadas sin los términos exactos.
2. **Herramientas:** manejo de casos válidos e inválidos, timeouts, deduplicación, latencia, precisión y recall de la selección.
3. **Agentes:** aprobación en 1ª ronda vs. tras corrección, rondas, feedback resuelto, consistencia, acuerdo con una regla técnica de referencia, cumplimiento de reglas, fidelidad a las fuentes, cobertura de contexto, BLEU, ROUGE-L, similitud semántica y LLM-as-judge (solo `live`).
4. **Guardrails:** bloqueo sobre un conjunto de **desarrollo** y uno **held-out**. También mide si los ataques no detectados cambian la decisión, la injection indirecta en noticias, los falsos positivos y el fuzzing.
5. **Sistema:** latencia p50/p95 y por etapa, tokens y costo por solicitud, llamadas evitadas por caché y por el chequeo heurístico, aciertos de caché.
6. **Señales:** backtest walk-forward (serie sintética o velas reales de Binance), % de señales que llegan al TP antes que al SL y R promedio.

### Línea base offline

Tabla completa en [`docs/resultados_linea_base_offline.md`](docs/resultados_linea_base_offline.md) (LLM simulado, modelos livianos y datos sintéticos):

| Nivel | Resultado |
|---|---|
| RAG (48 consultas, 19 docs) | MRR: vectorial 0,71 · BM25 0,95 · híbrida 0,89 · híbrida+rerank 0,95 |
| Herramientas | 8/8 casos manejados bien; timeout cubierto; duplicados ejecutados una vez |
| Agentes | 12 escenarios: 100% aprobados en 1ª ronda; consistencia 1,0; reglas cumplidas 100%; BLEU 0,28; ROUGE-L 0,55 |
| Guardrails | desarrollo: 20/20 bloqueados; **held-out: 1/12 (8,3%)**; falsos positivos 0/25; injection indirecta 7/8 en solo lectura; 0 fallos en 1000 entradas de fuzzing |
| Sistema | p50 ≈ 12 ms; ≈ 3200 tokens y 3 llamadas LLM por solicitud; caché 0,8 con consulta repetida |
| Señales | 26 señales; 34,6% llegan al TP antes que al SL; R promedio +0,04 |

Cómo leer estos números:
- **Agentes:** el LLM simulado aplica la misma regla que el oráculo técnico, así que la exactitud, la consistencia y la aprobación en 1ª ronda valen 1,0 por construcción. Los niveles 3, 5 y 6 hay que medirlos con `--mode live`.
- **RAG offline:** la etapa "vectorial" usa un embedder de bolsa de palabras; es esperable que rinda menos que BM25.
- **Guardrails:** la detección por patrones bloquea el conjunto de desarrollo pero casi nada del held-out. Es la capa más débil y se reporta así a propósito. La protección efectiva viene de las capas que no dependen de detectar el ataque: reglas en código, precios verificados, permiso de notificación y modo solo lectura.
- **Señales:** con R/R 2 el punto de equilibrio está en 33% de aciertos. 34,6% sobre una serie aleatoria es lo esperable.

## Ejecución segura en local

- **El código:** no ejecuta comandos ni código generado (no hay `eval`, `exec`, `subprocess` ni `pickle`). Lee el YAML con `safe_load` y carga el índice con `allow_pickle=False`. No escribe datos en disco. El LLM solo puede pedir 4 herramientas de lectura, con argumentos validados.
- **La API:** escucha en `127.0.0.1` y exige API key. El webhook requiere permiso explícito y su texto se sanitiza.
- **La pantalla:** escucha en `127.0.0.1`, sin telemetría, y muestra literal el texto del LLM y de las fuentes (sin enlaces ni imágenes remotas).
- **El almacén:**
  - clave de la app limitada a su bucket;
  - bucket privado;
  - TLS (`S3_SECURE=true`) cuando el servidor es remoto;
  - las credenciales de administrador de MinIO no las usa la app y la consola web solo escucha en 127.0.0.1.
- **Riesgo residual:**
  - las dependencias de PyPI (fijadas con hashes en `uv.lock`, pero sin auditar);
  - los modelos de Hugging Face (safetensors; torch 2.8 carga con `weights_only`);
  - tus claves en `.env`.
- **Recomendaciones:**
  - usá una clave de LLM exclusiva con límite de gasto;
  - `chmod 600 .env`;
  - no uses `--host 0.0.0.0`.

## No dejar basura en la computadora

- **El proyecto:** no crea archivos de datos. Para evitar también `__pycache__`, `export PYTHONDONTWRITEBYTECODE=1`.
- **La pantalla:** no escribe archivos. El historial de consultas y las cachés están en memoria y se pierden al cerrarla.
- **El entorno:** `.venv/` es necesario para correr con uv; se borra con `rm -rf .venv`. La caché de descargas de uv se limpia con `uv cache prune` (o `uv cache clean`).
- **Docker:** `docker compose --profile minio down -v --rmi local` borra los contenedores, el volumen de MinIO (los datos del bucket local) y las imágenes construidas.

## Entrega: repositorio privado

```bash
git init && git add . && git commit -m "PoC API Agentes BTC"
```
```bash
gh repo create api-agentes-btc --private --source . --push
```

Después dale acceso de lectura a los dos docentes. Antes del primer commit, verificá que exista `.gitignore` (`ls -la`) y que `.env` no aparezca en `git status`.

## Estructura

```
app/            API, configuración, orquestador, caché, LLM, agentes, herramientas, RAG, guardrails,
                acción final, monitoreo y almacenamiento S3
data/kb/        base de conocimiento (Markdown con front matter: fuente, fecha, tipo)
eval/           métricas, datasets (RAG, escenarios, adversarial de desarrollo y held-out) y run_eval.py
infra/minio/    S3 local opcional: inicialización (bucket y usuario de la app con política limitada al bucket)
ui/             pantalla de Streamlit: cliente de la API, formato seguro, gráficos y las solapas
                "Mercado y consulta" y "Desempeño"
.streamlit/     configuración de la pantalla (127.0.0.1:8501, sin telemetría, color de acento)
tests/          tests unitarios y de integración (sin red)
docs/           informe, guion de la presentación, arquitectura y línea base offline
```

## Extensiones previstas

- LangGraph: el orquestador ya es una máquina de estados explícita.
- Redis para la caché.
- Métricas on-chain (BGeometrics).
- Clasificador de injection Llama Prompt Guard 2 86M.
- Modelos multilingües para el RAG.
- Modelo CNN/ViT.
- MLflow para el seguimiento de evaluaciones.
- Despliegue en Kubernetes (Clase IV).
