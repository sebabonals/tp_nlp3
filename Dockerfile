# syntax=docker/dockerfile:1
# Imagen de la API siguiendo las recomendaciones de la materia (Clase IV y Teoria3/Codigo/dockerfile.uv):
#   - base slim y build multi-stage: la imagen final no lleva herramientas de build;
#   - uv para instalar dependencias (más rápido que pip), con las versiones y hashes exactos de uv.lock;
#   - contenedor mínimo y sin privilegios (Clase V: runners aislados con cuotas, ver docker-compose.yml).

ARG PYTHON_IMAGE=python:3.11-slim

# ---- Stage 1: builder ----
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

# uv desde PyPI, con versión fija.
RUN pip install "uv==0.11.32"

WORKDIR /build
COPY pyproject.toml uv.lock .python-version README.md ./

# Por defecto: `uv sync --frozen` instala exactamente lo que fija uv.lock y verifica los hashes.
#   En arm64 (Docker en Apple Silicon) el torch de PyPI es solo CPU.
#   En x86_64 el torch de PyPI trae CUDA (la imagen pesa varios GB).
# Opcional en x86_64: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu instala torch para CPU
#   desde el índice de PyTorch (sin hash en el lock) y el resto con --require-hashes.
ARG TORCH_INDEX=""
RUN if [ -z "$TORCH_INDEX" ]; then \
        uv sync --frozen --no-dev --no-install-project --python "$(command -v python3)"; \
    else \
        uv venv /opt/venv --python "$(command -v python3)" \
        && uv export --frozen --no-dev --format requirements-txt --quiet -o /tmp/req.txt \
        && TORCH_VERSION="$(grep -E '^torch==' /tmp/req.txt | cut -d= -f3 | cut -d' ' -f1)" \
        && awk '/^(torch|triton|nvidia-)/ {skip=1; next} skip && /^[[:space:]]/ {next} {skip=0; print}' \
               /tmp/req.txt > /tmp/req-base.txt \
        && uv pip install --python /opt/venv --index-url "$TORCH_INDEX" "torch==${TORCH_VERSION}" \
        && uv pip install --python /opt/venv --require-hashes --no-deps -r /tmp/req-base.txt; \
    fi

# ---- Stage 2: final ----
FROM ${PYTHON_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/tmp/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=False \
    DO_NOT_TRACK=1

# Usuario sin privilegios: el proceso no corre como root.
RUN groupadd --system --gid 1000 app \
 && useradd --system --uid 1000 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# El código es de root y solo lectura para el usuario app. El contenedor no tiene estado:
# índice, auditoría y modelos van al almacén S3; lo temporal, a /tmp (tmpfs en RAM).
COPY app ./app
COPY data/kb ./data/kb
COPY config.yaml ./

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# Dentro del contenedor escucha en 0.0.0.0; docker-compose.yml publica el puerto solo en 127.0.0.1 del host.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
