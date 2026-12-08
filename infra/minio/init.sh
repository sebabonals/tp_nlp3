#!/bin/bash
# Inicializa el MinIO local (perfil `minio` de docker-compose.yml). Idempotente:
#   1. crea el bucket S3_BUCKET si no existe;
#   2. crea o actualiza el usuario de la app (S3_ACCESS_KEY / S3_SECRET_KEY);
#   3. le asigna una política con lectura y escritura SOLO sobre ese bucket (mínimo privilegio).
# Las credenciales de administrador (MINIO_ROOT_*) se usan solo acá, nunca en la app.
# No imprime secretos. Usa solo bash y mc: la imagen (UBI9-micro) no trae grep ni sed.
set -euo pipefail

fail() { echo "minio-init: ERROR: $*" >&2; exit 1; }

[[ ${#MINIO_ROOT_USER} -ge 3 ]] || fail "definí MINIO_ROOT_USER en .env"
[[ ${#MINIO_ROOT_PASSWORD} -ge 12 ]] || fail "MINIO_ROOT_PASSWORD debe tener al menos 12 caracteres"
[[ ${#S3_ACCESS_KEY} -ge 3 ]] || fail "definí S3_ACCESS_KEY en .env"
[[ ${#S3_SECRET_KEY} -ge 12 ]] || fail "S3_SECRET_KEY debe tener al menos 12 caracteres"
[[ "$S3_ACCESS_KEY" != "$MINIO_ROOT_USER" ]] || fail "la clave de la app no puede ser la del administrador"
[[ "$S3_BUCKET" =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]] || fail "S3_BUCKET no es un nombre de bucket válido"

POLICY_NAME="${S3_BUCKET}-rw"
POLICY_FILE="${MC_CONFIG_DIR:-/tmp/.mc}/policy.json"
mkdir -p "$(dirname "$POLICY_FILE")"
template="$(cat /policy.template.json)"
printf '%s\n' "${template//__BUCKET__/$S3_BUCKET}" > "$POLICY_FILE"

mc alias set local "${MINIO_URL:-http://minio:9000}" "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null \
  || fail "no se pudo conectar a MinIO con las credenciales de administrador"

mc mb --ignore-existing "local/${S3_BUCKET}" >/dev/null
echo "minio-init: bucket ${S3_BUCKET} listo"

mc admin policy create local "$POLICY_NAME" "$POLICY_FILE" >/dev/null
mc admin user add local "$S3_ACCESS_KEY" "$S3_SECRET_KEY" >/dev/null
info="$(mc admin user info local "$S3_ACCESS_KEY" --json)"
if [[ "$info" != *"\"$POLICY_NAME\""* ]]; then
  mc admin policy attach local "$POLICY_NAME" --user "$S3_ACCESS_KEY" >/dev/null
fi
echo "minio-init: la clave de la app puede leer y escribir solo en ${S3_BUCKET}"
