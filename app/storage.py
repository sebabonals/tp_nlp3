"""Almacenamiento de objetos (S3 / MinIO) para todo lo que el sistema genera.

El proyecto no escribe datos en el disco local: el índice vectorial, la auditoría, los
resultados de la evaluación y los modelos se guardan como objetos en un bucket S3.
`MinioObjectStore` usa el SDK oficial de MinIO, compatible con cualquier servicio S3
(MinIO local o remoto, AWS S3). `MemoryObjectStore` sirve para tests y la demo offline.

Los mensajes de error nunca incluyen las claves.
"""

from __future__ import annotations

import io
import logging
import threading
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlparse

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger("app.storage")

_MISSING_CODES = {"NoSuchKey", "NoSuchObject", "NotFound"}


class StorageError(RuntimeError):
    """Fallo de acceso al almacenamiento (red, permisos, bucket inexistente)."""


class ObjectStore(Protocol):
    def get(self, key: str) -> bytes | None: ...
    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def list(self, prefix: str) -> list[str]: ...
    def delete(self, key: str) -> None: ...
    def describe(self) -> str: ...


class MemoryObjectStore:
    """Almacén en memoria (no persiste). Para tests y la demo offline."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[bytes, str]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            item = self._data.get(key)
        return item[0] if item else None

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        with self._lock:
            self._data[key] = (bytes(data), content_type)

    def list(self, prefix: str) -> list[str]:
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def describe(self) -> str:
        return "memoria (sin persistencia)"


def parse_endpoint(endpoint: str, secure: bool) -> tuple[str, bool]:
    """Acepta `host:puerto` o una URL (`https://host:puerto`); la URL define si se usa TLS."""
    endpoint = endpoint.strip()
    if "://" in endpoint:
        url = urlparse(endpoint)
        if url.path not in ("", "/"):
            raise StorageError("S3_ENDPOINT no debe incluir una ruta, solo host y puerto")
        return url.netloc, url.scheme == "https"
    return endpoint.rstrip("/"), secure


class MinioObjectStore:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str, secure: bool = True,
                 region: str | None = None, client: Any = None):
        self.endpoint, self.secure = parse_endpoint(endpoint, secure)
        self.bucket = bucket
        if client is None:
            from minio import Minio

            client = Minio(self.endpoint, access_key=access_key, secret_key=secret_key, secure=self.secure,
                           region=region or None)
        self.client = client

    def describe(self) -> str:
        return f"s3://{self.bucket} en {'https' if self.secure else 'http'}://{self.endpoint}"

    def _fail(self, action: str, exc: Exception) -> StorageError:
        code = getattr(exc, "code", None) or type(exc).__name__
        return StorageError(f"no se pudo {action} en {self.describe()} ({code})")

    def check(self, create: bool = False) -> None:
        """Verifica que el bucket exista y sea accesible; opcionalmente lo crea."""
        try:
            exists = self.client.bucket_exists(self.bucket)
            if not exists and create:
                self.client.make_bucket(self.bucket)
                logger.info("bucket %s creado", self.bucket)
                exists = True
        except Exception as exc:  # noqa: BLE001 - red, credenciales o permisos
            raise self._fail("acceder al bucket", exc) from exc
        if not exists:
            raise StorageError(f"el bucket {self.bucket} no existe en {self.endpoint} "
                               "(crealo o usá S3_CREATE_BUCKET=true si el usuario tiene permiso)")

    def get(self, key: str) -> bytes | None:
        resp = None
        try:
            resp = self.client.get_object(self.bucket, key)
            return resp.read()
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "code", None) in _MISSING_CODES:
                return None
            raise self._fail(f"leer {key}", exc) from exc
        finally:
            if resp is not None:
                resp.close()
                resp.release_conn()

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        try:
            self.client.put_object(self.bucket, key, io.BytesIO(data), len(data), content_type=content_type)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(f"escribir {key}", exc) from exc

    def list(self, prefix: str) -> list[str]:
        try:
            return sorted(o.object_name for o in self.client.list_objects(self.bucket, prefix=prefix, recursive=True))
        except Exception as exc:  # noqa: BLE001
            raise self._fail(f"listar {prefix}", exc) from exc

    def delete(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket, key)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(f"borrar {key}", exc) from exc


def make_object_store(settings: "Settings") -> ObjectStore:
    """Crea el almacén según STORAGE. Con `minio` verifica el acceso al bucket al arrancar."""
    if settings.storage == "memory":
        return MemoryObjectStore()
    missing = [name for name, value in (("S3_ENDPOINT", settings.s3_endpoint), ("S3_ACCESS_KEY", settings.s3_access_key),
                                        ("S3_SECRET_KEY", settings.s3_secret_key), ("S3_BUCKET", settings.s3_bucket))
               if not value]
    if missing:
        raise StorageError(f"faltan variables para STORAGE=minio: {', '.join(missing)} (o usá STORAGE=memory)")
    store = MinioObjectStore(settings.s3_endpoint, settings.s3_access_key, settings.s3_secret_key, settings.s3_bucket,
                             secure=settings.s3_secure, region=settings.s3_region or None)
    store.check(create=settings.s3_create_bucket)
    logger.info("almacenamiento: %s", store.describe())
    return store
