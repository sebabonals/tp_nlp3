"""Tests de la capa de almacenamiento (sin red: cliente MinIO simulado)."""

import pytest

from app.config import Settings
from app.storage import MemoryObjectStore, MinioObjectStore, StorageError, make_object_store, parse_endpoint


class FakeS3Error(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class FakeResponse:
    def __init__(self, data: bytes):
        self.data, self.closed, self.released = data, False, False

    def read(self) -> bytes:
        return self.data

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


class FakeObject:
    def __init__(self, name: str):
        self.object_name = name


class FakeMinio:
    """Imita la parte del SDK de MinIO que usa MinioObjectStore."""

    def __init__(self, buckets=("b",), fail_with: str | None = None):
        self.buckets = set(buckets)
        self.objects: dict[tuple[str, str], bytes] = {}
        self.fail_with = fail_with
        self.responses: list[FakeResponse] = []

    def _maybe_fail(self):
        if self.fail_with:
            raise FakeS3Error(self.fail_with)

    def bucket_exists(self, bucket):
        self._maybe_fail()
        return bucket in self.buckets

    def make_bucket(self, bucket):
        self.buckets.add(bucket)

    def put_object(self, bucket, key, data, length, content_type="application/octet-stream"):
        self._maybe_fail()
        self.objects[(bucket, key)] = data.read(length)

    def get_object(self, bucket, key):
        self._maybe_fail()
        if (bucket, key) not in self.objects:
            raise FakeS3Error("NoSuchKey")
        resp = FakeResponse(self.objects[(bucket, key)])
        self.responses.append(resp)
        return resp

    def list_objects(self, bucket, prefix=None, recursive=False):
        return [FakeObject(k) for (b, k) in self.objects if b == bucket and k.startswith(prefix or "")]

    def remove_object(self, bucket, key):
        self.objects.pop((bucket, key), None)


def test_memory_store_roundtrip():
    s = MemoryObjectStore()
    s.put("a/1", b"uno")
    s.put("a/2", b"dos")
    s.put("b/1", b"otro")
    assert s.get("a/1") == b"uno" and s.get("x") is None
    assert s.list("a/") == ["a/1", "a/2"]
    s.delete("a/1")
    assert s.list("a/") == ["a/2"]


def test_minio_store_roundtrip_with_fake_client():
    fake = FakeMinio()
    s = MinioObjectStore("localhost:9000", "k", "s", "b", secure=False, client=fake)
    s.check()
    s.put("audit/2026/x.json", b"{}", "application/json")
    assert s.get("audit/2026/x.json") == b"{}"
    assert s.get("no/existe") is None  # NoSuchKey -> None
    assert s.list("audit/") == ["audit/2026/x.json"]
    assert all(r.closed and r.released for r in fake.responses)  # conexiones liberadas
    s.delete("audit/2026/x.json")
    assert s.list("audit/") == []


def test_minio_store_errors_are_wrapped_without_secrets():
    s = MinioObjectStore("localhost:9000", "CLAVE-SECRETA", "OTRA-SECRETA", "b", client=FakeMinio(fail_with="AccessDenied"))
    with pytest.raises(StorageError) as exc:
        s.put("x", b"1")
    assert "AccessDenied" in str(exc.value) and "SECRETA" not in str(exc.value)


def test_check_missing_bucket_and_create():
    fake = FakeMinio(buckets=())
    s = MinioObjectStore("localhost:9000", "k", "s", "nuevo", client=fake)
    with pytest.raises(StorageError, match="no existe"):
        s.check()
    s.check(create=True)
    assert "nuevo" in fake.buckets


def test_parse_endpoint():
    assert parse_endpoint("https://minio.example.org:9000", secure=False) == ("minio.example.org:9000", True)
    assert parse_endpoint("http://localhost:9000/", secure=True) == ("localhost:9000", False)
    assert parse_endpoint("localhost:9000", secure=False) == ("localhost:9000", False)
    with pytest.raises(StorageError):
        parse_endpoint("https://host:9000/ruta", secure=True)


def test_make_object_store_memory_and_missing_vars():
    assert isinstance(make_object_store(Settings(_env_file=None, storage="memory")), MemoryObjectStore)
    with pytest.raises(StorageError, match="S3_ACCESS_KEY"):
        make_object_store(Settings(_env_file=None, storage="minio", s3_access_key="", s3_secret_key=""))
