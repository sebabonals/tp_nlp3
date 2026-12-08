"""Imprime la auditoría guardada en el almacén de objetos como JSONL (sin escribir en disco).

    python -m app.audit_dump                     # registros de hoy (UTC)
    python -m app.audit_dump --date 2026-11-29   # un día puntual
    python -m app.audit_dump --date 2026-11 --limit 50
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from app.config import get_config, get_settings
from app.storage import StorageError, make_object_store


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    help="AAAA-MM-DD o AAAA-MM (UTC)")
    ap.add_argument("--limit", type=int, default=0, help="máximo de registros (0 = todos)")
    args = ap.parse_args()
    settings, config = get_settings(), get_config()
    prefix = f"{config.logging.audit_prefix.rstrip('/')}/{args.date.replace('-', '/')}/"
    try:
        store = make_object_store(settings)
        keys = store.list(prefix)
        if args.limit:
            keys = keys[-args.limit:]
        for key in keys:
            data = store.get(key)
            if data:
                sys.stdout.write(data.decode("utf-8").strip() + "\n")
    except StorageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(keys)} registros en {store.describe()} ({prefix})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
