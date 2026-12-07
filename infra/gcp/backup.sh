#!/bin/sh
# Nightly SQLite backup on the server (cron, see startup.sh): a consistent,
# pruned snapshot (central_trading.ops.backup.snapshot), gzipped to
# ~/backups, keeping the newest 14.
set -eu
cd /home/ubuntu/app
OUT=/home/ubuntu/backups
mkdir -p "$OUT"
docker compose exec -T app python -c "
from pathlib import Path
from central_trading.ops.backup import snapshot, _db_path
snapshot(_db_path(), Path('/tmp/snap.db'))"
docker compose cp app:/tmp/snap.db "$OUT/snap.db"
gzip -c "$OUT/snap.db" > "$OUT/db-$(date +%F).db.gz"
rm -f "$OUT/snap.db"
ls -1t "$OUT"/db-*.db.gz | tail -n +15 | while read -r old; do rm -f -- "$old"; done
