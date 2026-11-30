#!/bin/sh
# Nightly Postgres backup on the server (run by cron, see cloud-init.yaml).
# Writes a compressed dump to ~/backups and keeps the newest 14.
set -eu
cd /home/ubuntu/app/infra/oracle
OUT=/home/ubuntu/backups
mkdir -p "$OUT"
docker compose -f docker-compose.prod.yml exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' \
  | gzip > "$OUT/db-$(date +%F).sql.gz"
# Retention: keep the 14 newest dumps.
ls -1t "$OUT"/db-*.sql.gz | tail -n +15 | while read -r old; do rm -f -- "$old"; done
