#!/bin/sh
# Start every process of the single-container deployment; if any exits, exit
# too, so the platform restarts the whole container in a known state.
set -e
cd /app
python -m central_trading.ops.backup restore || echo "restore skipped/failed; starting with an empty database"
python -c "from central_trading.db import init_db; init_db()"

uvicorn central_trading.api.app:app --host 127.0.0.1 --port 8000 --proxy-headers --log-level warning &
python -m central_trading.worker &
python -m central_trading.ops.backup loop &
nginx -c /app/nginx.conf -g 'daemon off;' &

# Wait for the first process to exit, then stop (POSIX sh has no `wait -n`).
while :; do
  for pid in $(jobs -p); do kill -0 "$pid" 2>/dev/null || { echo "process $pid exited; stopping"; exit 1; }; done
  sleep 5
done
