#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$SCRIPT_DIR/letterboxd_ml"

cd "$APP_DIR"

# If a previous instance is still listening on port 8000, stop it cleanly
EXISTING_PID="$(lsof -ti tcp:8000 || true)"
if [ -n "$EXISTING_PID" ]; then
  echo "Stopping existing server on port 8000 (PID: $EXISTING_PID)..."
  kill $EXISTING_PID 2>/dev/null || true
  sleep 0.5
fi

echo "=========================================="
echo "  Letterboxd Taste ML & Recommender"
echo "  URL: http://127.0.0.1:8000"
echo "  Press Ctrl+C in this window to stop."
echo "=========================================="

# Open browser shortly after server starts
(sleep 1.5 && open "http://127.0.0.1:8000") &

# Run server in foreground so Ctrl+C stops it
exec "$APP_DIR/.venv/bin/python" -m src.cli serve --host 127.0.0.1 --port 8000
