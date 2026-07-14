#!/usr/bin/env bash
# Start the Multi-Agent Coder API server + web UI
# Usage: ./start_api.sh [--port 8000] [--reload]
set -e

PORT=${PORT:-8000}
RELOAD=""

for arg in "$@"; do
  case $arg in
    --port=*) PORT="${arg#*=}" ;;
    --port)   shift; PORT="$1" ;;
    --reload) RELOAD="--reload" ;;
  esac
done

echo "Starting Multi-Agent Coder API on http://localhost:$PORT"
echo "  Web UI : http://localhost:$PORT/"
echo "  Docs   : http://localhost:$PORT/docs"
echo ""

uv run uvicorn src.api.main:app --host 127.0.0.1 --port "$PORT" $RELOAD
