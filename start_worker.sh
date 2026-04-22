#!/usr/bin/env bash
# Start the Celery worker for async task execution
# Usage: ./start_worker.sh [--concurrency 2]
set -e

CONCURRENCY=${CONCURRENCY:-2}

for arg in "$@"; do
  case $arg in
    --concurrency=*) CONCURRENCY="${arg#*=}" ;;
    --concurrency)   shift; CONCURRENCY="$1" ;;
  esac
done

echo "Starting Celery worker (concurrency=$CONCURRENCY)"
echo "  Broker : redis://localhost:6379/1"
echo "  Backend: redis://localhost:6379/2"
echo ""

uv run celery -A src.worker.app worker --loglevel=info --concurrency="$CONCURRENCY"
