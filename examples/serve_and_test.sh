#!/usr/bin/env bash
# Run from the model workspace with videoedit installed or on PYTHONPATH.
# Example: bash serve_and_test.sh /path/to/weights request/ answer.json
set -euo pipefail
if (( $# < 3 || $# % 2 != 1 )); then
  echo "usage: $0 WEIGHTS PACKET REPLY [PACKET REPLY ...]" >&2
  exit 2
fi
PYTHON="${PYTHON:-python}"
WEIGHTS=$1
shift
export VIDEOEDIT_KEY="$("$PYTHON" -c 'import secrets;print(secrets.token_urlsafe(32))')"
export NO_PROXY="localhost,127.0.0.1"
PORT="${PORT:-8765}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
"$PYTHON" -u -m videoedit.server "$WEIGHTS" --port "$PORT" &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for _ in {1..300}; do
  kill -0 "$server"
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS "http://127.0.0.1:$PORT/health"
echo
while (( $# )); do
  echo "Testing $1"
  "$PYTHON" -u -m videoedit agent "$1" "$2" --env VIDEOEDIT_KEY \
    --model Qwen3-VL-30B-A3B-Instruct --url "http://127.0.0.1:$PORT/v1" \
    --limit 2304 --timeout 900
  "$PYTHON" -m videoedit validate "$1" "$2"
  shift 2
done
