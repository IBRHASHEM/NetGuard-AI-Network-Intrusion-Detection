#!/bin/sh

set -eu

echo "Starting NetGuard AI FastAPI..."

uv run --no-sync uvicorn api:app \
    --host 127.0.0.1 \
    --port 8000 &

API_PID=$!
STREAMLIT_PID=""

cleanup() {
    echo "Stopping NetGuard AI services..."

    if [ -n "$STREAMLIT_PID" ]; then
        kill "$STREAMLIT_PID" 2>/dev/null || true
    fi

    kill "$API_PID" 2>/dev/null || true

    wait "$API_PID" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

echo "Waiting for FastAPI readiness..."

python - <<'PY'
import time
import urllib.request

url = "http://127.0.0.1:8000/health"

for attempt in range(60):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                print("FastAPI is ready.")
                break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("FastAPI did not become ready within 60 seconds.")
PY

echo "Starting NetGuard AI Streamlit..."

uv run --no-sync streamlit run app.py \
    --server.address=0.0.0.0 \
    --server.port=7860 &

STREAMLIT_PID=$!

wait "$STREAMLIT_PID"
