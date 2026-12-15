#!/bin/bash
# Mirage sEMG demo launcher: one command, opens http://127.0.0.1:8800.  Safe to re-run.
cd "$(dirname "$0")" || exit 1
HOST=127.0.0.1; PORT=8800; URL="http://$HOST:$PORT"
PY=".venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 1. venv (python 3.12 with the system packages: numpy, scipy, sklearn, fastapi, uvicorn ...)
if [ ! -x "$PY" ]; then
  echo "[run] creating .venv (--system-site-packages) ..."
  PYBIN="$(command -v python3.12 || command -v python3)"
  "$PYBIN" -m venv --system-site-packages .venv || { echo "[run] cannot create .venv"; exit 1; }
fi
# optional extras: pyserial (hardware) and anthropic (AI panel).  The demo runs without them.
"$PY" -c "import serial" 2>/dev/null || .venv/bin/pip install -q pyserial 2>/dev/null || echo "[run] note: pyserial not installed -> hardware auto-detect disabled (simulate still works)"
"$PY" -c "import anthropic" 2>/dev/null || .venv/bin/pip install -q anthropic 2>/dev/null || echo "[run] note: anthropic not installed -> AI panel disabled"
"$PY" -c "import fastapi, uvicorn, numpy, scipy, sklearn" 2>/dev/null || { echo "[run] missing fastapi/uvicorn/numpy/scipy/sklearn in this Python"; exit 1; }

# 2. port check (never kill anything)
if ! "$PY" -c "from mirage.server import port_free; raise SystemExit(0 if port_free() else 1)"; then
  if curl -s -m 2 "$URL/healthz" | grep -q '"ok":true'; then
    echo "[run] the Mirage demo is already running -> opening $URL"; open "$URL"; exit 0
  fi
  echo "[run] ERROR: port $PORT on $HOST is used by another program. Close it (lsof -nP -iTCP:$PORT -sTCP:LISTEN shows which) and run again. I did not kill anything."
  exit 2
fi

# 3. sim cache + gesture model (first run only; ~1.5 min + ~1 min)
if [ -z "$(ls cache/simclips 2>/dev/null)" ]; then
  echo "[run] building simulator clip cache (first run only, ~2 min) ..."
  "$PY" -m mirage.simsrc build --procs 3 || echo "[run] WARNING: sim cache build failed; Simulate will not work"
fi
if [ ! -f models/gesture_model.joblib ]; then
  echo "[run] training the gesture model (first run only) ..."
  "$PY" -m mirage.gestures || echo "[run] WARNING: training failed; threshold fallback will be used"
fi

# 4. start server, wait for readiness, open browser
"$PY" -m mirage.server &
SRV=$!
trap 'kill $SRV 2>/dev/null' INT TERM EXIT
for i in $(seq 1 60); do
  if curl -s -m 1 "$URL/healthz" 2>/dev/null | grep -q '"ok":true'; then
    echo "[run] ready -> $URL   (Ctrl-C to stop)"; open "$URL"; break
  fi
  kill -0 $SRV 2>/dev/null || { echo "[run] server exited early"; exit 1; }
  sleep 0.5
done
wait $SRV
