"""config.py - constants and the .env loader.

The .env file is parsed by hand (KEY=VALUE lines).  Values are NEVER printed or logged; use
`redact()` on any text that might contain a secret before it is shown anywhere.
"""
from __future__ import annotations
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent          # event_demo/
WEB_DIR = BASE / "web"
MODELS_DIR = BASE / "models"
CACHE_DIR = BASE / "cache"
ENV_PATH = BASE / ".env"

VERSION = "mirage-demo 1.0"
HOST, PORT = os.environ.get("MIRAGE_HOST", "127.0.0.1"), int(os.environ.get("MIRAGE_PORT", "8800"))
FS = 2000                       # EMG sample rate (Hz)  - bench2ch.ino RATE_HZ
GAINS = (298.0, 1850.0)         # v3/bench2ch/bench_check.py EXPECT_G
DC_MV = 1650.0                  # ADC-pin idle level (mV)
GESTURES = ["rest", "pinch", "hold", "fist", "drag"]
FRAME_DT = 0.05                 # WebSocket push period (s)
UDP_PORT, BAND_PORT = 8773, 8771      # supreme_stream.ino: data port / "SV1R" register port
SERIAL_GLOBS = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*")
SERIAL_BAUD = 115200

_SECRET_KEYS = ("ANTHROPIC_API_KEY",)


def load_env(path: Path | str = ENV_PATH) -> dict:
    """Manual KEY=VALUE parse.  Blank lines and '#' comments skipped, optional quotes stripped.
    Process env vars override the file.  Returns a dict; never prints."""
    out: dict = {}
    try:
        for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            if k:
                out[k] = v
    except OSError:
        pass
    for k in ("ANTHROPIC_API_KEY", "AI_MODEL"):
        if os.environ.get(k):
            out[k] = os.environ[k]
    return out


def redact(text, env: dict | None = None) -> str:
    """Replace any secret value found in `text` with '***'."""
    text = str(text)
    env = env if env is not None else load_env()
    for k in _SECRET_KEYS:
        v = env.get(k)
        if v and len(v) >= 6:
            text = text.replace(v, "***")
    return text
