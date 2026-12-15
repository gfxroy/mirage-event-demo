"""ai.py - optional Claude insight panel.

Reads ANTHROPIC_API_KEY and AI_MODEL from event_demo/.env (manual parse, env vars override).  The key is held only
inside this object: it is never logged, never put in an error string, never sent to the browser.  The prompt contains ONLY
aggregate metrics and gesture counts (no raw samples).  Without a key the panel says "add key to enable" and nothing
else changes.
"""
from __future__ import annotations
import threading
import time

from . import config

NO_KEY_TEXT = "add key to enable"
SYSTEM = ("You are a concise sports-science assistant inside a wearable surface-EMG demo. You get aggregate numbers "
          "only (no raw signal). Write 3 short bullet points: current muscle activity, signal quality, fatigue trend. "
          "Be honest: if data is insufficient or the source is a simulation, say so. Max 70 words. No medical claims.")


def build_prompt(summary: dict) -> str:
    """summary -> text.  Only whitelisted aggregate fields are used (so raw data / secrets cannot leak in)."""
    def r(x, n=1):
        try:
            return round(float(x), n)
        except (TypeError, ValueError):
            return None

    def pair(x):
        try:
            return [r(v) for v in list(x)[:2]]
        except TypeError:
            return None
    m = summary.get("metrics") or {}
    fat = m.get("fatigue") or {}
    counts = {str(k): int(v) for k, v in (summary.get("gesture_counts") or {}).items()}
    lines = [
        "source: %s" % str(summary.get("source", "unknown"))[:20],
        "session_s: %s" % r(summary.get("session_s")),
        "current_gesture: %s (conf %s)" % (str(summary.get("gesture", "?"))[:12], r(summary.get("conf"), 2)),
        "gesture_event_counts: %s" % counts,
        "activation_0to1: %s" % r(m.get("activation"), 2),
        "rms_uV(ch1,ch2): %s" % pair(m.get("rms_uV")),
        "snr_dB(ch1,ch2): %s" % pair(m.get("snr_db")),
        "signal_quality: %s" % str(m.get("quality", "?"))[:8],
        "mains_hum_uV(ch1,ch2): %s" % pair(m.get("hum_uV")),
        "median_freq_Hz(ch1,ch2): %s" % pair(m.get("median_freq_hz")),
        "fatigue_slope_Hz_per_min: %s, trend: %s" % (r(fat.get("slope_hz_per_min"), 2), str(fat.get("trend", "?"))[:24]),
    ]
    return "\n".join(lines) + "\nGive the insight now."


class AiAssistant:
    """request(summary) runs the API call (blocking; the server runs it in a thread).  state() -> WS payload."""

    def __init__(self, env: dict | None = None, client_factory=None, sleep=time.sleep, tries=3):
        env = env if env is not None else config.load_env()
        self._key = (env.get("ANTHROPIC_API_KEY") or "").strip()
        self.model = (env.get("AI_MODEL") or "").strip()
        self._client_factory = client_factory
        self._sleep = sleep
        self.tries = tries
        self._env = {"ANTHROPIC_API_KEY": self._key}
        self._lock = threading.Lock()
        self.busy = False
        self.text = NO_KEY_TEXT if not self.enabled else "press 'AI insight' for a live summary"

    @property
    def enabled(self) -> bool:
        return bool(self._key and self.model)

    @property
    def disabled_reason(self) -> str:
        if not self._key:
            return NO_KEY_TEXT
        if not self.model:
            return "set AI_MODEL in .env to enable"
        return ""

    def _safe(self, s) -> str:
        return config.redact(s, self._env)

    def state(self) -> dict:
        return {"type": "ai", "enabled": self.enabled, "text": self.text if self.enabled else self.disabled_reason, "busy": self.busy}

    def _client(self):
        if self._client_factory:
            return self._client_factory(self._key)
        import anthropic
        return anthropic.Anthropic(api_key=self._key, max_retries=0, timeout=30.0)

    def request(self, summary: dict) -> dict:
        if not self.enabled:
            return self.state()
        with self._lock:
            if self.busy:
                return self.state()
            self.busy = True
        try:
            prompt = build_prompt(summary)
            last = "unknown error"
            for i in range(self.tries):
                try:
                    msg = self._client().messages.create(
                        model=self.model, max_tokens=2000, system=SYSTEM,
                        messages=[{"role": "user", "content": prompt}])
                    text = "".join(getattr(b, "text", "") for b in getattr(msg, "content", [])).strip()
                    self.text = self._safe(text) or "(empty reply)"
                    self.busy = False
                    return self.state()
                except Exception as e:                      # network, auth, rate limit, ...
                    last = "%s" % type(e).__name__          # type only: message text may echo request details
                    if i < self.tries - 1:
                        self._sleep(1.0 * (2 ** i))
            self.text = "AI request failed after %d tries (%s). Check key/model/network." % (self.tries, self._safe(last))
            self.busy = False
            return self.state()
        finally:
            self.busy = False
