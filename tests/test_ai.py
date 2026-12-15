import json
import pytest
from mirage import ai as A, config

SUMMARY = dict(source="sim", session_s=42.0, gesture="pinch", conf=0.8, gesture_counts={"pinch": 3, "fist": 1},
               metrics=dict(activation=0.4, rms_uV=[12.3, 20.1], snr_db=[9.0, 7.5], quality="GOOD", hum_uV=[1, 2],
                            median_freq_hz=[85, 90], fatigue=dict(slope_hz_per_min=-1.2, trend="falling", mdf_history=[(1, 80)]),
                            raw=[1, 2, 3], secret="sk-NOPE"))
KEY = "sk-ant-TESTKEY-1234567890"


class FakeMsg:
    def __init__(self, t):
        self.content = [type("B", (), {"text": t})()]


class FakeClient:
    def __init__(self, fail=0, text="- ok"):
        self.fail, self.text, self.calls, self.last = fail, text, 0, None
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        self.last = kw
        if self.calls <= self.fail:
            raise RuntimeError("boom with key " + KEY)       # message contains the key: must never surface
        return FakeMsg(self.text)


def make(fc, env=None):
    env = env or {"ANTHROPIC_API_KEY": KEY, "AI_MODEL": "test-model"}
    sleeps = []
    return A.AiAssistant(env=env, client_factory=lambda k: fc, sleep=sleeps.append), sleeps


def test_no_key_disabled():
    a = A.AiAssistant(env={})
    assert not a.enabled and a.state()["text"] == "add key to enable"
    assert a.request(SUMMARY)["enabled"] is False          # must not crash / call network


def test_key_without_model_disabled():
    a = A.AiAssistant(env={"ANTHROPIC_API_KEY": KEY})
    assert not a.enabled and KEY not in json.dumps(a.state())


def test_prompt_only_aggregates():
    p = A.build_prompt(SUMMARY)
    assert "pinch" in p and "falling" in p and "12.3" in p
    assert "sk-NOPE" not in p and "[1, 2, 3]" not in p and "mdf_history" not in p and KEY not in p


def test_success_and_prompt_sent():
    fc = FakeClient(text="- activity ok")
    a, sl = make(fc)
    st = a.request(SUMMARY)
    assert st["enabled"] and st["text"] == "- activity ok" and not st["busy"] and fc.calls == 1
    assert fc.last["model"] == "test-model" and KEY not in json.dumps(fc.last)


def test_retry_then_success():
    fc = FakeClient(fail=2)
    a, sl = make(fc)
    st = a.request(SUMMARY)
    assert fc.calls == 3 and st["text"] == "- ok" and sl == [1.0, 2.0]


def test_three_failures_no_key_leak():
    fc = FakeClient(fail=99)
    a, sl = make(fc)
    st = a.request(SUMMARY)
    assert fc.calls == 3 and "failed" in st["text"] and KEY not in json.dumps(st) and not a.busy


def test_reply_echoing_key_is_redacted():
    fc = FakeClient(text="your key is " + KEY)
    a, _ = make(fc)
    assert KEY not in json.dumps(a.request(SUMMARY))


def test_env_parser(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# c\nANTHROPIC_API_KEY=\"abc123456\"\nexport AI_MODEL = m1\nbad line\n")
    for k in ("ANTHROPIC_API_KEY", "AI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    e = config.load_env(f)
    assert e == {"ANTHROPIC_API_KEY": "abc123456", "AI_MODEL": "m1"}
    assert config.redact("x abc123456 y", e) == "x *** y"
