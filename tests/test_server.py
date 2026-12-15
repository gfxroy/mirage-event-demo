import json, time
import numpy as np
import pytest
from starlette.testclient import TestClient
from mirage import server, config
from mirage.ai import AiAssistant
from mirage.sources import HardwareHub, SimSource
from tests.stubs import stub_modules, StubStreamer


def make_backend(ai=None, modules=None, streamer=StubStreamer):
    hub = HardwareHub(enable_udp=False, port_lister=lambda: [])
    be = server.Backend(modules=modules or stub_modules(), hw=hub, sim_factory=lambda: SimSource(streamer()),
                        ai=ai or AiAssistant(env={}), enable_hw=False)
    return be


def recv_frames(ws, n, timeout=10.0):
    out, t0 = [], time.time()
    while len(out) < n and time.time() - t0 < timeout:
        m = json.loads(ws.receive_text())
        if m["type"] == "frame":
            out.append(m)
    return out


def test_http_and_hello_and_idle_frames():
    be = make_backend()
    with TestClient(server.create_app(be)) as c:
        assert c.get("/healthz").json()["ok"]
        with c.websocket_connect("/ws") as ws:
            h = json.loads(ws.receive_text())
            assert h["type"] == "hello" and h["gestures"] == config.GESTURES and h["ai_enabled"] is False
            a = json.loads(ws.receive_text())
            assert a["type"] == "ai" and a["enabled"] is False and a["text"] == "add key to enable"
            f = recv_frames(ws, 3)[-1]
            assert f["device"]["mode"] == "none" and f["raw"] == [[], []] and f["imu"] is None and f["pose"] is None
            assert f["sim"] == {"running": False, "gesture": "auto"} and f["cal"]["state"] == "idle"


def test_sim_stream_contract_and_commands():
    be = make_backend()
    with TestClient(server.create_app(be)) as c:
        with c.websocket_connect("/ws") as ws:
            ws.receive_text(); ws.receive_text()
            ws.send_text(json.dumps({"cmd": "sim_start", "gesture": "pinch", "auto_cal": False}))
            fr = recv_frames(ws, 40)
            f = fr[-1]
            assert set(f) >= {"type", "t", "fs", "raw", "filt", "imu", "orient", "pose", "gesture", "truth", "metrics", "device", "cal", "hum_filter", "sim"}
            assert f["device"]["mode"] == "sim" and f["sim"] == {"running": True, "gesture": "pinch"} and f["truth"] == "pinch"
            n = sum(len(x["raw"][0]) for x in fr)
            assert abs(n - 2000 * (fr[-1]["t"] - fr[0]["t"] + 0.05)) < 400            # ~2000 samples per second of stream time
            assert len(f["raw"][0]) == len(f["filt"][0]) == len(f["raw"][1])
            assert f["imu"]["fs"] == 100 and len(f["imu"]["acc"][0]) == 3 and f["orient"] is not None
            assert len(f["pose"]["joints"]) == 21 and len(f["pose"]["rot"]) == 3
            assert f["gesture"]["label"] in config.GESTURES and f["metrics"]["quality"] == "GOOD"
            assert f["metrics"]["snr_db"][1] is None                                 # NaN -> null, valid JSON
            # sim really went through real bench2ch frames
            assert be.sim.frame_bytes > 0 and be.sim.decoder.frames > 20 and be.sim.decoder.bad_crc == 0
            # gesture select + hum + stop
            ws.send_text(json.dumps({"cmd": "sim_gesture", "gesture": "fist"}))
            ws.send_text(json.dumps({"cmd": "hum", "on": False}))
            f = recv_frames(ws, 6)[-1]
            assert f["sim"]["gesture"] == "fist" and f["hum_filter"] is False
            ws.send_text(json.dumps({"cmd": "sim_stop"}))
            f = recv_frames(ws, 6)[-1]
            assert f["sim"]["running"] is False and f["device"]["mode"] == "none" and f["pose"] is None


def test_hum_toggle_changes_filtered_not_raw():
    be = make_backend()
    rms = {}
    for on in (True, False):
        be = make_backend()
        be.hum_filter = on
        import asyncio
        asyncio.run(be.command({"cmd": "sim_start", "gesture": "rest", "auto_cal": False}))
        outs = []
        for _ in range(60):
            fr = be.tick(0.05)
            outs.append(fr)
        raw = np.array([x for f in outs[20:] for x in f["raw"][0]])
        filt = np.array([x for f in outs[20:] for x in f["filt"][0]])
        rms[on] = (raw.std(), filt.std())
    assert abs(rms[True][0] - rms[False][0]) / rms[True][0] < 0.05          # raw identical
    assert rms[False][1] > 3 * rms[True][1]                                  # notch off -> 50 Hz hum survives in filtered view


def test_post_api_and_errors():
    be = make_backend()
    with TestClient(server.create_app(be)) as c:
        assert c.post("/api/sim_start", json={"gesture": "auto", "auto_cal": False}).json()["ok"]
        assert c.post("/api/sim_gesture", json={"gesture": "bogus"}).status_code == 400
        assert c.post("/api/nope").status_code == 400
        assert c.post("/api/hum", json={"on": False}).json()["hum_filter"] is False
        r = c.post("/api/ai"); assert r.status_code == 400 and r.json()["error"] == "add key to enable"
        assert c.post("/api/sim_stop").json()["ok"]
        assert c.post("/api/sim_start", headers={"origin": "http://evil.example"}).status_code == 403
        st = c.get("/api/state").json(); assert "stats" in st and "KEY" not in json.dumps(st)


def test_calibration_with_sim():
    be = make_backend()
    import asyncio
    asyncio.run(be.command({"cmd": "sim_start", "gesture": "auto", "auto_cal": False}))
    assert asyncio.run(be.command({"cmd": "calibrate"}))["ok"]
    states = []
    for _ in range(400):
        f = be.tick(0.05)
        states.append((f["cal"]["state"], f["cal"]["msg"]))
        if f["cal"]["state"] == "done":
            break
    assert states[-1][0] == "done" and states[-1][1] == "Calibrated"
    assert any("Pinch now (3/3)" in m for _, m in states) and states[0][0] == "rest"
    assert be.engine.rest_n > 3000 and be.engine.pinch_n > 0
    assert be.sim.gesture == "auto"                                      # preference restored


def test_calibrate_without_source():
    be = make_backend()
    import asyncio
    r = asyncio.run(be.command({"cmd": "calibrate"}))
    assert r["ok"] is False and "Simulate" in r["error"]


def test_ai_flow_mocked_no_network():
    key = "sk-ant-TESTKEY-ZZZZZZZZZZ"

    class Msg:
        content = [type("B", (), {"text": "- all fine"})()]

    class Cl:
        messages = None

        def __init__(self):
            self.messages = self
            self.prompts = []

        def create(self, **kw):
            self.prompts.append(kw["messages"][0]["content"]); return Msg()
    cl = Cl()
    ai = AiAssistant(env={"ANTHROPIC_API_KEY": key, "AI_MODEL": "m"}, client_factory=lambda k: cl, sleep=lambda s: None)
    be = make_backend(ai=ai)
    with TestClient(server.create_app(be)) as c:
        with c.websocket_connect("/ws") as ws:
            h = json.loads(ws.receive_text()); assert h["ai_enabled"] is True
            ws.receive_text()
            ws.send_text(json.dumps({"cmd": "ai"}))
            seen = []
            t0 = time.time()
            while time.time() - t0 < 8:
                m = json.loads(ws.receive_text())
                if m["type"] == "ai":
                    seen.append(m)
                    if m["text"] == "- all fine":
                        break
            assert seen[0]["busy"] is True and seen[-1]["text"] == "- all fine" and seen[-1]["busy"] is False
            assert key not in json.dumps(seen) and cl.prompts and key not in cl.prompts[0] and "raw" not in cl.prompts[0].lower()


def test_missing_modules_do_not_crash():
    from types import SimpleNamespace
    be = make_backend(modules=SimpleNamespace(SemgPipeline=None, GestureEngine=None, HealthMetrics=None, design_sos=None, notes=["x unavailable"]))
    import asyncio
    asyncio.run(be.command({"cmd": "sim_start", "gesture": "auto", "auto_cal": False}))
    for _ in range(5):
        f = be.tick(0.05)
    assert len(f["raw"][0]) > 0 and f["gesture"]["label"] == "rest"


def test_port_busy_message(capsys):
    import socket
    s = socket.socket(); s.bind((config.HOST, 0)); port = s.getsockname()[1]
    assert server.port_free(config.HOST, port) is False
    s.close()
