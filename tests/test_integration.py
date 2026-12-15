"""Real modules (dsp, gestures, metrics, simsrc) end to end through the WebSocket.  Skipped if a module is not there."""
import json, time, os
import numpy as np
import pytest
from starlette.testclient import TestClient
from mirage import server, config

pytest.importorskip("mirage.simsrc"); pytest.importorskip("mirage.gestures"); pytest.importorskip("mirage.metrics")
from mirage.ai import AiAssistant
from mirage.sources import HardwareHub

pytestmark = pytest.mark.skipif(not any(config.CACHE_DIR.glob("simclips/*")), reason="sim cache not built")


def test_real_sim_through_ws():
    hub = HardwareHub(enable_udp=False, port_lister=lambda: [])
    be = server.Backend(hw=hub, ai=AiAssistant(env={}), enable_hw=False)
    assert not be.m.notes, be.m.notes
    with TestClient(server.create_app(be)) as c, c.websocket_connect("/ws") as ws:
        ws.receive_text(); ws.receive_text()
        ws.send_text(json.dumps({"cmd": "sim_start", "gesture": "auto", "auto_cal": False}))
        frames, t0 = [], time.time()
        while len(frames) < 200 and time.time() - t0 < 30:
            m = json.loads(ws.receive_text())
            if m["type"] == "frame":
                frames.append(m)
        wall = time.time() - t0
        f = frames[-1]
        assert f["device"]["mode"] == "sim" and f["pose"] and f["imu"] and f["orient"]
        assert set(f["gesture"]["probs"]) == set(config.GESTURES)
        assert be.sim.decoder.frames > 100 and be.sim.decoder.bad_crc == 0 and be.sim.decoder.lost_frames == 0
        fps = len(frames) / wall
        print("ws fps %.1f over %.1f s; truth seen %s; labels seen %s" % (fps, wall, sorted({x["truth"] for x in frames}), sorted({x["gesture"]["label"] for x in frames})))
        assert 17 < fps < 23
        st = be.stats()
        print("tick_ms mean %s max %s" % (st["tick_ms_mean"], st["tick_ms_max"]))


def test_real_calibration_and_gestures_sim():
    import asyncio
    hub = HardwareHub(enable_udp=False, port_lister=lambda: [])
    be = server.Backend(hw=hub, ai=AiAssistant(env={}), enable_hw=False)
    asyncio.run(be.command({"cmd": "sim_start", "gesture": "auto", "auto_cal": False}))
    for _ in range(60):
        be.tick(0.05)
    assert asyncio.run(be.command({"cmd": "calibrate"}))["ok"]
    msgs, f = [], None
    for _ in range(600):
        f = be.tick(0.05)
        if not msgs or msgs[-1] != f["cal"]["msg"]:
            msgs.append(f["cal"]["msg"])
        if f["cal"]["state"] == "done":
            break
    print("cal messages:", msgs, "final:", f["cal"])
    assert f["cal"]["state"] == "done" and f["cal"]["msg"] == "Calibrated", f["cal"]
    assert be.engine.rest_ref is not None and be.engine.pinch_ref is not None
    assert be.metrics.rest_ref is not None and be.metrics.pinch_ref is not None
    assert be.sim.gesture == "auto"
