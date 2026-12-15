import json
import pytest
from starlette.testclient import TestClient
from mirage import server, config
from mirage.server import LatencyTracker
from tests.test_server import make_backend, recv_frames


def run(seq, dt=0.05):
    """seq = list of (truth, label) per tick; returns tracker."""
    lt, t = LatencyTracker(), 0.0
    for truth, label in seq:
        lt.update(t, t + dt, truth, label)
        t += dt
    return lt


def test_latency_detect_ms():
    seq = [("rest", "rest")] * 10 + [("pinch", "rest")] * 19 + [("pinch", "pinch")] * 5      # onset at t=0.5; label seen at tick end 0.5+20*0.05
    lt = run(seq)
    assert lt.n == 1 and lt.missed == 0
    assert lt.last_ms == pytest.approx(1000.0, abs=1e-6) and lt.last_gesture == "pinch"
    s = lt.snapshot()
    assert s["last_ms"] == s["median_ms"] == s["p90_ms"] == 1000.0 and s["per_gesture"] == {"pinch": 1000.0}


def test_latency_miss_on_timeout_and_on_truth_change():
    lt = run([("rest", "rest")] * 3 + [("fist", "rest")] * 90)          # 4.5 s with no detection
    assert lt.n == 0 and lt.missed == 1 and lt.snapshot()["last_ms"] is None and lt.snapshot()["median_ms"] is None
    lt = run([("rest", "rest")] * 3 + [("hold", "rest")] * 10 + [("rest", "rest")] * 5 + [("rest", "hold")] * 5)
    assert lt.missed == 1 and lt.n == 0            # truth went back to rest before detection; the later 'hold' label is not credited
    lt = run([("rest", "rest")] * 3 + [("pinch", "rest")] * 5 + [("hold", "rest")] * 5)
    assert lt.missed == 1                          # pinch -> hold is a truth change: stop waiting


def test_latency_stats_median_p90_and_history_cap():
    lt = LatencyTracker()
    t = 0.0
    for k in range(25):                           # latencies 100,200,...,2500 ms
        lt.update(t, t + 0.05, "rest", "rest"); t += 0.05
        lag = 0.1 * (k + 1)
        lt.update(t, t + lag, "drag", "drag"); t += lag      # detected in the same tick: latency = lag
        lt.update(t, t + 0.05, "rest", "rest"); t += 0.05
    assert lt.n == 25 and len(lt.hist) == 20
    s = lt.snapshot()
    assert s["last_ms"] == pytest.approx(2500.0) and s["median_ms"] == pytest.approx(1550.0) and s["p90_ms"] == pytest.approx(2310.0)


def test_latency_label_already_g_is_not_counted_and_none_aborts():
    lt = run([("rest", "pinch")] * 3 + [("pinch", "pinch")] * 5)
    assert lt.n == 0 and lt.missed == 0
    lt = run([("rest", "rest"), ("pinch", "rest"), (None, "rest"), ("pinch", "pinch")])
    assert lt.n == 0 and lt.pending is None


def test_latency_reset_and_inactive_snapshot():
    lt = run([("rest", "rest")] * 3 + [("pinch", "pinch")] * 2)
    assert lt.n == 1
    lt.reset()
    s = lt.snapshot()
    assert s["n"] == 0 and s["last_ms"] is None and s["per_gesture"] == {}
    assert set(lt.snapshot(active=False).values()) == {None}


def test_latency_in_ws_frames_and_reset():
    be = make_backend()
    with TestClient(server.create_app(be)) as c:
        with c.websocket_connect("/ws") as ws:
            ws.receive_text(); ws.receive_text()
            f = recv_frames(ws, 2)[-1]
            assert set(f["latency"]) == {"last_ms", "median_ms", "p90_ms", "n", "missed", "last_gesture", "per_gesture"}
            assert all(v is None for v in f["latency"].values())               # not sim
            ws.send_text(json.dumps({"cmd": "sim_start", "gesture": "pinch", "auto_cal": False}))
            f = recv_frames(ws, 6)[-1]
            assert f["sim"]["running"] and f["latency"]["n"] == 0 and f["latency"]["missed"] == 0
            be.lat.n, be.lat.last_ms = 3, 900.0
            ws.send_text(json.dumps({"cmd": "sim_reset"}))
            f = recv_frames(ws, 4)[-1]
            assert be.lat.n == 0 and be.lat.last_ms is None and f["latency"]["n"] == 0


def test_api_eval_real_file():
    with TestClient(server.create_app(make_backend())) as c:
        d = c.get("/api/eval").json()
    raw = json.load(open(config.MODELS_DIR / "eval.json"))
    assert d["available"] is True and d["note"] == "SIMULATED data, subject-held-out; not real-hardware accuracy"
    assert d["labels"] == raw["clip_level"]["model_full"]["labels"]
    for m in ("model_full", "model_emg_only"):
        cm = d["clip_level"][m]
        assert cm["accuracy"] == pytest.approx(raw["clip_level"][m]["accuracy"], abs=1e-4)
        assert cm["balanced_accuracy"] == pytest.approx(raw["clip_level"][m]["balanced_accuracy"], abs=1e-4)
        assert set(cm["per_class_recall"]) == set(d["labels"])
        assert len(cm["confusion"]) == 5 and all(len(r) == 5 for r in cm["confusion"])
        assert sum(map(sum, cm["confusion"])) == raw["clip_level"][m]["n"]
    assert d["window_level"]["full"]["accuracy"] == pytest.approx(raw["window_level_full"]["accuracy"], abs=1e-4)
    assert d["n_train_subjects"] == raw["meta"]["n_train_subjects"] and d["n_test_subjects"] == raw["meta"]["n_test_subjects"]
    if (config.MODELS_DIR / "eval_before_round2.json").exists():
        assert d["before"]["clip_level"]["model_full"]["accuracy"] is not None


def test_api_eval_missing_and_no_before(tmp_path):
    assert server.build_eval(tmp_path) == {"available": False}
    (tmp_path / "eval.json").write_text(json.dumps({"clip_level": {"model_full": {"accuracy": 0.5, "labels": ["rest", "pinch"]}}, "meta": {}}))
    d = server.build_eval(tmp_path)
    assert d["available"] and "before" not in d and d["clip_level"]["model_emg_only"] is None and d["labels"] == ["rest", "pinch"]
