"""Gesture tests (run: .venv/bin/python tests/test_gestures.py). Needs models/ from `python -m mirage.gestures`."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from mirage import features as F, gestures as G
from mirage.dsp import SemgPipeline, IDLE_MV, GAINS_DEFAULT


def test_features_basic():
    assert len(F.FEATURE_NAMES) == F.N_FEATURES == len(set(F.FEATURE_NAMES))
    x = np.random.default_rng(0).standard_normal((3000, 2)) * 3
    v = F.window_features(x, None, None)
    assert v.shape == (F.N_FEATURES,) and np.isfinite(v).all()
    assert np.all(v[F.IMU_IDX] == 0)
    v2 = F.window_features(x * 10, None, None)      # no rest_ref: self-normalising -> scale invariant
    assert np.allclose(v[F.EMG_IDX][:8], v2[F.EMG_IDX][:8], atol=1e-6)
    ref = F.make_rest_ref(x)
    a = F.window_features(x, None, ref); b = F.window_features(x * 5, None, ref)
    assert F.feat(b, "ch0_lr_mean") - F.feat(a, "ch0_lr_mean") == np.float64(np.log(5)) or abs(F.feat(b, "ch0_lr_mean") - F.feat(a, "ch0_lr_mean") - np.log(5)) < 1e-9
    print(f"\nfeatures: {F.N_FEATURES} ({len(F.EMG_IDX)} EMG + {len(F.IMU_IDX)} IMU), WINDOW_S={F.WINDOW_S}, HOP_S={F.HOP_S}")


def test_train_live_consistency():
    """Features of a sim clip window: (a) training path (one-shot pipeline) == (b) live path (mV chunks of odd size -> pipeline -> engine buffers)."""
    rows = G.read_manifest()
    r = [x for x in rows if x["source"] == "hold_and_drag"][3]
    path = os.path.join(G.DATASET_DIR, r["file"])
    f, imu, d = G.load_clip(path)
    mv, imu_live = G.sim_to_live_units(d["emg_volts"], d["accel"], d["gyro"])
    ref = F.make_rest_ref(f[1000:2800])
    p = SemgPipeline(); outs = []
    i = 0; k = 0
    sizes = [37, 211, 1, 500, 123]
    while i < len(mv):
        m = sizes[k % 5]; k += 1
        outs.append(p.process(mv[i:i + m])["filt_uV"]); i += m
    f_live = np.concatenate(outs)
    assert np.max(np.abs(f_live - f)) < 1e-6
    W = int(F.WINDOW_S * G.FS); e = 4000
    v_train = F.window_features(f[e - W:e], imu[int(e / 20 - 150):int(e / 20)], ref, G.FS, 100.0)
    # live engine with the same rest_ref
    eng = G.GestureEngine(None); eng.rest_ref = ref
    captured = {}
    orig = F.window_features
    def spy(*a, **kw):
        v = orig(*a, **kw); captured.setdefault("v", []).append((len(captured.get("v", [])), v)); return v
    G.F.window_features = spy
    try:
        n = 200
        for j in range(0, e, n):
            eng.push(f_live[j:j + n], imu[j // 20:(j + n) // 20], imu_fs=100.0)
    finally:
        G.F.window_features = orig
    v_live = captured["v"][-1][1]       # window ending at e
    err = np.max(np.abs(v_live - v_train))
    print(f"\ntrain-path vs live-path feature vector max abs diff: {err:.2e}")
    assert err < 1e-6


def synth_gesture_stream(seed=0, fs=2000):
    """rest 6 s | pinch 0.4 s | rest 2 | hold 2.5 s | rest 2 | fist 2 s | rest 2 | drag 2.5 s (gyro on) | rest 2 ; EMG ratio levels 1/3/3/10/4.
    returns filt_uV [N,2] (already filtered-band noise), imu [M,6] @100 Hz (g, deg/s), truth segments"""
    from scipy import signal
    r = np.random.default_rng(seed)
    segs = [("rest", 6, 1), ("pinch", 0.4, 3), ("rest", 2, 1), ("hold", 2.5, 3), ("rest", 2, 1), ("fist", 2, 10), ("rest", 2, 1), ("drag", 2.5, 4), ("rest", 2, 1)]
    sos = signal.butter(2, [30, 400], "band", fs=fs, output="sos")
    X, I, truth = [], [], []
    for lab, dur, lvl in segs:
        n = int(dur * fs)
        x = signal.sosfilt(sos, r.standard_normal((n, 2)), axis=0)
        x = x / x.std() * 3.0 * lvl
        X.append(x)
        m = int(dur * 100)
        gyr = r.standard_normal((m, 3)) * (60 if lab == "drag" else 3)
        acc = np.tile([0, 0, 1.0], (m, 1)) + r.standard_normal((m, 3)) * 0.01
        I.append(np.hstack([acc, gyr]))
        truth.append((lab, dur))
    return np.vstack(X), np.vstack(I), truth


def label_at(truth, t):
    s = 0
    for lab, d in truth:
        if t < s + d:
            return lab
        s += d
    return truth[-1][0]


def test_fallback_thresholds():
    f, imu, truth = synth_gesture_stream()
    eng = G.GestureEngine(None)
    assert eng.mode == "threshold"
    eng.calibrate_rest(f[2000:10000])
    pin, rst = f[12000:12800], f[2000:3000]      # the 0.4 s synthetic pinch (t=6.0-6.4 s) three times with rest between, like the live flow
    eng.calibrate_pinch([pin, rst, pin, rst, pin])
    print("thresholds:", {k: round(v, 2) for k, v in eng.thr.items()}, "pinch_ref", {k: (round(v, 2) if not isinstance(v, list) else v) for k, v in eng.pinch_ref.items()})
    outs = G.run_engine_on_clip(eng, f, imu)
    seen = {}
    for o in outs:
        lab = label_at(truth, o["t"] - 0.3)      # tolerate ~0.3 s decision lag
        seen.setdefault(lab, []).append(o["label"])
    summ = {k: {l: v.count(l) for l in set(v)} for k, v in seen.items()}
    print("\nfallback label counts per true segment:", summ)
    assert seen["rest"].count("rest") / len(seen["rest"]) > 0.85
    assert "fist" in seen["fist"] and "hold" in seen["hold"] and "drag" in seen["drag"]
    assert all(set(o["probs"]) == set(G.LABELS) and abs(sum(o["probs"].values()) - 1) < 1e-6 for o in outs)


def test_engine_chunk_invariance():
    f, imu, _ = synth_gesture_stream(1)
    res = []
    for n in (100, 37, 400, 2000):
        eng = G.GestureEngine(G.MODEL_PATH if os.path.exists(G.MODEL_PATH) else None)
        eng.calibrate_rest(f[2000:10000])
        outs = []
        for i in range(0, len(f), n):
            outs += eng.push(f[i:i + n], imu[i // 20:(i + n) // 20], imu_fs=100.0)
        res.append([(o["t"], o["label"]) for o in outs])
    for r in res[1:]:
        m = min(len(r), len(res[0]))
        assert r[:m] == res[0][:m]
    print(f"\nengine chunk-size invariance OK ({len(res[0])} decisions, mode={eng.mode})")


def test_model_eval():
    ev = json.load(open(os.path.join(ROOT, "models", "eval.json")))
    w, c = ev["window_level_full"], ev["clip_level"]["model_full"]
    print(f"\nheld-out ({ev['meta']['n_test_subjects']} subjects, disjoint from {ev['meta']['n_train_subjects']} training subjects):")
    print(f"  window-level acc {w['accuracy']:.3f} (balanced {w['balanced_accuracy']:.3f}); clip-level acc {c['accuracy']:.3f} (balanced {c['balanced_accuracy']:.3f})")
    print("  clip per-class recall:", {k: round(v, 2) for k, v in c["per_class_recall"].items()})
    assert c["accuracy"] > 0.5 and w["accuracy"] > ev["window_majority_baseline_acc"]
    eng = G.GestureEngine(G.MODEL_PATH)
    assert eng.mode == "model"
    assert G.GestureEngine("/nonexistent/model.joblib").mode == "threshold"      # missing file -> fallback, no crash


if __name__ == "__main__":
    test_features_basic(); test_train_live_consistency(); test_fallback_thresholds()
    test_engine_chunk_invariance()
    if os.path.exists(os.path.join(ROOT, "models", "eval.json")):
        test_model_eval()
    print("\nALL GESTURE TESTS PASSED")
