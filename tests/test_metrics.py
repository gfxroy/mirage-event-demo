"""Metrics tests (run: .venv/bin/python tests/test_metrics.py)."""
import os, sys
import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mirage.dsp import SemgPipeline, IDLE_MV, GAINS_DEFAULT
from mirage.metrics import HealthMetrics
from mirage import features as F

FS = 2000
G = GAINS_DEFAULT


def to_mV(u, ch):
    return IDLE_MV + u * G[ch] / 1000.0


def run(u0, u1, metrics, pipe=None, chunk=100, with_mv=True):
    pipe = pipe or SemgPipeline()
    for i in range(0, len(u0), chunk):
        mv = np.stack([to_mV(u0[i:i + chunk], 0), to_mV(u1[i:i + chunk], 1)], axis=1)
        o = pipe.process(mv)
        metrics.push(o["filt_uV"], o["raw_uV"], mv if with_mv else None)
    return pipe


def shaped_noise(n, cutoff_hz, rms, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n + 500)
    sos = signal.butter(4, cutoff_hz, "low", fs=FS, output="sos")
    y = signal.sosfilt(sos, x)[500:]
    sos2 = signal.butter(2, 25, "high", fs=FS, output="sos")
    y = signal.sosfilt(sos2, y)
    return y / y.std() * rms


def make_fatigue(dur_s=70, f_start=180.0, f_end=100.0, rms=60.0, seed=0):
    """EMG-like noise whose spectrum is a low-pass with cutoff sliding f_start -> f_end (median freq falls)."""
    out = []
    n_seg = int(dur_s)
    for k in range(n_seg):
        fc = f_start + (f_end - f_start) * k / max(n_seg - 1, 1)
        out.append(shaped_noise(FS, fc, rms, seed + k))
    return np.concatenate(out)


def calibrated_metrics(rest_rms=3.0):
    m = HealthMetrics()
    p = SemgPipeline()
    rest = shaped_noise(4 * FS, 300, rest_rms, 99)
    pr = SemgPipeline().process(np.stack([to_mV(rest, 0), to_mV(rest, 1)], axis=1))["filt_uV"][FS:]
    m.set_calibration(rest_ref=F.make_rest_ref(pr), pinch_ref=dict(cb_level=6.0))
    return m


def test_fatigue_falling():
    x = make_fatigue(70, 180, 100)
    m = calibrated_metrics()
    run(x, x, m)
    s = m.snapshot()
    fa = s["fatigue"]
    mdfs = [h for _, h in fa["mdf_history"]]
    print(f"\nfatigue synthetic: MDF {mdfs[0]:.0f} -> {mdfs[-1]:.0f} Hz, slope {fa['slope_hz_per_min']:.1f} Hz/min, trend {fa['trend']}, "
          f"n points {len(fa['mdf_history'])}, median_freq_hz now {s['median_freq_hz']}")
    assert fa["trend"] == "falling" and fa["slope_hz_per_min"] < -10
    # steady spectrum -> stable
    y = np.concatenate([shaped_noise(FS, 150, 60, 500 + k) for k in range(70)])
    m2 = calibrated_metrics(); run(y, y, m2)
    f2 = m2.snapshot()["fatigue"]
    print(f"fatigue control (constant spectrum): slope {f2['slope_hz_per_min']:.2f} Hz/min, trend {f2['trend']}")
    assert f2["trend"] == "stable"
    # too short -> insufficient
    m3 = calibrated_metrics(); run(y[:4 * FS], y[:4 * FS], m3)
    assert m3.snapshot()["fatigue"]["trend"] == "insufficient_data"
    assert HealthMetrics().snapshot()["fatigue"]["trend"] == "insufficient_data"
    print("fatigue short/empty -> insufficient_data OK")


def test_quality_hum_snr_activation():
    n = 6 * FS
    t = np.arange(n) / FS
    quiet = shaped_noise(n, 300, 3.0, 1)
    m = calibrated_metrics()
    run(quiet, quiet, m)
    s = m.snapshot()
    print(f"\nrest: quality {s['quality']} hum {np.round(s['hum_uV'],1)} activation {s['activation']:.2f} snr_db {np.round(s['snr_db'],1)} rms {np.round(s['rms_uV'],1)}")
    assert s["quality"] == "GOOD" and s["activation"] < 0.15
    # active burst: 6 uV -> 40 uV rms on ch0 only for the last 2 s
    act = quiet.copy(); act[-2 * FS:] = shaped_noise(2 * FS, 300, 40.0, 7)
    m = calibrated_metrics(); run(act, quiet, m)
    s = m.snapshot()
    print(f"active ch0: activation {s['activation']:.2f} snr_db {np.round(s['snr_db'],1)} rms {np.round(s['rms_uV'],1)}")
    assert s["activation"] > 0.5 and s["snr_db"][0] > 15 and s["snr_db"][1] < 5
    # hum levels vs judge thresholds
    for amp, want in ((5, "GOOD"), (25, "CHECK"), (80, "BAD")):
        h = quiet + amp * np.sin(2 * np.pi * 50 * t)
        m = calibrated_metrics(); run(h, h, m)
        s = m.snapshot()
        print(f"hum {amp:3d} uV injected -> reported {np.round(s['hum_uV'],1)} quality {s['quality']} ({s['quality_why']})")
        assert s["quality"] == want, (amp, s["quality"])
    # DC offset / clipping from the ADC mV
    pipe = SemgPipeline(); m = calibrated_metrics()
    for i in range(0, n, 100):
        mv = np.full((100, 2), 1990.0) + quiet[i:i + 100, None] * np.array(G) / 1000.0
        o = pipe.process(mv); m.push(o["filt_uV"], o["raw_uV"], mv)
    s = m.snapshot()
    print(f"idle 1990 mV -> quality {s['quality']} ({s['quality_why']})")
    assert s["quality"] == "BAD"


if __name__ == "__main__":
    test_fatigue_falling(); test_quality_hum_snr_activation()
    print("\nALL METRICS TESTS PASSED")
