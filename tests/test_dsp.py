"""DSP tests (run: .venv/bin/python -m pytest -s tests/test_dsp.py  or  .venv/bin/python tests/test_dsp.py)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mirage.dsp import SemgPipeline, IDLE_MV, GAINS_DEFAULT

FS = 2000
G = GAINS_DEFAULT


def to_mV(uV, ch=0):
    """electrode uV [N] -> mV at ADC pin on channel ch (+1650 mV idle)."""
    return IDLE_MV + uV * G[ch] / 1000.0


def two_ch(u0, u1):
    return np.stack([to_mV(u0, 0), to_mV(u1, 1)], axis=1)


def emg_like(n, rms_uV=40.0, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n + 400)
    from scipy import signal
    sos = signal.butter(2, [30, 400], "band", fs=FS, output="sos")
    y = signal.sosfilt(sos, x)[400:]
    return y / y.std() * rms_uV


def amp(x):
    """sine amplitude by projection on a long steady-state segment (least squares at known f handled by caller)."""
    return x


def tone_gain_db(f, amp_uV=100.0, ch=0, dur=6.0):
    t = np.arange(int(dur * FS)) / FS
    u = amp_uV * np.sin(2 * np.pi * f * t)
    z = np.zeros_like(u)
    p = SemgPipeline()
    out = p.process(two_ch(u, z) if ch == 0 else two_ch(z, u))
    y = out["filt_uV"][:, ch][-2 * FS:]
    tt = t[-2 * FS:]
    # projection amplitude at f
    a = 2 * np.abs(np.sum(y * np.exp(-2j * np.pi * f * tt))) / len(y)
    return 20 * np.log10(a / amp_uV + 1e-12)


def test_hum_attenuation():
    print("\nHum attenuation (tone alone, steady state, filt vs raw):")
    res = {}
    for f in (50.0, 100.0, 150.0):
        g = tone_gain_db(f)
        res[f] = g
        print(f"  {f:5.0f} Hz: {g:7.1f} dB")
        assert g < -30, (f, g)
    print("Mains drift (+-0.3 Hz off nominal), 2x Q=15 notches:")
    for f in (49.7, 50.3, 99.4, 100.6, 149.1, 150.9):
        g = tone_gain_db(f)
        print(f"  {f:6.1f} Hz: {g:7.1f} dB")
        assert g < -20, (f, g)
    # also inside realistic EMG: 200 uV hum on top of 40 uV rms EMG
    n = 8 * FS
    t = np.arange(n) / FS
    emg = emg_like(n)
    hum = 200 * np.sin(2 * np.pi * 50.2 * t) + 80 * np.sin(2 * np.pi * 100.4 * t + 1) + 40 * np.sin(2 * np.pi * 150.6 * t + 2)   # mains 0.2 Hz high
    p = SemgPipeline()
    o_h = p.process(two_ch(emg + hum, emg))
    p2 = SemgPipeline()
    o_c = p2.process(two_ch(emg, emg))
    seg = slice(3 * FS, None)
    resid = o_h["filt_uV"][seg, 0] - o_c["filt_uV"][seg, 0]
    hum_rms_in = np.sqrt(np.mean(hum[seg] ** 2))
    print(f"  hum+EMG: injected hum rms {hum_rms_in:.1f} uV -> residual rms {resid.std():.2f} uV "
          f"({20*np.log10(resid.std()/hum_rms_in):.1f} dB); EMG rms in clean filt {o_c['filt_uV'][seg,0].std():.1f} uV")
    assert resid.std() < 0.08 * hum_rms_in
    print(f"  hum_uV reported on raw (true 200 uV): {o_h['hum_uV'][0]:.1f} uV; clean channel: {o_h['hum_uV'][1]:.2f} uV")
    assert 190 < o_h["hum_uV"][0] < 210
    assert o_h["hum_uV"][1] < 3
    return res


def test_passband_gain():
    print("\nPassband gain (filt/raw):")
    for f, lo, hi in ((60, -3, 1), (80, -1, 1), (125, -1, 1), (175, -1, 1), (230, -1, 1), (330, -1, 1), (370, -3, 0.5)):
        g = tone_gain_db(f)
        print(f"  {f:4d} Hz: {g:6.2f} dB")
        assert lo < g < hi, (f, g)
    for f in (5.0, 600.0):
        g = tone_gain_db(f)
        print(f"  stopband {f:5.0f} Hz: {g:6.1f} dB")
        assert g < -15


def test_raw_is_dc_removed_only():
    n = 3 * FS
    emg = emg_like(n, seed=3)
    p = SemgPipeline()
    out = p.process(two_ch(emg + 7.0, emg))      # 7 uV offset
    r = out["raw_uV"][:, 0]
    # raw must equal input minus a slow DC estimate: after warm-up it matches input-offset to within a few uV
    assert abs(np.mean(r[-FS:]) - np.mean(emg[-FS:])) < 4
    print(f"\nraw DC check: mean(raw last 1s)={np.mean(r[-FS:]):.2f} uV, mean(input emg)={np.mean(emg[-FS:]):.2f} uV")
    # raw keeps the hum fully
    t = np.arange(n) / FS
    h = 100 * np.sin(2 * np.pi * 50 * t)
    out = SemgPipeline().process(two_ch(h, h))
    assert 95 < out["raw_uV"][-FS:, 0].std() * np.sqrt(2) < 105


def test_chunk_invariance():
    n = 6 * FS
    r = np.random.default_rng(5)
    t = np.arange(n) / FS
    u0 = emg_like(n, seed=1) + 150 * np.sin(2 * np.pi * 50 * t)
    u1 = emg_like(n, seed=2) + 50 * np.sin(2 * np.pi * 50 * t) + 400.0   # dc offset
    x = two_ch(u0, u1)
    ref = SemgPipeline().process(x)
    worst = 0.0
    for sizes in ([1] * 0 + [50], [37], [1, 3, 500, 17, 2000], [4000]):
        p = SemgPipeline()
        outs = {"raw_uV": [], "filt_uV": []}
        i, k = 0, 0
        last = None
        while i < n:
            m = sizes[k % len(sizes)]
            k += 1
            o = p.process(x[i:i + m])
            outs["raw_uV"].append(o["raw_uV"]); outs["filt_uV"].append(o["filt_uV"]); last = o
            i += m
        for key in outs:
            d = np.max(np.abs(np.concatenate(outs[key]) - ref[key]))
            worst = max(worst, d)
            assert d < 1e-6, (sizes, key, d)
        assert np.allclose(last["hum_uV"], ref["hum_uV"], atol=1e-6)
    # one sample at a time over a short stretch
    p = SemgPipeline(); a = []
    for i in range(3000):
        a.append(p.process(x[i:i + 1])["filt_uV"])
    d = np.max(np.abs(np.concatenate(a) - ref["filt_uV"][:3000]))
    worst = max(worst, d)
    assert d < 1e-6
    print(f"\nchunk invariance: max |chunked - one-shot| = {worst:.2e} uV (sizes 1, 37, 50, mixed, 4000)")


def test_reset_and_causality():
    n = 2 * FS
    u = emg_like(n, seed=9)
    x = two_ch(u, u)
    p = SemgPipeline(); a = p.process(x)["filt_uV"]; p.reset(); b = p.process(x)["filt_uV"]
    assert np.array_equal(a, b)
    # causality: changing future samples must not change past output
    y = x.copy(); y[n // 2:] += 500
    c = SemgPipeline().process(y)["filt_uV"]
    assert np.array_equal(a[: n // 2], c[: n // 2])


def test_dc_step_tolerance():
    """Idle at 1960 mV (bad contact) must not blow up filt output after warm-up."""
    n = 4 * FS
    x = np.full((n, 2), 1960.0)
    out = SemgPipeline().process(x)
    assert np.abs(out["filt_uV"]).max() < 1e-6


if __name__ == "__main__":
    test_hum_attenuation(); test_passband_gain(); test_raw_is_dc_removed_only()
    test_chunk_invariance(); test_reset_and_causality(); test_dc_step_tolerance()
    print("\nALL DSP TESTS PASSED")
