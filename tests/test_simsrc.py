"""Tests for mirage.simsrc [AGENT B]: cache contents, SimStreamer units/hum/sequence/continuity/sync, bench2ch round trip.
Run: event_demo/.venv/bin/python -m pytest tests/test_simsrc.py -q   (needs the cache: python -m mirage.simsrc build)"""
import sys
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mirage import simsrc as S                      # noqa: E402

pytestmark = pytest.mark.skipif(len(S.cache_index()) == 0, reason="sim cache not built")
GAINS = S.default_gains()


def _run(streamer, seconds, dt=0.05):
    chunks, t = [], streamer._n_emg / 2000.0
    t_stop = t + seconds
    while t < t_stop - 1e-9:
        c = streamer.pull(dt)
        chunks.append(c)
        t = c["t_end"]
    return chunks


def test_gains_come_from_bench_check():
    assert GAINS == (298.0, 1850.0)


def test_cache_has_all_classes_and_keys():
    classes = {}
    for p in S.cache_index():
        z = np.load(p, allow_pickle=False)
        for k in ("emg_V", "imu_accel", "imu_gyro", "joint_positions", "wrist_rot", "label"):
            assert k in z.files, (p, k)
        assert z["emg_V"].shape[0] == 2 and z["emg_V"].shape[1] == 10000
        assert z["imu_accel"].shape == (500, 3) and z["joint_positions"].shape == (500, 21, 3) and z["wrist_rot"].shape == (500, 3, 3)
        classes.setdefault(str(z["sim_class"]), set()).add(str(z["label"]))
    assert set(classes) == set(S.SIM_CLASSES)
    assert classes["hold_and_drag"] == {"drag"} and classes["move"] == {"rest"} and classes["rest"] == {"rest"}


def test_stream_shapes_dc_and_exact_counts():
    s = S.SimStreamer(add_hum=False, seed=3)
    s.start("auto")
    ch = _run(s, 10.0, 0.05)
    assert all(c["emg_mV"].shape == (100, 2) and c["emg_mV"].dtype == np.float32 for c in ch)
    assert all(c["imu"].shape == (5, 6) and c["imu"].dtype == np.float32 for c in ch)
    E = np.vstack([c["emg_mV"] for c in ch])
    assert E.shape == (20000, 2)
    assert np.all(np.abs(E.mean(0) - 1650) < 20), E.mean(0)
    assert np.all((E >= 0) & (E <= 3300))
    # odd chunk sizes: totals still exact (no drift)
    s2 = S.SimStreamer(seed=3); s2.start("auto")
    n_e = n_i = 0
    for dt in [0.033] * 100:
        c = s2.pull(dt); n_e += len(c["emg_mV"]); n_i += len(c["imu"])
    assert n_e == round(3.3 * 2000) and n_i == round(3.3 * 100)
    g_norm = np.linalg.norm(np.vstack([c["imu"] for c in ch])[:, :3], axis=1).mean()
    assert 0.8 < g_norm < 1.3, g_norm                                                # accel in g (not m/s^2)


def test_hum_amplitude_matches_documentation():
    hum_uV = 10.0
    a = S.SimStreamer(add_hum=False, seed=5); b = S.SimStreamer(add_hum=True, hum_uV=hum_uV, seed=5)
    a.start("rest"); b.start("rest")
    Ea = np.vstack([c["emg_mV"] for c in _run(a, 4.0)]); Eb = np.vstack([c["emg_mV"] for c in _run(b, 4.0)])
    d = (Eb - Ea).astype(np.float64)                                              # pure injected hum (mV at pin)
    n = len(d)
    f = np.fft.rfftfreq(n, 1 / 2000)
    F = np.abs(np.fft.rfft(d * np.hanning(n)[:, None], axis=0)) / (np.hanning(n).sum() / 2)
    for ch in (0, 1):
        k50 = np.argmin(np.abs(f - 50))
        amp_uV = F[k50 - 1:k50 + 2, ch].max() / GAINS[ch] * 1000
        assert abs(amp_uV - hum_uV) < 0.05 * hum_uV, (ch, amp_uV)
        k150 = np.argmin(np.abs(f - 150))
        assert abs(F[k150 - 1:k150 + 2, ch].max() / GAINS[ch] * 1000 - 0.15 * hum_uV) < 0.1 * hum_uV


def test_auto_cycle_sequence_and_labels():
    s = S.SimStreamer(add_hum=True, seed=1)
    s.start("auto")
    labs = [c["truth_label"] for c in _run(s, 26.0)]
    seq = [l for i, l in enumerate(labs) if i == 0 or labs[i - 1] != l]
    order = [l for l in seq if l != "rest"]
    assert order[:4] == ["pinch", "hold", "fist", "drag"], seq
    assert seq[0] == "rest"


def test_set_gesture_fixed_and_switch():
    s = S.SimStreamer(seed=2)
    s.start("fist")
    labs = [c["truth_label"] for c in _run(s, 6.0)]
    assert set(labs) <= {"rest", "fist"} and "fist" in labs
    s.set_gesture("drag")
    labs = [c["truth_label"] for c in _run(s, 6.0)]
    assert "drag" in labs and "fist" not in labs[40:]
    s.stop()
    assert not s.running


def test_continuity_no_jumps():
    s = S.SimStreamer(add_hum=False, seed=1)
    s.start("auto")
    ch = _run(s, 24.0)
    E = np.vstack([c["emg_mV"] for c in ch]).astype(np.float64)
    dE = np.abs(np.diff(E, axis=0))
    # a cross-fade must not create a step much larger than the clips' own sample-to-sample variation
    assert dE.max() < 12 * np.median(dE, axis=0).max() + 200, (dE.max(0), np.median(dE, axis=0))
    J = np.stack([c["pose"]["joints"] for c in ch])                                # one pose per 50 ms chunk
    step = np.linalg.norm(np.diff(J, axis=0), axis=2).max()                        # largest joint move per 50 ms (metres)
    assert step < 0.08, step            # clips themselves reach 0.071 m per 50 ms (fist fingers); a cross-fade must not exceed that much
    R = np.stack([c["pose"]["rot"] for c in ch]).astype(np.float64)
    assert np.abs(np.linalg.det(R) - 1).max() < 1e-3
    rel = np.einsum("tij,tkj->tik", R[1:], R[:-1])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert ang.max() < 45, ang.max()                                               # wrist rotation per 50 ms


def test_emg_imu_pose_come_from_same_clip_frames():
    """First segment has no cross-fade: its EMG/IMU/pose must equal one cached clip slice at the SAME frame offset."""
    s = S.SimStreamer(add_hum=False, seed=4)
    s.start("pinch")
    seg = s._info
    c = s.pull(0.25)                                                               # 500 EMG samples, 25 IMU frames
    clip = S.Clip([p for p in S.cache_index() if p.name == f"{seg[0]}_s{seg[1]:03d}_r{seg[2]}.npz"][0])
    v = (c["emg_mV"].astype(np.float64) - 1650) / np.asarray(GAINS) / 1000          # volts at electrode
    x = clip.emg_V[0].astype(np.float64)
    # find the offset: EMG equals the clip at sample f0*20 (up to float32/mV rounding)
    best = None
    for f0 in range(0, clip.n_frames - 25):
        err = np.abs(x[f0 * 20:f0 * 20 + 500] - v[:, 0]).max()
        if best is None or err < best[0]:
            best = (err, f0)
    err, f0 = best
    assert err < 1e-9, err                                                         # float32 -> mV exact to well below 1 nV
    np.testing.assert_allclose(c["imu"], clip.imu[f0:f0 + 25], atol=1e-6)
    j = clip.P0[f0 + 24][None] + clip.local[f0 + 24] @ clip.R[f0 + 24].T
    np.testing.assert_allclose(c["pose"]["joints"], j, atol=1e-5)
    np.testing.assert_allclose(c["pose"]["rot"], clip.R[f0 + 24], atol=1e-6)


def _roundtrip(emg, split_seed=0):
    bc = S._bench_check()
    enc = S.Bench2chEncoder(seq0=7, t0_us=5_000_000)
    blob = S.info_frame() + enc.push(emg)
    P = bc.Parser()
    rng = np.random.default_rng(split_seed)
    out, i = [], 0
    while i < len(blob):
        n = int(rng.integers(1, 700)); out += P.feed(blob[i:i + n]); i += n
    return bc, P, out, enc


def test_bench2ch_roundtrip_with_real_parser():
    s = S.SimStreamer(add_hum=True, seed=1)
    s.start("auto")
    E = np.vstack([c["emg_mV"] for c in _run(s, 10.0, 0.05)])
    bc, P, out, enc = _roundtrip(E)
    assert P.bad_crc == 0 and P.junk == 0
    assert out[0][0] == 3 and out[0][1].decode().startswith("pong bench2ch")
    frames = [bc.decode_data(pl) for typ, pl in out if typ == 1]
    assert len(frames) == 400 and all(f["n"] == 50 for f in frames)
    assert [f["seq"] for f in frames] == list(range(7, 407))
    assert all(f["t_us"] == 5_000_000 + f["seq"] * 25000 for f in frames)
    S_ = np.vstack([f["s"] for f in frames])
    np.testing.assert_array_equal(S_, np.rint(E))
    assert np.abs(S_ - E).max() <= 0.5 + 1e-6
    # the reference assemble() recovers fs = 2000 from the frame clock
    seg = bc.assemble(dict(frames=frames, host=[0.025 * k for k in range(len(frames))], marks=[("rest", 0.0, 10.0)], bad_crc=0, junk=0))
    assert abs(seg["fs"] - 2000) < 1 and seg["lost_frames"] == 0


def test_bench2ch_remainder_carry_and_corruption_detected():
    bc = S._bench_check()
    E = np.full((130, 2), 1650.0)
    blob, nfr, used = S.frames_as_bench2ch(E)
    assert nfr == 2 and used == 100
    enc = S.Bench2chEncoder()
    b1 = enc.push(E[:70]); b2 = enc.push(E[70:])
    assert len(b1) == len(blob) // 2 and len(b2) == len(blob) // 2                 # 70 -> 1 frame, +60 -> 1 more (carry of 20)
    bad = bytearray(blob); bad[20] ^= 0xFF                                         # deliberately broken frame must FAIL the CRC
    P = bc.Parser(); out = P.feed(bytes(bad))
    assert P.bad_crc >= 1 and len([1 for t, _ in out if t == 1]) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
