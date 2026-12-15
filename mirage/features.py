"""features.py - window features shared by training (sim npz) and live use.

window_features(filt_uV[W,2], imu[M,6]|None, rest_ref=dict|None, fs=2000, imu_fs=100) -> 1-D float64 vector (len FEATURE_NAMES).

Inputs are in the live units of INTERFACE.md: filt_uV electrode-referred microvolts (output of dsp.SemgPipeline),
imu = ax,ay,az in g and gx,gy,gz in deg/s.

Amplitude normalisation: EMG envelope features are *ratios to the calibrated rest level*,
    r[c,k] = rms_100ms_frame[c,k] / rest_ref["rms_uV"][c]
and are used as log(r), so sim and real recordings with different absolute scale become comparable.
rest_ref = make_rest_ref(filt chunks) = per-channel MEDIAN of 100 ms frame RMS (uV) during relaxed rest.
If rest_ref is None the reference is estimated from the window itself (20th percentile of its frame RMS, floor 0.5 uV).
All other EMG features (spectral shape fractions, mean/median frequency, kurtosis) are amplitude-free.

IMU absent (bench2ch has no IMU): the IMU block is filled with 0 and the engine uses an EMG-only model
(columns EMG_IDX); IMU_IDX are the imu_* columns.
"""
from __future__ import annotations

import numpy as np
from scipy import signal, stats

FS = 2000
WINDOW_S = 1.5          # analysis window
HOP_S = 0.1             # live decision rate
FRAME_S = 0.1           # envelope frame length
ACT_THR_LOW = 1.35      # frame "active" if combined ratio to rest > this ...
ACT_THR_HIGH = 2.5      # ... or this (stricter)
MIN_REST_UV = 0.3       # floor on a rest reference (avoid divide by ~0)

_BANDS = ((20, 60), (60, 120), (120, 250), (250, 450))


def frame_rms(x, fs=FS, frame_s=FRAME_S):
    """x [N] or [N,C] -> RMS per non-overlapping frame, aligned to the END of x. shape [K] or [K,C]."""
    x = np.asarray(x, float)
    n = int(round(frame_s * fs))
    k = x.shape[0] // n
    if k == 0:
        return np.zeros((0,) + x.shape[1:])
    y = x[x.shape[0] - k * n:]
    y = y.reshape((k, n) + x.shape[1:])
    return np.sqrt(np.mean(y ** 2, axis=1))


def make_rest_ref(filt_uV, fs=FS):
    """Rest calibration: filt_uV [N,2] (or a list of such arrays) recorded while relaxed -> rest_ref dict.
    rms_uV = per-channel median 100 ms frame RMS (robust to a few twitches); also stores mad."""
    if isinstance(filt_uV, (list, tuple)):
        filt_uV = np.concatenate([np.asarray(a, float) for a in filt_uV], axis=0)
    fr = frame_rms(filt_uV, fs)
    if fr.shape[0] < 3:
        return None
    med = np.median(fr, axis=0)
    mad = np.median(np.abs(fr - med), axis=0) * 1.4826
    return dict(rms_uV=[float(max(m, MIN_REST_UV)) for m in med], mad_uV=[float(m) for m in mad], n_frames=int(fr.shape[0]))


def _runs(mask):
    """longest run of True, trailing run of True, trailing run of False, number of rising edges."""
    m = np.asarray(mask, bool)
    longest = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    end_true = 0
    for v in m[::-1]:
        if v:
            end_true += 1
        else:
            break
    end_false = 0
    for v in m[::-1]:
        if not v:
            end_false += 1
        else:
            break
    edges = int(np.sum(m[1:] & ~m[:-1])) + int(m[0]) if len(m) else 0
    return longest, end_true, end_false, edges


def _spectral(x, fs):
    """x [W] -> (mean freq, median freq, band fractions[4]) over 20-450 Hz using Welch (nperseg 512)."""
    nper = min(512, len(x))
    f, p = signal.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, detrend="constant")
    sel = (f >= 20) & (f <= 450)
    f, p = f[sel], p[sel]
    tot = p.sum()
    if tot <= 0:
        return 0.0, 0.0, [0.25] * 4
    mnf = float((f * p).sum() / tot)
    cs = np.cumsum(p)
    mdf = float(f[np.searchsorted(cs, cs[-1] / 2.0)])
    bands = [float(p[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in _BANDS]
    return mnf, mdf, bands


def median_freq(x, fs=FS):
    """median frequency (Hz) of x over 20-450 Hz (Welch). Used by metrics.py too."""
    return _spectral(np.asarray(x, float), fs)[1]


def _names():
    n = []
    for c in (0, 1):
        n += [f"ch{c}_{s}" for s in ("lr_mean", "lr_max", "lr_min", "lr_med", "lr_last3", "lr_first3", "lr_slope", "lr_std",
                                     "act_frac", "mnf", "mdf", "band0", "band1", "band2", "band3", "kurt")]
    n += ["cb_lr_mean", "cb_lr_max", "cb_lr_last3", "cb_lr_p25",
          "cb_act_lo_frac", "cb_act_hi_frac", "cb_run_lo_s", "cb_run_hi_s", "cb_end_lo_s", "cb_end_hi_s",
          "cb_idle_end_s", "cb_edges", "ch_diff_lr", "ch_env_corr"]
    n += ["tk_lr_mean", "tk_lr_max", "tk_lr_last3", "tk_per_pow_max",
          "c50_max_lr", "c50_burst_s", "c50_nbursts", "c50_rise_max", "c50_rise_age_s", "c50_peak_age_s", "c50_fall_max",
          "pk_hf_lf", "pk_mnf", "pk_vs_pinch", "pk_have_pinch"]
    n += ["imu_acc_std_x", "imu_acc_std_y", "imu_acc_std_z", "imu_acc_mag_std", "imu_jerk_mean", "imu_jerk_max",
          "imu_gyr_rms_x", "imu_gyr_rms_y", "imu_gyr_rms_z", "imu_gyr_mag_mean", "imu_gyr_mag_p90", "imu_gyr_mag_max",
          "imu_gyr_mag_first", "imu_gyr_mag_last", "imu_tilt_change_deg", "imu_acc_mag_mean",
          "imu_tap_jerk_z", "imu_tap_gyr_z", "imu_tap_hp_peak", "imu_tap_dt_emg_s"]
    return n


FEATURE_NAMES = _names()
N_FEATURES = len(FEATURE_NAMES)
IMU_IDX = np.array([i for i, n in enumerate(FEATURE_NAMES) if n.startswith("imu_")])
EMG_IDX = np.array([i for i, n in enumerate(FEATURE_NAMES) if not n.startswith("imu_")])
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def feat(vec, name):
    """read one feature by name from a vector."""
    return float(vec[_IDX[name]])


def _imu_features(imu, imu_fs):
    out = np.zeros(16)
    if imu is None:
        return out
    imu = np.asarray(imu, float)
    if imu.ndim != 2 or imu.shape[0] < 5 or imu.shape[1] < 6:
        return out
    a, g = imu[:, :3], imu[:, 3:6]
    amag = np.linalg.norm(a, axis=1)
    jerk = np.linalg.norm(np.diff(a, axis=0), axis=1) * imu_fs         # g/s
    gmag = np.linalg.norm(g, axis=1)
    m = len(imu)
    k = max(2, m // 5)
    a0, a1 = a[:k].mean(0), a[-k:].mean(0)
    cosang = np.clip(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-9), -1, 1)
    third = max(1, m // 3)
    out[:] = [a[:, 0].std(), a[:, 1].std(), a[:, 2].std(), amag.std(), jerk.mean(), jerk.max(),
              np.sqrt(np.mean(g[:, 0] ** 2)), np.sqrt(np.mean(g[:, 1] ** 2)), np.sqrt(np.mean(g[:, 2] ** 2)),
              gmag.mean(), np.percentile(gmag, 90), gmag.max(),
              gmag[:third].mean(), gmag[-third:].mean(), np.degrees(np.arccos(cosang)), amag.mean()]
    return out


FRAME50_S = 0.05


def tkeo(x):
    """Teager-Kaiser energy operator psi[n] = x[n]^2 - x[n-1]*x[n+1] (x [N] or [N,C]); ends padded with the neighbour value.
    Sensitive to short bursts and to frequency (psi ~ A^2 w^2), so it separates a brief weak pinch burst from noise
    better than plain RMS (Kaiser 1990; used in sEMG onset detection, Solnik et al. 2010)."""
    x = np.asarray(x, float)
    psi = np.empty_like(x)
    psi[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    psi[0], psi[-1] = psi[1], psi[-2]
    return psi


def _emg_extra(x, rest, pinch_ref, fs):
    """Short-window pinch features: TKEO energy, 50 ms burst/onset-slope features, band ratio at the burst peak, level vs
    the user's calibrated pinch level.  x [W,2] filtered uV, rest [2] rest rms (uV).  -> list (len 15)."""
    n50 = int(round(FRAME50_S * fs))
    k50 = x.shape[0] // n50
    xs = x[x.shape[0] - k50 * n50:]
    # TKEO per 100 ms frame, normalised by the rest rms^2 -> ratio ~ (level)^2 * freq factor
    ps = tkeo(xs)
    tk = np.maximum(ps.reshape(k50, n50, 2).mean(axis=1), 0.0) / (rest[None, :] ** 2)      # [k50,2]
    tkc = np.log(np.maximum(tk.mean(axis=1), 1e-3))                                         # combined, per 50 ms
    pw = (xs.reshape(k50, n50, 2) ** 2).mean(axis=1) / (rest[None, :] ** 2)
    pwc = np.maximum(pw.mean(axis=1), 1e-3)
    per_pow = float(np.max(np.exp(tkc) / pwc))                                              # tkeo/power ~ (2*pi*f)^2 proxy
    # 50 ms envelope ratio
    r50 = np.sqrt(pwc)                                                                      # combined ratio per 50 ms frame
    lr50 = np.log(r50)
    act = r50 > ACT_THR_LOW
    run, end, idle, edges = _runs(act)
    d = np.diff(lr50)
    # onset slope: biggest rise of a 2-frame (100 ms) smoothed envelope; age = time since it happened
    sm = np.convolve(lr50, np.ones(2) / 2, mode="valid")
    ds = np.diff(sm) if len(sm) > 1 else np.zeros(1)
    i_rise = int(np.argmax(ds)); i_fall = int(np.argmin(ds))
    pk = int(np.argmax(lr50))
    age = lambda i: (k50 - 1 - i) * FRAME50_S
    # spectral shape of ~200 ms around the burst peak (combined channels)
    a, b = max(0, pk * n50 - 2 * n50), min(xs.shape[0], pk * n50 + 3 * n50)
    seg = xs[a:b]
    if seg.shape[0] >= 128:
        nper = min(256, seg.shape[0])
        f, p = signal.welch(seg, fs=fs, nperseg=nper, noverlap=nper // 2, axis=0, detrend="constant")
        p = p.sum(axis=1)
        sel = (f >= 20) & (f <= 450)
        ff, pp = f[sel], p[sel]
        lo, hi = pp[(ff < 120)].sum() + 1e-9, pp[(ff >= 120)].sum() + 1e-9
        hf_lf = float(np.log(hi / lo)); mnf = float((ff * pp).sum() / (pp.sum() + 1e-12))
    else:
        hf_lf, mnf = 0.0, 0.0
    if pinch_ref is not None and pinch_ref.get("cb_level"):
        pvp, have = float(np.max(lr50) - np.log(max(pinch_ref["cb_level"], 1.01))), 1.0
    else:
        pvp, have = 0.0, 0.0
    return [float(np.mean(tkc)), float(np.max(tkc)), float(np.mean(tkc[-3:])), per_pow,
            float(np.max(lr50)), run * FRAME50_S, float(edges), float(ds[i_rise]), age(i_rise), age(pk), float(-ds[i_fall]),
            hf_lf, mnf, pvp, have]


def _imu_tap(imu, imu_fs, t_emg_peak_age):
    """IMU micro-tap at contact: transient in the (high-passed) accelerometer / gyro, as robust z-scores vs the window's own
    median, and its time offset from the EMG burst peak.  imu [M,6] -> [4]."""
    out = np.zeros(4)
    if imu is None:
        return out
    imu = np.asarray(imu, float)
    if imu.ndim != 2 or imu.shape[0] < 8 or imu.shape[1] < 6:
        return out
    a, g = imu[:, :3], imu[:, 3:6]
    jerk = np.linalg.norm(np.diff(a, axis=0), axis=1)
    gm = np.linalg.norm(np.diff(g, axis=0), axis=1)
    mad = lambda v: np.median(np.abs(v - np.median(v))) * 1.4826 + 1e-4
    jz = float((jerk.max() - np.median(jerk)) / mad(jerk))
    gz = float((gm.max() - np.median(gm)) / mad(gm))
    # high-pass the accel magnitude (remove gravity/slow tilt): subtract 0.3 s moving mean
    am = np.linalg.norm(a, axis=1)
    k = max(3, int(0.3 * imu_fs))
    hp = am - np.convolve(am, np.ones(k) / k, mode="same")
    m = len(jerk)
    t_imu_age = (m - 1 - int(np.argmax(jerk))) / imu_fs
    out[:] = [min(jz, 50.0), min(gz, 50.0), float(np.max(np.abs(hp))), min(abs(t_imu_age - t_emg_peak_age), 1.5)]
    return out


def window_features(filt_uV, imu=None, rest_ref=None, fs=FS, imu_fs=100.0, pinch_ref=None):
    """See module docstring. filt_uV [W,2] (W ~ WINDOW_S*fs), imu [M,6] covering the same window or None."""
    x = np.asarray(filt_uV, float)
    fr = frame_rms(x, fs)                       # [K,2]
    K = fr.shape[0]
    if K < 3:
        return np.zeros(N_FEATURES)
    if rest_ref is not None and rest_ref.get("rms_uV") is not None:
        rest = np.maximum(np.asarray(rest_ref["rms_uV"], float), MIN_REST_UV)
    else:
        rest = np.maximum(np.percentile(fr, 20, axis=0), 0.5)
    r = np.maximum(fr / rest[None, :], 1e-3)
    lr = np.log(r)                              # [K,2]
    t = np.arange(K) * FRAME_S
    f = []
    xs = x[x.shape[0] - K * int(round(FRAME_S * fs)):]
    for c in (0, 1):
        slope = np.polyfit(t, lr[:, c], 1)[0]
        mnf, mdf, bands = _spectral(xs[:, c], fs)
        f += [lr[:, c].mean(), lr[:, c].max(), lr[:, c].min(), np.median(lr[:, c]), lr[-3:, c].mean(), lr[:3, c].mean(),
              slope, lr[:, c].std(), float(np.mean(r[:, c] > ACT_THR_LOW)), mnf, mdf, *bands, float(stats.kurtosis(xs[:, c]))]
    cb = np.sqrt(np.mean(r ** 2, axis=1))       # combined ratio per frame
    clr = np.log(cb)
    lo, hi = cb > ACT_THR_LOW, cb > ACT_THR_HIGH
    run_lo, end_lo, idle_lo, edges = _runs(lo)
    run_hi, end_hi, _, _ = _runs(hi)
    corr = np.corrcoef(lr[:, 0], lr[:, 1])[0, 1] if lr[:, 0].std() > 1e-9 and lr[:, 1].std() > 1e-9 else 0.0
    w = np.maximum(cb - 1.0, 0.0) + 1e-6
    f += [clr.mean(), clr.max(), clr[-3:].mean(), np.percentile(clr, 25), lo.mean(), hi.mean(),
          run_lo * FRAME_S, run_hi * FRAME_S, end_lo * FRAME_S, end_hi * FRAME_S, idle_lo * FRAME_S, float(edges),
          float(np.sum(w * (lr[:, 1] - lr[:, 0])) / np.sum(w)), float(corr)]
    ex = _emg_extra(xs, rest, pinch_ref, fs)
    f += ex
    v = np.empty(N_FEATURES)
    v[EMG_IDX] = np.nan_to_num(np.asarray(f, float), nan=0.0, posinf=0.0, neginf=0.0)
    iv = np.concatenate([_imu_features(imu, imu_fs)[:16], _imu_tap(imu, imu_fs, ex[9])])
    v[IMU_IDX] = iv
    return v
