"""metrics.py - live health metrics: activation, RMS, SNR, contact quality, hum, median frequency, fatigue trend.

push(filt_uV[N,2], raw_uV[N,2], mv=None) feeds both views of the SAME samples (outputs of dsp.SemgPipeline).
Optional mv = the ADC chunk in mV [N,2] (idle 1650): only used for the DC-offset / clipping checks of the quality
rule (the pipeline removes DC, so it cannot be recovered from raw_uV).

Definitions (all per channel unless stated):
  rms_uV         RMS of filt_uV over the last 0.5 s (electrode-referred uV, 20-450 Hz band).
  rest level     P_noise = (rest_ref rms_uV)^2 from calibrate_rest (median 100 ms frame power while relaxed).  Without a
                 calibration it is tracked as the 10th percentile of 100 ms frame power over the last 30 s (floor 0.09 uV^2).
  snr_db         SNR_dB = 10*log10( max(P_act - P_noise, 1e-2*P_noise) / P_noise ),  P_act = mean power of the strongest
                 25 % of the 100 ms frames in the last 2 s.  i.e. active-band (20-450 Hz) signal power above the noise floor
                 relative to the noise floor; about -5 dB at rest (the noisiest quarter of frames sits above the median
                 noise power; measured -4.8 dB on stationary noise), 0 dB when the active power is twice the noise power,
                 +20 dB when it is 101x the noise power.  Clipped to [-20, 60].
  activation     0..1 on the combined (both-channel) ratio level = sqrt(mean_c (rms_last0.3s_c / rest_c)^2):
                 (level-1)/(pinch_level-1), pinch_level from calibrate_pinch (default 3.0 if not calibrated).
  hum_uV         50 Hz amplitude on raw_uV over the last 1 s: Hann FFT, max in 48.5..51.5 Hz (same as contact_monitor.judge),
                 0 until 0.5 s of data.
  quality        contact_monitor.py judge() thresholds, per channel then worst-of-channels:
                 BAD  if hum > 40 uV, or |DC-1650| > 300 mV, or clipping (mv<80.6 or mv>2498 = ADC counts 100/3100 of 4095 @3.3 V);
                 CHECK if hum > 12 uV, or |DC-1650| > 150 mV, or drift > 400 uV (ptp of 100 ms moving mean of raw over 1 s);
                 else GOOD.  DC/clipping are skipped when mv is not supplied.
  median_freq_hz Welch median frequency (20-450 Hz) of filt over the last 1.5 s, refreshed every 0.5 s, only while
                 the muscle is active (window combined ratio >= 1.5 vs rest); otherwise the last valid value is held
                 (None if never active).
  fatigue        mdf_history = [(t_s, hz)] one point per refresh while active (mean of the two channels' valid MDFs).
                 slope_hz_per_min = least-squares slope over the last 120 s of history.  Needs >= 8 points spanning >= 8 s,
                 else trend = "insufficient_data".  trend = "falling" if slope < -1.0 Hz/min and slope + 2*SE < 0
                 (slope clearly below zero), otherwise "stable" (rising counts as stable).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from mirage import features as F

ADC_LOW_MV, ADC_HIGH_MV = 100 / 4095 * 3300, 3100 / 4095 * 3300
HUM_CHECK_UV, HUM_BAD_UV = 12.0, 40.0
DC_CHECK_MV, DC_BAD_MV = 150.0, 300.0
DRIFT_CHECK_UV = 400.0
MDF_WIN_S, MDF_STEP_S, MDF_ACTIVE_RATIO = 1.5, 0.5, 1.5
FATIGUE_SPAN_S, FATIGUE_MIN_POINTS, FATIGUE_MIN_SPAN_S, FATIGUE_SLOPE_THR = 120.0, 8, 8.0, -1.0


class HealthMetrics:
    def __init__(self, fs=F.FS, hum_hz=50.0, rest_ref=None, pinch_ref=None):
        self.fs, self.hum_hz = int(fs), float(hum_hz)
        self.rest_ref, self.pinch_ref = rest_ref, pinch_ref
        self.reset()

    def set_calibration(self, rest_ref=None, pinch_ref=None):
        """rest_ref: features.make_rest_ref dict; pinch_ref: GestureEngine.pinch_ref dict (cb_level)."""
        if rest_ref is not None:
            self.rest_ref = rest_ref
        if pinch_ref is not None:
            self.pinch_ref = pinch_ref

    def reset(self):
        n2 = int(2.0 * self.fs)
        self.filt = np.zeros((0, 2))            # last 2 s of filt
        self.raw = np.zeros((0, 2))             # last 1 s of raw
        self.n_total = 0
        self.mv_stats = None                    # (dc_mV[2], clip[2]) over the last chunk(s)
        self.mv_hist = deque(maxlen=int(1.0 * self.fs))
        self.noise_hist = deque(maxlen=300)     # 100 ms frame power history (30 s) for the uncalibrated floor
        self.noise_since = 0
        self.mdf = [None, None]
        self.mdf_active = False
        self.last_mdf_t = -1e9
        self.history = deque(maxlen=1200)       # (t, hz) 10 min at 0.5 s
        self._n2 = n2

    # ------------------------------------------------------------------
    def push(self, filt_uV, raw_uV, mv=None):
        f = np.asarray(filt_uV, float)
        r = np.asarray(raw_uV, float)
        if f.ndim == 1:
            f = f[:, None]; r = r[:, None]
        if f.shape[1] == 1:
            f = np.repeat(f, 2, 1); r = np.repeat(r, 2, 1)
        if len(f) == 0:
            return
        self.filt = np.concatenate([self.filt, f])[-self._n2:]
        self.raw = np.concatenate([self.raw, r])[-self.fs:]
        self.n_total += len(f)
        if mv is not None and len(mv):
            m = np.asarray(mv, float)
            self.mv_hist.extend(m[-self.fs:].tolist())
        # uncalibrated noise floor: frame powers
        if self.rest_ref is None:
            fr = F.frame_rms(f, self.fs)
            for row in fr:
                self.noise_hist.append(row ** 2)
        self._update_mdf()

    # ------------------------------------------------------------------
    def _noise_pow(self):
        if self.rest_ref is not None and self.rest_ref.get("rms_uV") is not None:
            return np.maximum(np.asarray(self.rest_ref["rms_uV"], float), F.MIN_REST_UV) ** 2
        if len(self.noise_hist) >= 5:
            return np.maximum(np.percentile(np.array(self.noise_hist), 10, axis=0), 0.09)
        return np.full(2, 0.09)

    def _level(self, x):
        """combined ratio level of the last chunk x [n,2] relative to rest."""
        p = np.mean(x ** 2, axis=0)
        return float(np.sqrt(np.mean(p / self._noise_pow())))

    def _update_mdf(self):
        t = self.n_total / self.fs
        if t - self.last_mdf_t < MDF_STEP_S or len(self.filt) < int(MDF_WIN_S * self.fs):
            return
        self.last_mdf_t = t
        w = self.filt[-int(MDF_WIN_S * self.fs):]
        self.mdf_active = self._level(w) >= MDF_ACTIVE_RATIO
        if not self.mdf_active or self.rest_ref is None:   # fatigue needs a calibrated rest reference, else noise looks like "activity"
            return
        vals = []
        for c in (0, 1):
            if np.sqrt(np.mean(w[:, c] ** 2)) >= 1.2 * np.sqrt(self._noise_pow()[c]):   # channel must carry signal
                v = F.median_freq(w[:, c], self.fs)
                self.mdf[c] = v
                vals.append(v)
        if vals:
            self.history.append((float(t), float(np.mean(vals))))

    def _hum(self):
        n = len(self.raw)
        if n < self.fs * 0.5:
            return np.zeros(2)
        x = self.raw - self.raw.mean(0)
        w = np.hanning(n)
        sp = np.abs(np.fft.rfft(x * w[:, None], axis=0)) * 2.0 / w.sum()
        fr = np.fft.rfftfreq(n, 1.0 / self.fs)
        band = (fr > self.hum_hz - 1.5) & (fr < self.hum_hz + 1.5)
        return sp[band].max(axis=0)

    def _quality(self, hum):
        lv, why = [], []
        dc = clip = None
        if len(self.mv_hist) > self.fs * 0.5:
            m = np.asarray(self.mv_hist)
            dc = m.mean(0)
            clip = (m < ADC_LOW_MV).any(0) | (m > ADC_HIGH_MV).any(0)
        drift = np.zeros(2)
        if len(self.raw) >= self.fs * 0.5:
            k = int(0.1 * self.fs)
            cs = np.cumsum(np.vstack([np.zeros((1, 2)), self.raw]), axis=0)
            ma = (cs[k:] - cs[:-k]) / k
            drift = np.ptp(ma, axis=0)
        for c in (0, 1):
            bad = hum[c] > HUM_BAD_UV
            chk = hum[c] > HUM_CHECK_UV or drift[c] > DRIFT_CHECK_UV
            w = []
            if hum[c] > HUM_CHECK_UV:
                w.append("hum %.0f uV" % hum[c])
            if drift[c] > DRIFT_CHECK_UV:
                w.append("drifting")
            if dc is not None:
                off = abs(dc[c] - 1650.0)
                bad = bad or off > DC_BAD_MV or bool(clip[c])
                chk = chk or off > DC_CHECK_MV
                if clip[c]:
                    w.append("clipping")
                if off > DC_CHECK_MV:
                    w.append("idle %.0f mV off" % off)
            lv.append("BAD" if bad else "CHECK" if chk else "GOOD")
            why.append(", ".join(w) or "contact looks good")
        worst = "BAD" if "BAD" in lv else "CHECK" if "CHECK" in lv else "GOOD"
        return worst, lv, why

    def _fatigue(self):
        hist = list(self.history)
        out = dict(slope_hz_per_min=None, trend="insufficient_data", mdf_history=[(round(t, 2), round(h, 2)) for t, h in hist[-120:]])
        if not hist:
            return out
        tmax = hist[-1][0]
        h = [(t, v) for t, v in hist if t >= tmax - FATIGUE_SPAN_S]
        if len(h) < FATIGUE_MIN_POINTS or h[-1][0] - h[0][0] < FATIGUE_MIN_SPAN_S:
            return out
        t = np.array([a for a, _ in h]); y = np.array([b for _, b in h])
        tc = t - t.mean()
        sxx = float(np.sum(tc ** 2))
        slope = float(np.sum(tc * (y - y.mean())) / sxx)               # Hz per second
        resid = y - (y.mean() + slope * tc)
        se = float(np.sqrt(np.sum(resid ** 2) / max(len(t) - 2, 1) / sxx))
        sm, sem = slope * 60.0, se * 60.0
        out["slope_hz_per_min"] = sm
        out["trend"] = "falling" if (sm < FATIGUE_SLOPE_THR and sm + 2 * sem < 0) else "stable"
        return out

    def snapshot(self):
        f = self.filt
        res = dict(activation=0.0, rms_uV=[0.0, 0.0], snr_db=[-20.0, -20.0], quality="GOOD", hum_uV=[0.0, 0.0],
                   median_freq_hz=[None, None], fatigue=self._fatigue(), calibrated=self.rest_ref is not None)
        if len(f) < int(0.3 * self.fs):
            return res
        n5 = int(0.5 * self.fs)
        res["rms_uV"] = [float(v) for v in np.sqrt(np.mean(f[-n5:] ** 2, axis=0))]
        # SNR
        fr = F.frame_rms(f, self.fs) ** 2                               # [K,2] power per 100 ms frame (last 2 s)
        k = max(1, int(np.ceil(0.25 * len(fr))))
        p_act = np.sort(fr, axis=0)[-k:].mean(axis=0)
        pn = self._noise_pow()
        snr = 10 * np.log10(np.maximum(p_act - pn, 1e-2 * pn) / pn)
        res["snr_db"] = [float(np.clip(v, -20, 60)) for v in snr]
        # activation
        lvl = self._level(f[-int(0.3 * self.fs):])
        top = self.pinch_ref["cb_level"] if self.pinch_ref else 3.0
        res["activation"] = float(np.clip((lvl - 1.0) / max(top - 1.0, 1e-6), 0.0, 1.0))
        hum = self._hum()
        res["hum_uV"] = [float(v) for v in hum]
        q, per, why = self._quality(hum)
        res["quality"], res["quality_ch"], res["quality_why"] = q, per, why
        res["median_freq_hz"] = [None if v is None else float(v) for v in self.mdf]
        res["mdf_active"] = bool(self.mdf_active)
        return res
