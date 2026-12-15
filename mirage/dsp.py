"""dsp.py - causal, stateful sEMG DSP for the Mirage event demo.

Design reused (not imported) from:
  * v2/tool/dashboard.py  set_filters(): 4th-order Butterworth band-pass 20-450 Hz (SOS) + iirnotch Q=30 at 50 Hz and
    harmonics (50,100,...) strictly below the 450 Hz upper edge, all causal sosfilt.
  * semg-sw/host/filters.py: SOS cascade with persistent zi, recursive DC tracking (init on first sample).
  * v3/bench2ch/contact_monitor.py judge(): 50 Hz hum = max Hann-windowed FFT amplitude in 48.5..51.5 Hz over a 1 s
    window, referred to the electrode by /gain.

Units (INTERFACE.md): input chunk is float [N,2] in mV at the ADC pin (idle ~1650 mV), fs=2000.
electrode-referred uV = (mV - dc) * 1000 / gain, gains = (298, 1850) (bench_check.EXPECT_G).

TRAINING/LIVE CONSISTENCY: the sim clips store input-referred *volts*.  gestures.py converts them to the
exact hardware representation  mV = 1650 + volts*1e3*gain  and feeds them through this same class, so
live and training share one code path (the DC estimate removes the 1650 mV again).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS_DEFAULT = 2000
GAINS_DEFAULT = (298.0, 1850.0)      # v3/bench2ch/bench_check.py EXPECT_G
IDLE_MV = 1650.0


def design_sos(fs=FS_DEFAULT, hum_hz=50.0, lo=20.0, hi=450.0, order=4, q=30.0):
    """Band-pass (order 4 Butterworth, 20-450 Hz) followed by notches at hum_hz*k for every k with f < hi.

    Deviation from the references (dashboard.py/filters.py use one Q=30 notch): a single Q=30 notch only gives
    -9 dB when mains drifts 0.3 Hz (measured), so the first three lines (50/100/150) use TWO cascaded Q=15
    notches (-30 dB at +-0.3 Hz offset, -0.3 dB at 60 Hz); harmonics 200..400 keep one Q=30 notch."""
    hi_eff = min(hi, 0.45 * fs)
    secs = [signal.butter(order, [lo, hi_eff], btype="band", fs=fs, output="sos")]
    k = 1
    while hum_hz * k < hi_eff:
        reps, qq = (2, 15.0) if k <= 3 else (1, q)
        for _ in range(reps):
            b, a = signal.iirnotch(hum_hz * k, qq, fs=fs)
            secs.append(signal.tf2sos(b, a))
        k += 1
    return np.vstack(secs)


class SemgPipeline:
    """Stateful, causal, chunk-size independent 2-channel sEMG pipeline.

    process(chunk_mV[N,2]) -> dict(
        raw_uV  [N,2]  electrode-referred, DC removed ONLY (running DC estimate, no other filtering),
        filt_uV [N,2]  causal Butterworth 20-450 Hz (order 4) + notches 50,100,...(<450) Hz, no look-ahead,
        hum_uV  [2]    50 Hz amplitude of raw over the last 1 s (Hann FFT, max in hum_hz +-1.5 Hz).  0 until 0.5 s of data.)
    All arrays float64.

    DC removal: the DC estimate is the running mean of all samples so far for the first `dc_tau_s` seconds,
    then a 1st-order exponential average (time constant dc_tau_s, default 2 s => ~0.08 Hz corner).  It is
    computed sample-by-sample so the output does not depend on how the stream is chunked.
    """

    def __init__(self, fs=FS_DEFAULT, gains=GAINS_DEFAULT, hum_hz=50.0, dc_tau_s=2.0):
        self.fs = float(fs)
        self.gains = np.asarray(gains, float)
        self.hum_hz = float(hum_hz)
        self.sos = design_sos(self.fs, self.hum_hz)
        self.n0 = max(1, int(round(dc_tau_s * self.fs)))
        self.alpha = 1.0 / self.n0
        self._hum_n = int(self.fs)          # 1 s
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.zi = np.zeros((self.sos.shape[0], 2, 2))      # per section, per channel
        self.count = 0                                     # samples seen
        self.sum = np.zeros(2)                             # running sum during warm-up
        self.dc = np.zeros(2)                              # current DC estimate (mV)
        self.ring = np.zeros((self._hum_n, 2))             # last 1 s of raw_uV
        self.ring_n = 0
        self._win = np.hanning(self._hum_n)

    def _remove_dc(self, x):
        """x [N,2] mV -> x - dc_estimate (mV), sample-exact regardless of chunking."""
        n = x.shape[0]
        out = np.empty_like(x)
        i = 0
        # warm-up: running mean
        if self.count < self.n0:
            m = min(n, self.n0 - self.count)
            seg = x[:m]
            cs = self.sum + np.cumsum(seg, axis=0)
            idx = (self.count + np.arange(1, m + 1))[:, None]
            est = cs / idx
            out[:m] = seg - est
            self.sum = cs[-1]
            self.dc = est[-1]
            self.count += m
            i = m
            if self.count == self.n0:
                self.dc = self.sum / self.n0
        # steady state: EMA  d_n = (1-a) d_{n-1} + a x_n
        if i < n:
            seg = x[i:]
            a = self.alpha
            est, zf = signal.lfilter([a], [1.0, -(1.0 - a)], seg, axis=0, zi=(1.0 - a) * self.dc[None, :])
            out[i:] = seg - est
            self.dc = est[-1]
            self.count += seg.shape[0]
        return out

    def hum_uV(self):
        """50 Hz amplitude (uV at the electrode) over the last <=1 s of raw_uV for each channel."""
        res = np.zeros(2)
        n = min(self.ring_n, self._hum_n)
        if n < self.fs * 0.5:
            return res
        x = self.ring[-n:] if n < self._hum_n else self.ring
        x = x - x.mean(axis=0)
        w = np.hanning(n)
        sp = np.abs(np.fft.rfft(x * w[:, None], axis=0)) * 2.0 / w.sum()
        fr = np.fft.rfftfreq(n, 1.0 / self.fs)
        band = (fr > self.hum_hz - 1.5) & (fr < self.hum_hz + 1.5)
        return sp[band].max(axis=0)

    def process(self, chunk_mV):
        x = np.asarray(chunk_mV, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        if x.shape[0] == 0:
            e = np.zeros((0, 2))
            return dict(raw_uV=e, filt_uV=e.copy(), hum_uV=self.hum_uV())
        raw = self._remove_dc(x) * 1000.0 / self.gains[None, :]
        filt = np.empty_like(raw)
        for c in range(2):
            filt[:, c], self.zi[:, c, :] = signal.sosfilt(self.sos, raw[:, c], zi=self.zi[:, c, :])
        # ring buffer of raw for hum measurement
        n = raw.shape[0]
        if n >= self._hum_n:
            self.ring = raw[-self._hum_n:].copy()
        else:
            self.ring = np.roll(self.ring, -n, axis=0)
            self.ring[-n:] = raw
        self.ring_n = min(self.ring_n + n, self._hum_n)
        return dict(raw_uV=raw, filt_uV=filt, hum_uV=self.hum_uV())
