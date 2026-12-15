"""Local stand-ins for Agent A/B pieces (kept out of mirage/).  Used only until / besides the real modules."""
import numpy as np
from types import SimpleNamespace
from mirage import dsp


class StubEngine:
    def __init__(self, model_path=None):
        self.rest_n = 0
        self.pinch_n = 0
        self.t = 0.0
        self.acc = 0

    def reset(self):
        self.t = 0.0
        self.acc = 0

    def calibrate_rest(self, x):
        self.rest_n += len(x)

    def calibrate_pinch(self, x):
        self.pinch_n += len(x)

    def push(self, filt, imu, imu_fs=None):
        self.acc += len(filt)
        out = []
        while self.acc >= 200:                 # one result per 0.1 s
            self.acc -= 200
            self.t += 0.1
            out.append(dict(t=self.t, label="pinch" if int(self.t) % 2 else "rest", conf=0.8,
                            probs={"rest": 0.2, "pinch": 0.8, "hold": 0, "fist": 0, "drag": 0}))
        return out


class StubMetrics:
    def __init__(self):
        self.n = 0

    def reset(self):
        self.n = 0

    def push(self, filt, raw, mv=None):
        self.n += len(filt)
        self.rms = np.sqrt(np.mean(np.asarray(filt) ** 2, 0)) if len(filt) else np.zeros(2)

    def snapshot(self):
        return dict(activation=0.3, rms_uV=[float(v) for v in getattr(self, "rms", [0, 0])], snr_db=[10.0, float("nan")], quality="GOOD",
                    hum_uV=[1.0, 2.0], median_freq_hz=[80.0, 90.0],
                    fatigue=dict(slope_hz_per_min=0.0, trend="insufficient_data", mdf_history=[]))


def stub_modules():
    return SimpleNamespace(SemgPipeline=dsp.SemgPipeline, design_sos=dsp.design_sos, GestureEngine=StubEngine,
                           HealthMetrics=StubMetrics, notes=[])


class StubStreamer:
    """SimStreamer lookalike: pull(dt) -> dict(emg_mV [N,2] with 50 Hz hum + bursts, imu [M,6], pose, truth_label, t)."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.g = "rest"
        self.running = False
        self.n = 0
        self.m = 0
        self.frac = 0.0

    def start(self, g="auto"):
        self.g, self.running = g, True

    def stop(self):
        self.running = False

    def set_gesture(self, g):
        self.g = g

    def pull(self, dt):
        self.frac += dt * 2000
        N = int(self.frac)
        self.frac -= N
        t = (self.n + np.arange(N)) / 2000
        amp = 0.0 if self.g in ("rest", "auto") else 150e-6 * 298 * 1e3     # mV at pin
        base = 1650 + 0.02 * 298 * np.sin(2 * np.pi * 50 * t)[:, None] * np.array([[1, 6.2]])
        emg = base + self.rng.standard_normal((N, 2)) * (1.0 + amp / 20)
        self.n += N
        M = int((self.n / 2000) * 100) - self.m
        self.m += M
        imu = np.tile([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (M, 1)).astype(np.float32)
        pose = dict(joints=np.zeros((21, 3)), rot=np.eye(3))
        return dict(emg_mV=emg.astype(np.float32), imu=imu, pose=pose, truth_label=self.g if self.g != "auto" else "rest", t=self.n / 2000)
