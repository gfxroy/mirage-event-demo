"""server.py - FastAPI + uvicorn on 127.0.0.1:8800.  Serves web/, WebSocket /ws, POST /api/<cmd>, GET /healthz.

One asyncio task ticks every ~50 ms:  source (sim or hardware) -> emg_mV -> SemgPipeline -> GestureEngine + HealthMetrics
-> JSON frame to every WebSocket client.  The simulator goes through protocol.BenchFramer -> protocol.BenchDecoder
(real bench2ch frames, same decoder as the serial reader) before it reaches the pipeline.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # sklearn/numpy thread pools spin-wait; one thread is plenty for 20 Hz of small windows
import asyncio
import json
import math
import socket
import sys
import time
from collections import deque

import numpy as np

from . import config, protocol
from .ai import AiAssistant
from .sources import HardwareHub, Orientation, SimSource

CAL_REST_S, CAL_PINCHES, CAL_ON_S, CAL_OFF_S = 3.0, 3, 1.5, 1.5
CAL_ON_S_SIM = 3.5
CAL_SKIP_REST_S, CAL_SKIP_PINCH_S = 0.5, 0.4        # ignore filter settling / human reaction time


def clean(o):
    """numpy / NaN safe for json."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return round(f, 4) if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class LatencyTracker:
    """Live end-to-end gesture latency, measured against the simulator's ground truth (sim mode only).

    Onset = the stream time at which frame `truth` changes from rest to a non-rest gesture G.  Latency = (stream time at which the detected
    gesture label first equals G) - onset, in ms.  If the label has not become G within MISS_S (4 s), or the truth changes again first,
    the event counts as missed.  This is an honest end-to-end figure: it includes the classifier's 1.5 s window, the smoothing/hysteresis in
    the gesture engine and the 50 ms frame tick, and it is measured from the simulator's truth window start, not from the first visible EMG
    burst.  Times are stream times (samples / fs), not wall clock, so it is independent of server load.
    Statistics (median / p90) are over the last HISTORY detected events.
    """
    MISS_S = 4.0
    HISTORY = 20

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_truth = None
        self.prev_label = None
        self.pending = None                     # (gesture, t0_s) while waiting for detection
        self.hist = deque(maxlen=self.HISTORY)  # last detected latencies (ms)
        self.n = 0
        self.missed = 0
        self.last_ms = None
        self.last_gesture = None
        self.per_gesture = {}                   # gesture -> last latency ms

    def abort(self):
        """Stop waiting without scoring (calibration running, or not in sim mode)."""
        self.pending = None
        self.prev_truth = None
        self.prev_label = None

    def update(self, t_start, t_end, truth, label):
        """One server tick.  t_start/t_end = stream seconds at the start/end of this tick's data; truth = sim truth label (or None);
        label = detected gesture label after this tick."""
        if truth is None:
            self.abort()
            return
        if self.pending is None and self.prev_truth == "rest" and truth != "rest" and self.prev_label != truth:
            self.pending = (truth, t_start)       # (if the label already equalled G before onset it is not attributable -> skipped)
        elif self.pending is not None and truth != self.pending[0]:
            self.missed += 1                      # truth changed before detection -> stop waiting
            self.pending = None
        if self.pending is not None:
            g, t0 = self.pending
            if label == g:
                ms = (t_end - t0) * 1000.0
                self.hist.append(ms)
                self.n += 1
                self.last_ms, self.last_gesture = ms, g
                self.per_gesture[g] = ms
                self.pending = None
            elif t_end - t0 > self.MISS_S:
                self.missed += 1
                self.pending = None
        self.prev_truth, self.prev_label = truth, label

    def snapshot(self, active=True):
        if not active:
            return dict(last_ms=None, median_ms=None, p90_ms=None, n=None, missed=None, last_gesture=None, per_gesture=None)
        h = list(self.hist)
        return dict(last_ms=round(self.last_ms, 1) if self.last_ms is not None else None,
                    median_ms=round(float(np.median(h)), 1) if h else None,
                    p90_ms=round(float(np.percentile(h, 90)), 1) if h else None,
                    n=self.n, missed=self.missed, last_gesture=self.last_gesture,
                    per_gesture={k: round(v, 1) for k, v in self.per_gesture.items()})


EVAL_NOTE = "SIMULATED data, subject-held-out; not real-hardware accuracy"


def _compact_model(sec):
    if not isinstance(sec, dict):
        return None
    conf = sec.get("confusion", sec.get("confusion_rows_true_cols_pred"))
    return dict(accuracy=sec.get("accuracy"), balanced_accuracy=sec.get("balanced_accuracy"),
                per_class_recall=sec.get("per_class_recall"), confusion=conf, labels=sec.get("labels"), n=sec.get("n"))


def _compact_eval(d):
    cl, wl, meta = d.get("clip_level") or {}, {k: d.get(k) for k in ("window_level_full", "window_level_emg_only")}, d.get("meta") or {}
    labels = None
    for sec in (cl.get("model_full"), wl["window_level_full"]):
        if isinstance(sec, dict) and sec.get("labels"):
            labels = sec["labels"]
            break
    win = lambda sec: None if not isinstance(sec, dict) else dict(accuracy=sec.get("accuracy"), balanced_accuracy=sec.get("balanced_accuracy"))
    return dict(labels=labels or list(config.GESTURES),
                clip_level=dict(model_full=_compact_model(cl.get("model_full")), model_emg_only=_compact_model(cl.get("model_emg_only"))),
                window_level=dict(full=win(wl["window_level_full"]), emg_only=win(wl["window_level_emg_only"])),
                n_train_subjects=meta.get("n_train_subjects"), n_test_subjects=meta.get("n_test_subjects"))


def build_eval(models_dir=None):
    """Compact JSON for GET /api/eval from models/eval.json (+ `before` from models/eval_before_round2.json if present)."""
    md = models_dir or config.MODELS_DIR
    try:
        with open(os.path.join(str(md), "eval.json")) as f:
            out = dict(available=True, **_compact_eval(json.load(f)))
    except (OSError, ValueError):
        return dict(available=False)
    out["note"] = EVAL_NOTE
    try:
        with open(os.path.join(str(md), "eval_before_round2.json")) as f:
            out["before"] = _compact_eval(json.load(f))
    except (OSError, ValueError):
        pass
    return clean(out)


class Modules:
    """Lazy/defensive access to Agent A's modules (dsp, gestures, metrics).  Missing ones -> None + a note."""

    def __init__(self):
        self.notes = []
        self.SemgPipeline = self._get("dsp", "SemgPipeline")
        self.GestureEngine = self._get("gestures", "GestureEngine")
        self.HealthMetrics = self._get("metrics", "HealthMetrics")
        self.design_sos = self._get("dsp", "design_sos")

    def _get(self, mod, name):
        try:
            m = __import__("mirage." + mod, fromlist=[name])
            return getattr(m, name)
        except Exception as e:
            self.notes.append("%s.%s unavailable (%s)" % (mod, name, type(e).__name__))
            return None


class Backend:
    def __init__(self, modules=None, hw=None, sim_factory=None, ai=None, enable_hw=True, enable_udp=True):
        self.m = modules or Modules()
        self.fs = config.FS
        self.hw = hw if hw is not None else HardwareHub(enable_udp=enable_udp)
        self.enable_hw = enable_hw
        # demo cycle: no 'move' (no-contact arm movement) clips -> they trigger false pinch calls (measured); see README
        self.sim_factory = sim_factory or (lambda: SimSource(streamer=__import__("mirage.simsrc", fromlist=["x"]).SimStreamer(move_in_cycle=False)))
        self.sim = None
        self.sim_loading = False
        self.sim_error = None
        self.ai = ai or AiAssistant()
        self.clients: set = set()
        self.hum_filter = True
        self.t0 = time.time()
        self.frames_sent = 0
        self.tick_ms = deque(maxlen=200)
        self.send_times = deque(maxlen=200)
        self._task = None
        self._ai_task = None
        self._build_dsp()
        self.orient = Orientation()
        self._reset_session()
        self.mode = "none"

    # ------------------------------------------------------------ state
    def _build_dsp(self):
        M = self.m
        self.pipe = M.SemgPipeline(fs=self.fs, gains=config.GAINS) if M.SemgPipeline else None
        self.pipe_nonotch = None
        if M.SemgPipeline:
            p = M.SemgPipeline(fs=self.fs, gains=config.GAINS)
            if M.design_sos:
                p.sos = M.design_sos(self.fs, 1e4)           # hum_hz above the band => band-pass only, no notches
                p.reset()
                self.pipe_nonotch = p
        self.engine = None
        if M.GestureEngine:
            mp = config.MODELS_DIR / "gesture_model.joblib"      # = gestures.MODEL_PATH; missing -> engine's threshold fallback
            try:
                self.engine = M.GestureEngine(model_path=str(mp) if mp.exists() else None)
            except TypeError:
                self.engine = M.GestureEngine()
        self.metrics = M.HealthMetrics() if M.HealthMetrics else None

    def _reset_session(self):
        for o in (self.pipe, self.pipe_nonotch, self.engine, self.metrics):
            if o is not None and hasattr(o, "reset"):
                o.reset()
        self.orient.reset()
        self.cal = dict(state="idle", progress=0.0, msg="")
        self._cal_run = None
        if self.engine is not None and getattr(self.engine, "rest_ref", None) is not None:   # engine.reset() keeps calibration
            self.cal = dict(state="done", progress=1.0, msg="Calibrated")
            self._push_cal_to_metrics()
        self.gesture = dict(label="rest", conf=0.0, probs={g: (1.0 if g == "rest" else 0.0) for g in config.GESTURES})
        self.counts = {g: 0 for g in config.GESTURES}
        self.session_s = 0.0
        self.t_data = 0.0
        self.has_imu = False
        self.last_pose = None
        self.truth = None
        self.last_metrics = {}
        self.imu_fs = 100.0
        self.lat = LatencyTracker()

    # ------------------------------------------------------------ sim control
    async def _ensure_sim(self):
        if self.sim is None:
            self.sim_loading, self.sim_error = True, None
            try:
                self.sim = await asyncio.to_thread(self.sim_factory)
            except Exception as e:
                self.sim_error = "simulator unavailable: %s" % type(e).__name__
                self.sim = None
            finally:
                self.sim_loading = False
        return self.sim

    async def command(self, cmd: dict) -> dict:
        c = cmd.get("cmd")
        if c == "sim_start":
            sim = await self._ensure_sim()
            if sim is None:
                return dict(ok=False, error=self.sim_error or "simulator unavailable")
            g = cmd.get("gesture", "auto")
            sim.start(g if g in ("auto", *config.GESTURES) else "auto")
            self._enter_mode(None)
            # first Simulate of a session: run the rest -> pinch x3 calibration automatically (so metrics/classifier are meaningful)
            if cmd.get("auto_cal", True) and self.engine is not None and getattr(self.engine, "rest_ref", None) is None \
                    and self._cal_run is None and self.mode == "sim":
                self._start_cal()
            return dict(ok=True)
        if c == "sim_stop":
            if self.sim is not None:
                self.sim.stop()
            self._cancel_cal()
            self._enter_mode(None)
            return dict(ok=True)
        if c == "sim_reset":
            if self.sim is not None:
                self.sim.reset()
            self._reset_session()
            return dict(ok=True)
        if c == "sim_gesture":
            g = cmd.get("gesture", "auto")
            if g != "auto" and g not in config.GESTURES:
                return dict(ok=False, error="unknown gesture")
            if self.sim is not None:
                self.sim.set_gesture(g)
            return dict(ok=self.sim is not None, error=None if self.sim is not None else "simulator not started")
        if c == "calibrate":
            return self._start_cal()
        if c == "hum":
            self.hum_filter = bool(cmd.get("on", not self.hum_filter))
            if not self.hum_filter and self.pipe_nonotch is not None:
                self.pipe_nonotch.reset()
            return dict(ok=True, hum_filter=self.hum_filter)
        if c == "ai":
            return await self._ai_request()
        return dict(ok=False, error="unknown cmd")

    def _enter_mode(self, mode_hint):
        """Re-evaluate which source is active; reset the DSP chain when it changes."""
        sim_on = self.sim is not None and self.sim.running
        self.hw.paused = sim_on
        if sim_on:
            self.hw.reset_buffers()
        new = "sim" if sim_on else self.hw.device()["mode"]
        if new != self.mode:
            self.mode = new
            self._reset_session()

    # ------------------------------------------------------------ calibration
    def _start_cal(self):
        if self.mode in ("none",) or (self.mode == "serial" and not self.hw.has_emg()):
            self.cal = dict(state="idle", progress=0.0, msg="Start Simulate or connect a device with EMG first")
            return dict(ok=False, error=self.cal["msg"])
        on_s = CAL_ON_S_SIM if self.mode == "sim" else CAL_ON_S      # sim clips need ~1 s to cross-fade into the pinch
        segs = [("rest", CAL_REST_S, "Relax your hand completely", "rest", CAL_SKIP_REST_S)]
        for k in range(1, CAL_PINCHES + 1):
            segs.append(("pinch", on_s, "Pinch now (%d/%d)" % (k, CAL_PINCHES), "pinch", CAL_SKIP_PINCH_S))
            segs.append(("gap", CAL_OFF_S, "Release", "rest", 0.0))
        self._cal_run = dict(segs=segs, i=0, t=0.0, rest=[], pinch=[], total=sum(s[1] for s in segs), done_t=0.0,
                             prev_sim=getattr(self.sim, "gesture", "auto") if self.mode == "sim" else None)
        self._cal_apply_seg()
        return dict(ok=True)

    def _cal_apply_seg(self):
        r = self._cal_run
        name, dur, msg, simg, skip = r["segs"][r["i"]]
        self.cal = dict(state="rest" if name == "rest" else "pinch", progress=min(1.0, r["done_t"] / r["total"]), msg=msg)
        if self.mode == "sim" and self.sim is not None:
            self.sim.set_gesture(simg)

    def _cancel_cal(self):
        self._cal_run = None
        self.cal = dict(state="idle", progress=0.0, msg="")

    def _cal_feed(self, filt, truth=None):
        r = self._cal_run
        if r is None or len(filt) == 0:
            return
        name, dur, msg, simg, skip = r["segs"][r["i"]]
        n = len(filt)
        t_chunk0 = r["t"]
        # keep samples after the skip time inside rest / pinch segments
        t_idx = t_chunk0 + np.arange(n) / self.fs
        if name in ("rest", "pinch"):
            keep = t_idx >= skip
            if self.mode == "sim" and truth is not None:           # sim knows the true label: only keep matching samples
                keep = keep & (truth == name)
            if keep.any():
                r[name].append(np.asarray(filt)[keep])
        r["t"] += n / self.fs
        r["done_t"] += n / self.fs
        self.cal["progress"] = min(1.0, r["done_t"] / r["total"])
        if r["t"] >= dur:
            r["t"] = 0.0
            if name == "rest" and r["rest"] and self.engine is not None:
                try:
                    self.engine.calibrate_rest(np.vstack(r["rest"]))
                except Exception as e:
                    self.cal["msg"] = "rest calibration failed: %s" % type(e).__name__
            r["i"] += 1
            if r["i"] >= len(r["segs"]):
                if r["pinch"] and self.engine is not None:
                    try:
                        self.engine.calibrate_pinch(np.vstack(r["pinch"]))
                    except Exception as e:
                        self._push_cal_to_metrics()
                        self.cal = dict(state="done", progress=1.0, msg="pinch calibration failed: %s" % type(e).__name__)
                        self._finish_cal(r)
                        return
                self._push_cal_to_metrics()
                self.cal = dict(state="done", progress=1.0, msg="Calibrated")
                self._finish_cal(r)
            else:
                self._cal_apply_seg()

    def _push_cal_to_metrics(self):
        if self.metrics is not None and self.engine is not None and hasattr(self.metrics, "set_calibration"):
            self.metrics.set_calibration(rest_ref=getattr(self.engine, "rest_ref", None), pinch_ref=getattr(self.engine, "pinch_ref", None))

    def _finish_cal(self, r):
        if self.mode == "sim" and self.sim is not None and r.get("prev_sim") is not None:
            self.sim.set_gesture(r["prev_sim"])
        self._cal_run = None

    # ------------------------------------------------------------ AI
    async def _ai_request(self):
        if not self.ai.enabled:
            await self.broadcast(self.ai.state())
            return dict(ok=False, error=self.ai.disabled_reason)
        if self.ai.busy or (self._ai_task is not None and not self._ai_task.done()):
            return dict(ok=True, busy=True)
        summary = dict(source=self.mode, session_s=self.session_s, gesture=self.gesture["label"], conf=self.gesture["conf"],
                       gesture_counts=dict(self.counts), metrics=self.last_metrics)
        await self.broadcast(dict(self.ai.state(), busy=True))

        async def run():
            try:
                await asyncio.to_thread(self.ai.request, summary)
            finally:
                await self.broadcast(self.ai.state())
        self._ai_task = asyncio.ensure_future(run())
        return dict(ok=True)

    # ------------------------------------------------------------ tick
    def _pull(self, dt):
        sim_on = self.sim is not None and self.sim.running
        if sim_on:
            return self.sim.pull(dt)
        if self.enable_hw:
            return self.hw.pull()
        return None

    def tick(self, dt) -> dict:
        t_start = time.perf_counter()
        self._enter_mode(None)
        t_data0 = self.t_data
        ch = self._pull(dt) or {}
        emg = ch.get("emg_mV")
        imu = ch.get("imu")
        raw = filt = np.zeros((0, 2))
        hum = [0.0, 0.0]
        if emg is not None and len(emg):
            if self.pipe is not None:
                res = self.pipe.process(emg)
                raw, filt_n, hum = res["raw_uV"], res["filt_uV"], res["hum_uV"]
                filt = filt_n
                if not self.hum_filter and self.pipe_nonotch is not None:
                    filt = self.pipe_nonotch.process(emg)["filt_uV"]
            else:
                raw = (np.asarray(emg, float) - config.DC_MV) * 1000.0 / np.asarray(config.GAINS)
                filt_n = filt = raw
            self.t_data += len(emg) / self.fs
            if self._cal_run is not None:
                self._cal_feed(filt_n, ch.get("truth"))
            if self.metrics is not None:
                self.metrics.push(filt_n, raw, mv=emg)
            if self.engine is not None:
                for r in self.engine.push(filt_n, imu if (imu is not None and len(imu)) else None, imu_fs=ch.get("imu_fs")):
                    self._on_gesture(r)
            self.session_s += len(emg) / self.fs
        if imu is not None and len(imu):
            self.has_imu = True
            self.imu_fs = float(ch.get("imu_fs") or 100.0)
            self.orient.update(imu[:, :3], imu[:, 3:6], 1.0 / self.imu_fs)
        if ch.get("pose") is not None:
            self.last_pose = ch["pose"]
        elif self.mode != "sim":
            self.last_pose = None
        if "truth" in ch:
            self.truth = ch["truth"]
        if self.mode != "sim":
            self.truth = None
        if self.mode == "sim" and self._cal_run is None and emg is not None and len(emg):
            self.lat.update(t_data0, self.t_data, self.truth, self.gesture["label"])
        elif self.mode != "sim" or self._cal_run is not None:
            self.lat.abort()                                   # calibration forces the sim gesture: not a classifier event
        if self.metrics is not None and emg is not None and len(emg):
            try:
                self.last_metrics = clean(self.metrics.snapshot())
            except Exception as e:
                self.last_metrics = {}
        frame = self._frame(raw, filt, imu)
        self.tick_ms.append((time.perf_counter() - t_start) * 1000)
        return frame

    def _on_gesture(self, r):
        prev = self.gesture["label"]
        self.gesture = dict(label=r["label"], conf=r["conf"], probs=r.get("probs", {}))
        if r["label"] != prev and r["label"] != "rest":
            self.counts[r["label"]] = self.counts.get(r["label"], 0) + 1

    def _device(self):
        if self.sim is not None and self.sim.running:
            return dict(mode="sim", port=None, status="simulator -> bench2ch frames -> same parser (%d B framed)" % self.sim.frame_bytes)
        if self.sim_loading:
            return dict(mode="none", port=None, status="loading simulator ...")
        if self.sim_error:
            return dict(mode="none", port=None, status=self.sim_error)
        d = self.hw.device() if self.enable_hw else dict(mode="none", port=None, status="hardware disabled")
        if self.m.notes and d["mode"] == "none":
            d["status"] += " | " + "; ".join(self.m.notes)[:120]
        return d

    def _frame(self, raw, filt, imu):
        sim_run = bool(self.sim is not None and self.sim.running)
        imu_o = None
        orient = None
        if self.has_imu:
            im = imu if imu is not None else np.zeros((0, 6))
            imu_o = dict(fs=self.imu_fs, acc=np.round(im[:, :3], 4).tolist(), gyr=np.round(im[:, 3:6], 3).tolist())
            orient = dict(pitch=round(self.orient.pitch, 2), roll=round(self.orient.roll, 2))
        pose = None
        if self.last_pose is not None:
            p = self.last_pose
            pose = dict(joints=np.round(np.asarray(p["joints"]), 4).tolist(), rot=np.round(np.asarray(p["rot"]), 4).tolist())
        return dict(
            type="frame", t=round(self.t_data, 3), fs=self.fs,
            raw=[np.round(raw[:, i], 1).tolist() for i in (0, 1)],
            filt=[np.round(filt[:, i], 1).tolist() for i in (0, 1)],
            imu=imu_o, orient=orient, pose=pose,
            gesture=clean(self.gesture), truth=self.truth if sim_run else None,
            metrics=self.last_metrics, device=self._device(), cal=clean(self.cal),
            hum_filter=self.hum_filter, latency=self.lat.snapshot(active=sim_run),
            sim=dict(running=sim_run, gesture=getattr(self.sim, "gesture", "auto") if self.sim else "auto"))

    # ------------------------------------------------------------ websocket plumbing
    def hello(self):
        return dict(type="hello", ai_enabled=self.ai.enabled, gestures=config.GESTURES, version=config.VERSION)

    async def broadcast(self, obj):
        if not self.clients:
            return
        s = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
        dead = []

        async def one(ws):
            try:
                await asyncio.wait_for(ws.send_text(s), 1.0)
            except Exception:
                dead.append(ws)
        await asyncio.gather(*(one(ws) for ws in list(self.clients)))
        for ws in dead:
            self.clients.discard(ws)

    async def run(self):
        if self.enable_hw:
            self.hw.start()
        last = nxt = time.monotonic()
        while True:
            nxt += config.FRAME_DT
            await asyncio.sleep(max(0.0, nxt - time.monotonic()))
            now = time.monotonic()
            if now - nxt > 0.5:
                nxt = now
            dt = min(0.25, now - last)
            last = now
            try:
                frame = self.tick(dt)
                if self.clients:
                    await self.broadcast(frame)
                self.frames_sent += 1
                self.send_times.append(now)
            except asyncio.CancelledError:
                raise
            except Exception as e:                           # never let one bad tick kill the demo
                print("tick error:", type(e).__name__, str(e)[:200], file=sys.stderr, flush=True)

    def stats(self):
        st = list(self.send_times)
        fps = (len(st) - 1) / (st[-1] - st[0]) if len(st) > 2 and st[-1] > st[0] else 0.0
        tm = list(self.tick_ms)
        return dict(fps=round(fps, 2), tick_ms_mean=round(float(np.mean(tm)), 2) if tm else None,
                    tick_ms_max=round(float(np.max(tm)), 2) if tm else None, clients=len(self.clients),
                    frames=self.frames_sent, mode=self.mode, hw=dict(self.hw.stats), module_notes=self.m.notes)

    def close(self):
        try:
            self.hw.close()
        except Exception:
            pass


# ================================================================ FastAPI app
def _origin_ok(origin, host=None):
    """Same-origin check: the browser Origin must match the Host it connected to (works behind a tunnel / proxy),
    or be the local demo address.  Cross-site origins are still rejected."""
    if not origin:
        return True
    o = origin.split("://", 1)[-1].lower()
    if host and o == host.lower():
        return True
    return o in ("127.0.0.1:%d" % config.PORT, "localhost:%d" % config.PORT)


def create_app(backend: Backend | None = None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.base import BaseHTTPMiddleware
    from contextlib import asynccontextmanager

    be = backend or Backend()

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.ensure_future(be.run())
        app.state.backend = be
        try:
            yield
        finally:
            task.cancel()
            be.close()
            if be.sim is not None and be.sim.running:
                be.sim.stop()

    app = FastAPI(lifespan=lifespan, title="Mirage demo")

    class NoCache(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            resp = await call_next(request)
            if not request.url.path.startswith(("/api", "/ws")):
                resp.headers["Cache-Control"] = "no-store"
            return resp
    app.add_middleware(NoCache)

    @app.get("/healthz")
    async def healthz():
        return dict(ok=True, version=config.VERSION, mode=be.mode, ai_enabled=be.ai.enabled)

    @app.get("/api/state")
    async def state():
        return dict(stats=be.stats(), device=be._device(), cal=be.cal, hum_filter=be.hum_filter, ai=be.ai.state())

    @app.get("/api/eval")
    async def eval_json():
        return build_eval()

    @app.post("/api/{cmd}")
    async def api_cmd(cmd: str, request: Request):
        if not _origin_ok(request.headers.get("origin"), request.headers.get("host")):
            return JSONResponse(dict(ok=False, error="bad origin"), status_code=403)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        body["cmd"] = cmd
        res = await be.command(body)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        if not _origin_ok(ws.headers.get("origin"), ws.headers.get("host")):
            await ws.close(code=1008)
            return
        await ws.accept()
        be.clients.add(ws)
        try:
            await ws.send_text(json.dumps(be.hello()))
            await ws.send_text(json.dumps(be.ai.state()))
            while True:
                try:
                    msg = json.loads(await ws.receive_text())
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict):
                    res = await be.command(msg)
                    if not res.get("ok") and res.get("error"):
                        await ws.send_text(json.dumps(dict(type="error", cmd=msg.get("cmd"), error=res["error"])))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            be.clients.discard(ws)

    if config.WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(config.WEB_DIR), html=True), name="web")
    return app


def port_free(host=config.HOST, port=config.PORT):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)    # same option uvicorn uses: ignore TIME_WAIT leftovers
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main():
    if not port_free():
        print("Port %d on %s is already in use. Another Mirage demo (or another program) is running; "
              "close it or open http://%s:%d if it is the demo. Not killing anything." % (config.PORT, config.HOST, config.HOST, config.PORT),
              file=sys.stderr)
        sys.exit(2)
    import uvicorn
    uvicorn.run(create_app(), host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
