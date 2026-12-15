"""simsrc.py [AGENT B] - physics-simulator source for the Mirage event demo.

Wraps the READ-ONLY simulator in ~/mirage/work/idea-sim (sim.pipeline.simulate + hardware/user_kit_profile.json):

  build_cache()            pre-generate sim clips once into event_demo/cache/simclips/ (CLI: python -m mirage.simsrc build)
  SimStreamer              real-time-synced chunk generator (EMG in mV at the ADC pin, IMU in g / deg/s, pose, truth label)
  Bench2chEncoder / frames_as_bench2ch   encode sim chunks as REAL bench2ch DATA frames (v3/bench2ch/bench_check.py)

Conventions (INTERFACE.md): EMG float32 [N,2] mV at the ADC pin, fs=2000 Hz, idle 1650 mV, ch0 gain EXPECT_G[0]=298 (GPIO1),
ch1 gain EXPECT_G[1]=1850 (GPIO2) -> mV = 1650 + gain * (v_electrode[V] + hum) * 1000, clipped to [0, 3300].
IMU float32 [M,6] = ax,ay,az [g], gx,gy,gz [deg/s] @ imu_fs = 100 Hz. Pose = joint_positions [21,3] m + wrist_rot [3,3] @100 Hz.
Labels: rest, pinch, hold, fist, drag.  Sim class hold_and_drag -> "drag"; sim class `move` (hand moves, no contact) -> "rest".
"""
import os
import sys
import json
import time
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                           # event_demo/
IDEA_SIM = Path(os.environ.get("MIRAGE_IDEA_SIM", Path.home() / "mirage/work/idea-sim"))
BENCH_DIR = ROOT.parent / "v3" / "bench2ch"                  # semg-handoff/v3/bench2ch (bench_check.py = protocol reference)
CACHE_DIR = ROOT / "cache" / "simclips"
PROFILE_PATH = IDEA_SIM / "hardware" / "user_kit_profile.json"

FS_EMG = 2000
FS_IMU = 100
SPF = FS_EMG // FS_IMU                                       # EMG samples per IMU/pose frame (=20, so the streams stay locked)
DC_MV = 1650.0
G0 = 9.80665
LABELS = ("rest", "pinch", "hold", "fist", "drag")
SIM_TO_LABEL = {"rest": "rest", "move": "rest", "pinch": "pinch", "hold": "hold", "fist": "fist", "hold_and_drag": "drag"}
LABEL_TO_SIM = {"rest": "rest", "pinch": "pinch", "hold": "hold", "fist": "fist", "drag": "hold_and_drag"}
SIM_CLASSES = ("rest", "pinch", "hold", "hold_and_drag", "fist", "move")
CLIP_S = 5.0                                                 # SIM_DURATION used for every cached clip
LEAD_S = 0.5                                                 # SIM_LEAD_S (extra rest before the gesture)
DEFAULT_SUBJECTS = (3, 14, 27, 58, 83)                       # ids in idea-sim/subjects.json (index == id)
DEFAULT_SEEDS = (101, 202, 303)
DEFAULT_HUM_UV = 6.0                                         # electrode-referred 50 Hz amplitude (peak). contact_monitor.py: "good runs hum 0.3-10 uV"
HUM_HARMONICS = ((1, 1.0), (2, 0.05), (3, 0.15))             # (multiple of 50 Hz, relative amplitude); dsp notch removes all of them
AUTO_CYCLE = ("rest", "pinch", "move", "hold", "rest", "fist", "move", "drag")   # rest -> pinch -> hold -> fist -> drag, rests between


_BC = None


def _bench_check():
    """Import v3/bench2ch/bench_check.py (reference parser/encoder, EXPECT_G) without copying it."""
    global _BC
    if _BC is None:
        if not (BENCH_DIR / "bench_check.py").exists():
            raise FileNotFoundError(f"bench_check.py not found in {BENCH_DIR}")
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import bench_check
        _BC = bench_check
    return _BC


def default_gains():
    return tuple(float(g) for g in _bench_check().EXPECT_G)


# ====================================================================================================================
# Cache build (runs the real simulator; ~10 s for the first clip of each subject, ~2 s afterwards)
# ====================================================================================================================
def _clip_path(sim_class, subject_id, seed):
    return CACHE_DIR / f"{sim_class}_s{subject_id:03d}_r{seed}.npz"


def _job(args):
    """Worker: one subject, many clips (so the ~10 s person model is built once). Runs in a spawned process."""
    subject_id, jobs, force = args
    sys.dont_write_bytecode = True                           # never write __pycache__ into the read-only idea-sim tree
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["SIM_DURATION"] = str(CLIP_S)                 # must be set BEFORE importing sim.config
    os.environ["SIM_LEAD_S"] = str(LEAD_S)
    try:
        os.nice(10)
    except OSError:
        pass
    cwd = os.getcwd()
    os.chdir(IDEA_SIM)
    sys.path.insert(0, str(IDEA_SIM))
    out = []
    try:
        from sim import pipeline
        from sim.hardware import HardwareProfile
        from sim.subjects import load_subject_library
        subject = load_subject_library(str(IDEA_SIM / "subjects.json"))[subject_id]
        assert subject["id"] == subject_id
        profile = HardwareProfile.load(str(PROFILE_PATH))
        for sim_class, seed in jobs:
            path = _clip_path(sim_class, subject_id, seed)
            if path.exists() and not force:
                out.append((str(path), "cached", 0.0))
                continue
            t0 = time.time()
            o = pipeline.simulate(subject, sim_class, seed, with_kinematics=True, profile=profile)
            ev = {k: float(v) for k, v in o["events"].items() if isinstance(v, (int, float, np.floating, np.integer))}
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp,
                     emg_V=np.asarray(o["emg_channels"], np.float32),                # (2, N) volts, input-referred, 2000 Hz
                     imu_accel=np.asarray(o["imu_accel"], np.float32),               # (M, 3) m/s^2, 100 Hz
                     imu_gyro=np.asarray(o["imu_gyro"], np.float32),                 # (M, 3) rad/s
                     joint_positions=np.asarray(o["joint_positions"], np.float32),   # (T, 21, 3) m
                     wrist_rot=np.asarray(o["wrist_rot"], np.float32),               # (T, 3, 3)
                     label=np.array(SIM_TO_LABEL[sim_class]), sim_class=np.array(sim_class),
                     subject_id=np.array(subject_id), seed=np.array(seed),
                     events=np.array(json.dumps(ev)), fs_emg=np.array(FS_EMG), fs_imu=np.array(FS_IMU))
            os.replace(tmp, path)
            out.append((str(path), "built", time.time() - t0))
    finally:
        os.chdir(cwd)
    return out


def cache_index():
    """Sorted list of cached clip files."""
    return sorted(p for p in CACHE_DIR.glob("*.npz") if ".tmp" not in p.name) if CACHE_DIR.exists() else []


def build_cache(subjects=DEFAULT_SUBJECTS, seeds=DEFAULT_SEEDS, classes=SIM_CLASSES, procs=3, force=False, verbose=True):
    """Pre-generate sim clips for all 6 sim classes x subjects x seeds into cache/simclips/ (reuses existing files).
    procs <= 3 (spawned processes, nice 10, 1 BLAS thread each). Returns list of cached file paths."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    work = [(sid, [(c, s) for c in classes for s in seeds], force) for sid in subjects]
    missing = [w for w in work if force or any(not _clip_path(c, w[0], s).exists() for c, s in w[1])]
    t0 = time.time()
    if not missing:
        if verbose:
            print(f"[simsrc] cache complete: {len(cache_index())} clips in {CACHE_DIR}")
        return [str(p) for p in cache_index()]
    procs = max(1, min(3, int(procs), len(missing)))
    if verbose:
        print(f"[simsrc] building {len(missing)} subject groups x {len(classes) * len(seeds)} clips, {procs} process(es) ...", flush=True)
    if procs == 1:
        results = [_job(w) for w in missing]
    else:
        with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
            results = list(ex.map(_job, missing, chunksize=1))
    n_built = sum(1 for r in results for x in r if x[1] == "built")
    if verbose:
        print(f"[simsrc] built {n_built} new clips in {time.time() - t0:.0f} s; total {len(cache_index())} clips", flush=True)
    return [str(p) for p in cache_index()]


def ensure_cache(verbose=True):
    """Build the cache if it is empty/incomplete (first run only; ~2 min). Returns the number of clips."""
    want = len(DEFAULT_SUBJECTS) * len(DEFAULT_SEEDS) * len(SIM_CLASSES)
    if len(cache_index()) < want and not os.environ.get("MIRAGE_NO_BUILD"):
        build_cache(verbose=verbose)
    return len(cache_index())


# ====================================================================================================================
# Clip loading
# ====================================================================================================================
class Clip:
    """One cached sim clip: IMU in g / deg/s, pose pre-split into hand-local joints (R^T (J - P0)), rotation, wrist position."""
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.path = str(path)
        self.sim_class = str(z["sim_class"])
        self.label = str(z["label"])
        self.subject_id = int(z["subject_id"])
        self.seed = int(z["seed"])
        self.events = json.loads(str(z["events"]))
        self.emg_V = z["emg_V"].astype(np.float32)                                   # (2, N)
        imu = np.concatenate([z["imu_accel"] / G0, np.degrees(z["imu_gyro"])], axis=1).astype(np.float32)   # (M, 6)
        J = z["joint_positions"].astype(np.float64)
        R = z["wrist_rot"].astype(np.float64)
        self.n_frames = min(imu.shape[0], J.shape[0], R.shape[0], self.emg_V.shape[1] // SPF)
        n = self.n_frames
        self.imu = imu[:n]
        self.P0 = J[:n, 0, :].copy()                                                 # wrist position (T,3)
        self.R = R[:n]                                                               # (T,3,3)
        self.local = np.einsum("tji,tkj->tki", self.R, J[:n] - J[:n, :1, :])         # R^T (J - P0) (T,21,3)

    def active_window(self):
        """(t_start, t_end) in s of the labelled gesture inside the clip, or None for rest/move."""
        if self.label == "rest" or "t_on" not in self.events or "t_release" not in self.events:
            return None
        return self.events["t_on"], self.events["t_release"] + 0.15


def _paths_by_subject():
    files = cache_index()
    if not files:
        raise FileNotFoundError(f"sim cache empty ({CACHE_DIR}); run: python -m mirage.simsrc build")
    by = {}
    for p in files:
        try:
            sid = int(p.stem.split("_s")[1].split("_")[0])
        except Exception:
            continue
        by.setdefault(sid, []).append(p)
    return by


class _Seg:
    """A trimmed piece of a clip (frames [f0,f1)), same arrays as the stream buffer."""
    def __init__(self, clip, f0, f1):
        f0 = max(0, int(f0)); f1 = min(clip.n_frames, int(f1))
        self.emg = clip.emg_V[:, f0 * SPF:f1 * SPF].copy()
        self.imu = clip.imu[f0:f1].copy()
        self.P0 = clip.P0[f0:f1].copy()
        self.R = clip.R[f0:f1].copy()
        self.local = clip.local[f0:f1].copy()
        lab = np.full(f1 - f0, LABELS.index("rest"), np.int8)
        win = clip.active_window()
        if win is not None:
            a = int(round(win[0] * FS_IMU)) - f0; b = int(round(win[1] * FS_IMU)) - f0
            lab[max(0, a):max(0, b)] = LABELS.index(clip.label)
        self.lab = lab
        self.info = (clip.sim_class, clip.subject_id, clip.seed)

    def __len__(self):
        return len(self.lab)


def _slerp_blend(Ra, Rb, w):
    """Per-frame slerp between rotation stacks Ra, Rb (n,3,3), weights w (n,) in 0..1."""
    from scipy.spatial.transform import Rotation, Slerp
    out = np.empty_like(Ra)
    for i in range(len(w)):
        out[i] = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([Ra[i], Rb[i]])))([float(w[i])]).as_matrix()[0]
    return out


_FRAME_FIELDS = ("imu", "P0", "R", "local", "lab")


class SimStreamer:
    """Real-time-synced sim stream.
        s = SimStreamer(add_hum=True, hum_uV=6.0, seed=0); s.start("auto"); chunk = s.pull(0.05); ...; s.stop()
    start(gesture): gesture in LABELS or "auto" (auto-cycle rest->pinch->move->hold->rest->fist->move->drag).
    A fixed gesture repeats gesture / short rest / gesture ...; set_gesture() may be called at any time (cross-faded, ~0.5-1 s latency).
    pull(dt_s) -> dict(emg_mV[N,2] f32, imu[M,6] f32 (g, deg/s), pose{joints[21,3] m, rot[3,3]} (latest 100 Hz frame), truth_label,
                       t (start of chunk, s), t_end, fs, imu_fs, segment{sim_class,subject_id,seed}, mode)
    Chunk sizes follow cumulative time exactly (N = round((t+dt)*2000) - emitted; M likewise at 100 Hz), so there is no drift.
    EMG, IMU and pose come from the SAME clip frames (1 frame = 20 EMG samples), and are cross-faded together between segments.
    """
    fs = FS_EMG
    imu_fs = FS_IMU

    def __init__(self, add_hum=True, hum_uV=DEFAULT_HUM_UV, seed=0, subject_id=None, xfade_s=0.4, rest_s=2.2,
                 move_in_cycle=True, gains=None):
        self.add_hum = bool(add_hum)
        self.hum_uV = float(hum_uV)
        self.hum_hz = 50.0
        self.seed = seed
        self.xf = max(2, int(round(xfade_s * FS_IMU)))        # cross-fade length in frames
        self.rest_s = rest_s
        self.move_in_cycle = move_in_cycle
        self.gains = tuple(gains) if gains is not None else default_gains()
        self.running = False
        self._pref_subject = subject_id
        self._paths = None
        self._clips = {}
        self._mode = "auto"
        self._last_wall = None
        self._reset_state()

    # ----- public control ---------------------------------------------------------------------------------------
    def start(self, gesture="auto"):
        self._load()
        self._reset_state()
        self._mode = self._check_mode(gesture)
        self._pick_subject()
        self.running = True
        self._last_wall = time.monotonic()
        self._fill(self.xf + 4)

    def stop(self):
        self.running = False
        self._reset_state()

    def set_gesture(self, gesture):
        """Switch mode ('auto' or a label). Buffered content beyond one cross-fade is dropped and re-planned."""
        mode = self._check_mode(gesture)
        if not self.running:
            self._mode = mode
            return
        if mode == self._mode:
            return
        self._mode = mode
        self._seq_i = 0
        self._rest_next = True
        self._truncate(self.xf + 2)
        self._fill(self.xf + 4)

    def new_subject(self, subject_id=None):
        """Change the simulated person (hand size / EMG strength change). Effective from the next segment."""
        self._load()
        ids = sorted(self._paths)
        self._subject = subject_id if subject_id in ids else self._rng.choice(ids)
        if self.running:
            self._rest_next = True
            self._truncate(self.xf + 2)
            self._fill(self.xf + 4)

    @property
    def mode(self):
        return self._mode

    @property
    def subject(self):
        return self._subject

    def pull(self, dt_s):
        if not self.running:
            raise RuntimeError("SimStreamer not started (call start())")
        t0 = self._n_emg / FS_EMG
        n_emg = int(round((t0 + dt_s) * FS_EMG)) - self._n_emg
        t_end = (self._n_emg + n_emg) / FS_EMG
        n_imu = int(round(t_end * FS_IMU)) - self._n_imu
        self._fill(max(n_imu, n_emg // SPF + 1) + 2)
        emg_V = self._emg[:, :n_emg]
        imu = self._f_imu[:n_imu]
        mid = n_imu // 2
        truth = LABELS[int(self._f_lab[mid])] if len(self._f_lab) else "rest"
        pose = self._compose_pose(max(0, n_imu - 1))
        info = dict(sim_class=self._info[0], subject_id=self._info[1], seed=self._info[2])
        emg_mV = self._to_mV(emg_V, self._n_emg)
        imu = imu.astype(np.float32)
        self._emg = self._emg[:, n_emg:]
        for f in _FRAME_FIELDS:
            setattr(self, "_f_" + f, getattr(self, "_f_" + f)[n_imu:])
        self._n_emg += n_emg
        self._n_imu += n_imu
        return dict(emg_mV=emg_mV, imu=imu, pose=pose, truth_label=truth, t=t0, t_end=t_end, fs=FS_EMG, imu_fs=FS_IMU,
                    segment=info, mode=self._mode)

    def pull_realtime(self):
        """pull() with dt = wall-clock time since the previous call (capped at 0.5 s). For timer loops."""
        now = time.monotonic()
        dt = min(0.5, max(0.0, now - (self._last_wall or now)))
        self._last_wall = now
        return self.pull(dt)

    # ----- internals --------------------------------------------------------------------------------------------
    @staticmethod
    def _check_mode(g):
        g = "auto" if g in (None, "auto", "cycle") else str(g)
        if g == "hold_and_drag":
            g = "drag"
        if g != "auto" and g not in LABELS:
            raise ValueError(f"gesture must be 'auto' or one of {LABELS}, got {g!r}")
        return g

    def _reset_state(self):
        self._rng = random.Random(self.seed)
        self._subject = None
        self._seq_i = 0
        self._rest_next = False
        self._info = ("rest", -1, -1)
        self._n_emg = 0                                       # samples / frames emitted so far (absolute)
        self._n_imu = 0
        self._emg = np.zeros((2, 0), np.float32)
        self._f_imu = np.zeros((0, 6), np.float32)
        self._f_P0 = np.zeros((0, 3))
        self._f_R = np.zeros((0, 3, 3))
        self._f_local = np.zeros((0, 21, 3))
        self._f_lab = np.zeros(0, np.int8)
        self._hum_phase = np.random.default_rng(self.seed + 7).uniform(0, 2 * np.pi, 2)

    def _load(self):
        if self._paths is None:
            ensure_cache()
            self._paths = _paths_by_subject()

    def _pick_subject(self):
        ids = sorted(self._paths)
        self._subject = self._pref_subject if self._pref_subject in ids else self._rng.choice(ids)

    def _clip(self, sim_class):
        paths = [p for p in self._paths[self._subject] if p.name.startswith(sim_class + "_s")]
        if not paths:
            raise FileNotFoundError(f"no cached {sim_class} clip for subject {self._subject}")
        p = str(self._rng.choice(paths))
        if p not in self._clips:
            self._clips[p] = Clip(p)
        return self._clips[p]

    def _next_class(self):
        """Sim class to play next."""
        if self._rest_next:
            self._rest_next = False
            return "rest"
        i = self._seq_i
        self._seq_i += 1
        if self._mode == "auto":
            lab = AUTO_CYCLE[i % len(AUTO_CYCLE)]
            if lab == "move" and not self.move_in_cycle:
                lab = "rest"
            return LABEL_TO_SIM.get(lab, lab) if lab != "move" else "move"
        if self._mode == "rest":
            return "move" if (self.move_in_cycle and i % 3 == 2) else "rest"
        return LABEL_TO_SIM[self._mode] if i % 2 == 0 else "rest"         # fixed gesture: gesture, rest, gesture, rest, ...

    def _segment(self, sim_class):
        clip = self._clip(sim_class)
        win = clip.active_window()
        if win is not None:
            f0 = int(round((win[0] - 0.55) * FS_IMU)); f1 = int(round((win[1] + 0.9) * FS_IMU))
        else:
            nf = int(self.rest_s * FS_IMU)
            span = max(0, clip.n_frames - nf - 40)
            f0 = 20 + (self._rng.randrange(span) if span > 0 else 0); f1 = f0 + nf
        return _Seg(clip, f0, f1 + self.xf)                    # xf extra tail frames are consumed by the next cross-fade

    def _append(self, seg):
        """Append seg; its head is cross-faded with the buffer tail (equal-power on EMG, linear IMU/P0/joints, slerp on rotation)."""
        n_old = len(self._f_lab)
        xf = min(self.xf, n_old, len(seg))
        if xf <= 0:
            self._emg = np.concatenate([self._emg, seg.emg], axis=1)
            for f in _FRAME_FIELDS:
                setattr(self, "_f_" + f, np.concatenate([getattr(self, "_f_" + f), getattr(seg, f)]))
        else:
            w = (np.arange(xf) + 0.5) / xf                                    # 0 -> old, 1 -> new
            we = (np.arange(xf * SPF) + 0.5) / (xf * SPF)
            blend_e = (self._emg[:, -xf * SPF:] * np.cos(we * np.pi / 2) + seg.emg[:, :xf * SPF] * np.sin(we * np.pi / 2)).astype(np.float32)
            self._emg = np.concatenate([self._emg[:, :-xf * SPF], blend_e, seg.emg[:, xf * SPF:]], axis=1)
            for f in ("imu", "P0", "local"):
                old, new = getattr(self, "_f_" + f), getattr(seg, f)
                ww = w.reshape((-1,) + (1,) * (old.ndim - 1))
                setattr(self, "_f_" + f, np.concatenate([old[:-xf], old[-xf:] * (1 - ww) + new[:xf] * ww, new[xf:]]))
            Rb = _slerp_blend(self._f_R[-xf:], seg.R[:xf], w)
            self._f_R = np.concatenate([self._f_R[:-xf], Rb, seg.R[xf:]])
            lab_b = np.where(w < 0.5, self._f_lab[-xf:], seg.lab[:xf]).astype(np.int8)
            self._f_lab = np.concatenate([self._f_lab[:-xf], lab_b, seg.lab[xf:]])
        self._info = seg.info

    def _fill(self, min_frames):
        """Keep >= min_frames frames buffered AND a full cross-fade tail beyond them (the tail is still to be blended)."""
        guard = 0
        while (len(self._f_lab) < min_frames + self.xf or self._emg.shape[1] < (min_frames + self.xf) * SPF - SPF) and guard < 60:
            self._append(self._segment(self._next_class()))
            guard += 1

    def _truncate(self, keep_frames):
        k = min(len(self._f_lab), keep_frames)
        end_emg = (self._n_imu + k) * SPF - self._n_emg                       # EMG kept up to the same absolute time as the frames
        self._emg = self._emg[:, :max(0, end_emg)]
        for f in _FRAME_FIELDS:
            setattr(self, "_f_" + f, getattr(self, "_f_" + f)[:k])

    def _compose_pose(self, i):
        if i >= len(self._f_P0):
            return None
        R = self._f_R[i]
        joints = self._f_P0[i][None, :] + self._f_local[i] @ R.T
        return dict(joints=joints.astype(np.float32), rot=R.astype(np.float32))

    def _to_mV(self, emg_V, first_sample_index):
        """Electrode-referred volts -> mV at the ADC pin like the hardware: DC 1650 + gain*(v + hum)*1000, clipped to the ADC range.
        Hum = hum_uV (peak, electrode-referred) * sum_k a_k sin(2 pi 50 k t + phase), k=1,2,3 with a = 1, 0.05, 0.15 (continuous across chunks)."""
        v = emg_V.astype(np.float64).T.copy()                                 # (N,2) volts
        if self.add_hum and self.hum_uV > 0 and v.shape[0] > 0:
            t = (first_sample_index + np.arange(v.shape[0])) / FS_EMG
            for ch in range(2):
                for m, a in HUM_HARMONICS:
                    v[:, ch] += self.hum_uV * 1e-6 * a * np.sin(2 * np.pi * self.hum_hz * m * t + self._hum_phase[ch] * m)
        out = DC_MV + v * 1000.0 * np.asarray(self.gains)[None, :]
        return np.clip(out, 0.0, 3300.0).astype(np.float32)


# ====================================================================================================================
# bench2ch encoding (REAL frames, same bytes as v3/bench2ch/bench2ch.ino, via bench_check.encode_*)
# ====================================================================================================================
NPF = 50                                                                      # samples per DATA frame (= bench_check.NPF)
INFO_PONG = b"pong bench2ch fw1 ch1=GPIO1 ch2=GPIO2 2000Hz"                   # exact text of bench2ch.ino case 'P'


def info_frame(text=INFO_PONG):
    """INFO (type 3) frame, e.g. the answer to the 'P' ping."""
    return _bench_check().encode_frame(3, bytes(text))


class Bench2chEncoder:
    """Stateful encoder: push(emg_mV[N,2]) -> bytes of every complete 50-sample DATA frame (remainder carried to the next call).
    seq +1 per frame, t_us = t0_us + seq*25000 (50 samples at 2000 Hz), missed = 0, flags = 0 (bit0 self-test, bit1 dropped)."""
    def __init__(self, seq0=0, t0_us=5_000_000, flags=0):
        self.seq = seq0
        self.t0_us = t0_us
        self.flags = flags
        self.missed = 0
        self._rem = np.zeros((0, 2))

    def push(self, emg_mV):
        x = np.vstack([self._rem, np.asarray(emg_mV, np.float64).reshape(-1, 2)])
        nfr = x.shape[0] // NPF
        self._rem = x[nfr * NPF:]
        enc = _bench_check().encode_data
        q = np.clip(np.rint(x[:nfr * NPF]), 0, 65535).astype("<u2")
        out = bytearray()
        for k in range(nfr):
            t_us = (self.t0_us + self.seq * NPF * 1_000_000 // FS_EMG) & 0xFFFFFFFF
            out += enc(self.seq, t_us, self.missed, self.flags, q[k * NPF:(k + 1) * NPF])
            self.seq += 1
        return bytes(out)


def frames_as_bench2ch(emg_mV, seq0=0, t0_us=5_000_000, flags=0):
    """Stateless helper: emg_mV[N,2] (mV at ADC pin) -> REAL bench2ch DATA frames (n=50 samples each).
    Returns (bytes, n_frames, n_samples_used); a trailing N % 50 samples is NOT encoded (use Bench2chEncoder to carry it)."""
    e = Bench2chEncoder(seq0, t0_us, flags)
    b = e.push(emg_mV)
    return b, e.seq - seq0, (e.seq - seq0) * NPF


# ====================================================================================================================
# CLI
# ====================================================================================================================
def _selftest(seconds=10.0, dt=0.05):
    s = SimStreamer(add_hum=True, seed=1)
    s.start("auto")
    shapes, labs, E, I = set(), [], [], []
    t, t_w = 0.0, time.time()
    while t < seconds:
        c = s.pull(dt)
        shapes.add((c["emg_mV"].shape, c["imu"].shape))
        labs.append(c["truth_label"]); E.append(c["emg_mV"]); I.append(c["imu"])
        t = c["t_end"]
    E = np.vstack(E); I = np.vstack(I)
    seq = [l for i, l in enumerate(labs) if i == 0 or labs[i - 1] != l]
    print(f"simulated {t:.2f} s in {time.time() - t_w:.2f} s wall; subject {s.subject}")
    print("chunk shapes (emg, imu):", sorted(shapes), " total EMG", E.shape, "IMU", I.shape)
    print("EMG mV mean per ch:", E.mean(0).round(2), " std:", E.std(0).round(2))
    print("truth sequence:", " -> ".join(seq))


def export_poses(path=None, seconds=26.0, hz=20, seed=1):
    """Dump auto-cycle poses (+ truth label) at `hz` as JSON for web/hand_test.html. Default: cache/hand_test_poses.json."""
    path = Path(path or ROOT / "cache" / "hand_test_poses.json")
    s = SimStreamer(add_hum=False, seed=seed)
    s.start("auto")
    out, t = [], 0.0
    while t < seconds:
        c = s.pull(1.0 / hz)
        out.append(dict(t=round(c["t_end"], 3), label=c["truth_label"], joints=np.round(c["pose"]["joints"], 4).tolist(),
                        rot=np.round(c["pose"]["rot"], 4).tolist()))
        t = c["t_end"]
    path.write_text(json.dumps(dict(hz=hz, subject=s.subject, frames=out)))
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mirage.simsrc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="pre-generate the sim clip cache")
    b.add_argument("--procs", type=int, default=3)
    b.add_argument("--force", action="store_true")
    b.add_argument("--subjects", type=int, nargs="*", default=list(DEFAULT_SUBJECTS))
    b.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    sub.add_parser("info", help="list cached clips")
    ep = sub.add_parser("export-poses", help="write cache/hand_test_poses.json for web/hand_test.html")
    t = sub.add_parser("selftest", help="stream ~10 s of simulated time and print stats")
    t.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_cache(a.subjects, a.seeds, procs=a.procs, force=a.force)
    elif a.cmd == "info":
        fs = cache_index()
        print(f"{len(fs)} clips in {CACHE_DIR}")
        for p in fs[:12]:
            print(" ", p.name)
    elif a.cmd == "export-poses":
        print(export_poses())
    elif a.cmd == "selftest":
        _selftest(a.seconds)


if __name__ == "__main__":
    main()
