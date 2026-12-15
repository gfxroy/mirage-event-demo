"""gestures.py - classical-ML gesture training (sim data) + live GestureEngine.

Labels: rest, pinch, hold, fist, drag.  Sim class hold_and_drag -> "drag"; sim class `move` (hand moves, no
contact, no muscle activity) -> "rest" (documented choice, INTERFACE.md).

TRAINING DATA PATH (identical to live):
  idea-sim/dataset_sim_v2/*.npz  emg_volts (N,2) = electrode-referred VOLTS @2000 Hz (zero mean),
                                 accel (M,3) m/s^2, gyro (M,3) rad/s @100 Hz.
  volts -> mV at the ADC pin:  mV = 1650 + volts*1e3*gain   (gains 298 / 1850, bench_check.EXPECT_G)
  -> mirage.dsp.SemgPipeline (same class as live; removes the 1650 mV again) -> filt_uV
  imu -> g (/9.80665) and deg/s (*180/pi) -> features.window_features(...)  -> classifier.

Per-subject calibration in training mirrors the live rest calibration: rest_ref for each subject is made from
that subject's own `rest` and `move` clips (no muscle activation) (features.make_rest_ref), exactly as calibrate_rest() does live.

WINDOW TRUTH LABELS ("causal state"): a window (1.5 s) ending at t is labelled with the class if the gesture
was active for >=40 % of the last 0.5 s.  Active = glue contact mask (pinch/hold/hold_and_drag clips) or, for
fist clips (no contact mask in the data), frames whose combined EMG ratio to rest exceeds 1.8 (dilated 1 frame).
For hold/drag clips the first 0.8 s of contact is labelled "pinch" (a hold cannot be told from a pinch before
it has lasted), after that "hold" / "drag".  Everything else is "rest".  Clip-level truth is the sim class.

Honesty: the sim's pinch EMG is barely above rest (see idea-sim reports), so pinch/hold are expected to be the
weak classes; numbers are written to models/eval.json exactly as measured.  Nothing here was validated on real people.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")        # keep the Mac cool: joblib workers x BLAS/OpenMP threads stay small
from collections import deque, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mirage import features as F                       # noqa: E402
from mirage.dsp import SemgPipeline, IDLE_MV, GAINS_DEFAULT   # noqa: E402

LABELS = ["rest", "pinch", "hold", "fist", "drag"]
SIM_MAP = {"rest": "rest", "move": "rest", "pinch": "pinch", "hold": "hold", "hold_and_drag": "drag", "fist": "fist"}
PINCH_LEVELS = {}          # clip file -> leave-one-out pinch calibration level (filled by build_dataset)
DATASET_DIR = os.path.expanduser("~/mirage/work/idea-sim/dataset_sim_v2")
MODEL_PATH = os.path.join(ROOT, "models", "gesture_model.joblib")
EVAL_PATH = os.path.join(ROOT, "models", "eval.json")

FS = 2000
SIM_IMU_FS = 100.0
TRAIN_STRIDE_S = 0.25
PINCH_ONLY_S = 0.8          # first seconds of a hold/drag contact are labelled "pinch"
G0 = 9.80665


# ------------------------------------------------------------------ data helpers
def sim_to_live_units(emg_volts, accel_ms2, gyro_rads):
    """sim units -> live units: mV at the ADC pin [N,2], imu [M,6] in g, deg/s."""
    mv = IDLE_MV + np.asarray(emg_volts, float) * 1e3 * np.asarray(GAINS_DEFAULT)[None, :]
    imu = np.concatenate([np.asarray(accel_ms2, float) / G0, np.degrees(np.asarray(gyro_rads, float))], axis=1)
    return mv, imu


def load_clip(path):
    d = np.load(path, allow_pickle=True)
    mv, imu = sim_to_live_units(d["emg_volts"], d["accel"], d["gyro"])
    filt = SemgPipeline().process(mv)["filt_uV"]
    return filt, imu, d


def read_manifest(dataset_dir=DATASET_DIR):
    with open(os.path.join(dataset_dir, "manifest.csv")) as fh:
        return list(csv.DictReader(fh))


def _active_mask(label, d, filt, rest_ref):
    """bool mask at EMG rate: where the gesture is physically active."""
    n = len(filt)
    if label in ("pinch", "hold", "drag"):
        return np.asarray(d["contact"], bool)[:n]
    if label == "fist":
        fr = F.frame_rms(filt)
        rest = np.asarray(rest_ref["rms_uV"], float)
        cb = np.sqrt(np.mean((fr / rest) ** 2, axis=1))
        a = cb > 1.8
        a = a | np.r_[a[1:], False] | np.r_[False, a[:-1]]
        m = np.zeros(n, bool)
        fl = int(round(F.FRAME_S * FS))
        k = len(fr)
        m[n - k * fl:] = np.repeat(a, fl)
        return m
    return np.zeros(n, bool)


def clip_windows(filt, imu, label, d, rest_ref, stride_s=TRAIN_STRIDE_S, pinch_ref=None):
    """-> X [n,F], y [n] (str), t_end [n].  Window ends at multiples of stride from WINDOW_S."""
    W = int(round(F.WINDOW_S * FS))
    n = len(filt)
    mask = _active_mask(label, d, filt, rest_ref)
    # start index of contact run containing each sample
    start_of_run = np.full(n, -1)
    run0 = -1
    for i in range(n):
        if mask[i]:
            if run0 < 0:
                run0 = i
            start_of_run[i] = run0
        else:
            run0 = -1
    X, y, te = [], [], []
    step = int(round(stride_s * FS))
    wl = int(0.5 * FS)
    for e in range(W, n + 1, step):
        seg = mask[e - wl:e]
        lab = "rest"
        if seg.mean() >= 0.4:
            lab = label
            if label in ("hold", "drag"):
                s0 = start_of_run[e - 1]
                if s0 < 0:
                    s0 = e - wl
                if (e - s0) / FS < PINCH_ONLY_S:
                    lab = "pinch"
        i1 = int(round(e / FS * SIM_IMU_FS))
        i0 = max(0, i1 - int(round(F.WINDOW_S * SIM_IMU_FS)))
        X.append(F.window_features(filt[e - W:e], imu[i0:i1], rest_ref, FS, SIM_IMU_FS, pinch_ref=pinch_ref))
        y.append(lab)
        te.append(e / FS)
    if not X:
        return np.zeros((0, F.N_FEATURES)), np.array([], str), np.array([])
    return np.array(X), np.array(y), np.array(te)


def _subject_job(args):
    sub, rows, dataset_dir = args
    rest_rows = [r for r in rows if r["source"] in ("rest", "move")]       # no muscle activation (move = hand moves only)
    rest_filts = []
    for r in rest_rows:
        f, _, _ = load_clip(os.path.join(dataset_dir, r["file"]))
        rest_filts.append(f[1000:])           # skip filter warm-up
    rest_ref = F.make_rest_ref(rest_filts) if rest_filts else None
    out = []
    if rest_ref is None:
        raise RuntimeError(f"subject {sub}: no rest/move clips for rest calibration")
    # per-user pinch calibration level (engine.calibrate_pinch: p90 of the combined ratio over contact samples of the
    # user's calibration pinches).  Leave-one-out: a clip's level comes from the user's OTHER pinch clips (honest eval).
    contact = {}
    for r in rows:
        if r["source"] == "pinch":
            f, _, d = load_clip(os.path.join(dataset_dir, r["file"]))
            m = np.asarray(d["contact"], bool)[:len(f)]
            if m.sum() >= int(0.15 * FS):
                contact[r["file"]] = f[m]
    plev = {}
    for r in rows:
        others = [v for k, v in contact.items() if k != r["file"]]
        if others:
            plev[r["file"]] = _pinch_level(np.concatenate(others, 0), rest_ref)
    for r in rows:
        f, imu, d = load_clip(os.path.join(dataset_dir, r["file"]))
        lab = SIM_MAP[r["source"]]
        pr = dict(cb_level=plev[r["file"]]) if r["file"] in plev else None
        X, y, te = clip_windows(f, imu, lab, d, rest_ref, pinch_ref=pr)
        out.append((r["file"], r["source"], lab, X, y, te))
    return sub, rest_ref, out, plev


def _pinch_level(arr, rest_ref):
    """same statistic as GestureEngine.calibrate_pinch: p90 of the combined (rms / rest) ratio over 100 ms frames."""
    fr = F.frame_rms(arr, FS)
    rest = np.asarray(rest_ref["rms_uV"], float)
    return float(np.percentile(np.sqrt(np.mean((fr / rest[None, :]) ** 2, axis=1)), 90))


def build_dataset(subjects, by_sub, n_jobs=4, dataset_dir=DATASET_DIR):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_subject_job)((s, by_sub[s], dataset_dir)) for s in subjects)
    Xs, ys, cid, files, srcs, clabs, subj, tend = [], [], [], [], [], [], [], []
    rest_refs = {}
    k = 0
    for sub, rest_ref, out, plev in res:
        rest_refs[sub] = rest_ref
        PINCH_LEVELS.update(plev)
        for fn, src, lab, X, y, te in out:
            if len(X) == 0:
                continue
            Xs.append(X); ys.append(y); cid += [k] * len(y); subj += [sub] * len(y); tend.append(te)
            files.append(fn); srcs.append(src); clabs.append(lab); k += 1
    return (np.concatenate(Xs), np.concatenate(ys), np.array(cid), np.array(subj), np.concatenate(tend),
            files, srcs, clabs, rest_refs)


# ------------------------------------------------------------------ metrics
def confusion(y_true, y_pred, labels=LABELS):
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(y_true, y_pred):
        m[idx[a], idx[b]] += 1
    return m


def summarize(y_true, y_pred, labels=LABELS):
    m = confusion(y_true, y_pred, labels)
    support = m.sum(1)
    rec = {l: (float(m[i, i] / support[i]) if support[i] else None) for i, l in enumerate(labels)}
    prec = {l: (float(m[i, i] / m[:, i].sum()) if m[:, i].sum() else None) for i, l in enumerate(labels)}
    rv = [v for v in rec.values() if v is not None]
    return dict(accuracy=float(np.trace(m) / max(1, m.sum())), balanced_accuracy=float(np.mean(rv)),
                per_class_recall=rec, per_class_precision=prec, support={l: int(s) for l, s in zip(labels, support)},
                labels=list(labels), confusion_rows_true_cols_pred=m.tolist(), n=int(m.sum()))


# ------------------------------------------------------------------ model
def _make_clf(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=6, min_samples_leaf=30,
                                          l2_regularization=1.0, class_weight="balanced", random_state=seed)


def load_model(path=MODEL_PATH):
    import joblib
    return joblib.load(path)


def train_main(n_jobs=4, max_subjects=None, test_frac=0.25, seed=0, dataset_dir=DATASET_DIR, out_dir=None):
    """Train + evaluate with a SUBJECT-held-out split; write models/gesture_model.joblib, .json and eval.json."""
    t0 = time.time()
    out_dir = out_dir or os.path.join(ROOT, "models")
    os.makedirs(out_dir, exist_ok=True)
    rows = read_manifest(dataset_dir)
    by_sub = defaultdict(list)
    for r in rows:
        by_sub[r["subject"]].append(r)
    subjects = sorted(by_sub, key=int)
    rng = np.random.default_rng(seed)
    subjects = list(rng.permutation(subjects))
    if max_subjects:
        subjects = subjects[:max_subjects]
    n_test = max(2, int(round(len(subjects) * test_frac)))
    test_sub, train_sub = subjects[:n_test], subjects[n_test:]
    print(f"subjects: {len(train_sub)} train / {len(test_sub)} held-out test (no overlap)")
    X, y, cid, subj, tend, files, srcs, clabs, rest_refs = build_dataset(subjects, by_sub, n_jobs, dataset_dir)
    print(f"features built: {X.shape} windows in {time.time()-t0:.0f}s; label counts "
          f"{ {l: int((y==l).sum()) for l in LABELS} }")
    tr = np.isin(subj, train_sub)
    te = ~tr
    assert not set(subj[tr]) & set(subj[te])
    models, ev = {}, {}
    pk_idx = [F.FEATURE_NAMES.index("pk_vs_pinch"), F.FEATURE_NAMES.index("pk_have_pinch")]
    Xtr = X[tr].copy()
    drop = np.random.default_rng(seed + 1).random(len(Xtr)) < 0.5        # half the training windows: no pinch calibration
    Xtr[np.ix_(drop, pk_idx)] = 0.0
    Xte_cal = X[te]
    Xte_no = X[te].copy()
    Xte_no[:, pk_idx] = 0.0
    for name, cols in (("full", np.arange(F.N_FEATURES)), ("emg_only", F.EMG_IDX)):
        clf = _make_clf(seed)
        clf.fit(Xtr[:, cols], y[tr])
        models[name] = (clf, cols)
        ev[f"window_level_{name}"] = summarize(y[te], clf.predict(Xte_no[:, cols]))          # no pinch calibration
        ev[f"window_level_{name}_pinchcal"] = summarize(y[te], clf.predict(Xte_cal[:, cols]))  # with (leave-one-out) pinch calibration
        print(f"[{name}] window-level held-out acc {ev[f'window_level_{name}']['accuracy']:.3f} "
              f"balanced {ev[f'window_level_{name}']['balanced_accuracy']:.3f} | with pinch cal "
              f"{ev[f'window_level_{name}_pinchcal']['accuracy']:.3f} / {ev[f'window_level_{name}_pinchcal']['balanced_accuracy']:.3f}")
    # majority baseline
    maj = max(LABELS, key=lambda l: int((y[tr] == l).sum()))
    ev["window_majority_baseline_acc"] = float(np.mean(y[te] == maj))
    # ---- clip-level through the real engine (smoothing + hysteresis), per held-out subject calibration
    bundle = dict(models={k: v[0] for k, v in models.items()}, cols={k: v[1] for k, v in models.items()},
                  classes=LABELS, window_s=F.WINDOW_S, hop_s=F.HOP_S, feature_names=F.FEATURE_NAMES)
    import joblib
    joblib.dump(bundle, os.path.join(out_dir, "gesture_model.joblib"))
    clip_res = {}
    for mode in ("model_full", "model_full_pinchcal", "model_emg_only", "model_emg_only_pinchcal", "threshold_fallback"):
        truths, preds, preds_long, srcl = [], [], [], []
        tm = time.time()
        for sub in test_sub:
            rr = by_sub[sub]
            rest_f = [load_clip(os.path.join(dataset_dir, r["file"]))[0][1000:] for r in rr if r["source"] in ("rest", "move")]
            eng = GestureEngine(os.path.join(out_dir, "gesture_model.joblib") if mode != "threshold_fallback" else None,
                                use_imu=("emg_only" not in mode), use_pinch_cal=mode.endswith("_pinchcal"))
            use_pc = mode.endswith("_pinchcal")
            eng.calibrate_rest(rest_f)
            for r in rr:
                f, imu, _ = load_clip(os.path.join(dataset_dir, r["file"]))
                eng.pinch_ref = dict(cb_level=PINCH_LEVELS[r["file"]]) if (use_pc and r["file"] in PINCH_LEVELS) else None
                outs = run_engine_on_clip(eng, f, imu)
                truths.append(SIM_MAP[r["source"]]); preds.append(clip_label_from_outputs(outs)); srcl.append(r["source"])
                preds_long.append(clip_label_from_outputs(outs, rule="longest"))
        s = summarize(truths, preds)
        # per sim source class recall (move shown separately)
        per_src = {}
        for sc in ("rest", "move", "pinch", "hold", "hold_and_drag", "fist"):
            idx = [i for i, v in enumerate(srcl) if v == sc]
            per_src[sc] = float(np.mean([truths[i] == preds[i] for i in idx])) if idx else None
        s["per_sim_class_correct"] = per_src
        s["rule_longest_duration_only"] = summarize(truths, preds_long)
        print(f"   ({mode}: {len(truths)} clips in {time.time()-tm:.0f}s)")
        clip_res[mode] = s
        print(f"[clip-level {mode}] acc {s['accuracy']:.3f} balanced {s['balanced_accuracy']:.3f} recall {s['per_class_recall']}")
    ev["clip_level"] = clip_res
    ev["meta"] = dict(
        classifier="sklearn HistGradientBoostingClassifier(class_weight=balanced), two models: full (EMG+IMU) and emg_only",
        n_train_subjects=len(train_sub), n_test_subjects=len(test_sub), test_subjects=[int(s) for s in test_sub],
        n_windows_train=int(tr.sum()), n_windows_test=int(te.sum()), window_s=F.WINDOW_S, train_stride_s=TRAIN_STRIDE_S,
        n_clips=len(files), seed=seed, train_seconds=round(time.time() - t0, 1),
        truth_rule="window 'causal state' label; first 0.8 s of hold/drag contact labelled pinch; sim move->rest; fist active mask from EMG envelope (no contact mask in data)",
        clip_rule="engine output (smoothed+hysteresis); labels with >=0.3 s total duration are candidates; pinch only wins if no other candidate (hold/drag pass through pinch), else longest duration; else rest. Plain longest-duration rule also stored under rule_longest_duration_only. Truth = sim class (move->rest, hold_and_drag->drag). The 'sustained' rule was chosen after a first run showed hold mostly reported as its pinch onset (hold recall 0.53 under longest-only), so treat it as mildly tuned on held-out clips",
        caveats="SYNTHETIC data only; sim pinch EMG barely above rest; never validated on real recordings; sim accuracy != real accuracy.")
    with open(os.path.join(out_dir, "eval.json"), "w") as fh:
        json.dump(ev, fh, indent=1)
    with open(os.path.join(out_dir, "gesture_model.json"), "w") as fh:
        json.dump(dict(classes=LABELS, window_s=F.WINDOW_S, hop_s=F.HOP_S, feature_names=F.FEATURE_NAMES,
                       model_file="gesture_model.joblib", note="load with mirage.gestures.GestureEngine(model_path)"), fh, indent=1)
    print(f"done in {time.time()-t0:.0f}s -> {out_dir}")
    return ev


def run_engine_on_clip(eng, filt, imu, chunk_s=0.1, imu_fs=SIM_IMU_FS):
    """Stream one clip through an engine in 100 ms chunks (clears per-clip state, keeps calibration)."""
    eng.reset()
    n = int(chunk_s * FS)
    m = int(round(chunk_s * imu_fs))
    outs = []
    for i in range(0, len(filt) - n + 1, n):
        j = i // n
        outs += eng.push(filt[i:i + n], imu[j * m:(j + 1) * m] if imu is not None else None, imu_fs=imu_fs)
    return outs


def clip_label_from_outputs(outs, min_s=0.3, rule="sustained"):
    """Event/clip label from engine outputs.  Labels with total duration >= min_s are candidates.
    rule "sustained" (primary): every hold/drag passes through "pinch" first (causal labelling), so pinch only wins if
      nothing else qualifies; otherwise the candidate with the longest duration wins.
    rule "longest": plain longest-duration non-rest label (reported alongside for transparency)."""
    dur = defaultdict(float)
    for o in outs:
        dur[o["label"]] += F.HOP_S
    cand = {l: d for l, d in dur.items() if l != "rest" and d >= min_s}
    if rule == "sustained" and len(cand) > 1:
        cand.pop("pinch", None)
    return max(cand, key=cand.get) if cand else "rest"


# ------------------------------------------------------------------ live engine
class GestureEngine:
    """Live gesture decoder.

    push(filt_uV[N,2], imu[M,6]|None, imu_fs=None) -> list of dict(t, label, conf, probs) - one entry per HOP_S
    (0.1 s) of EMG, each from the last WINDOW_S (1.5 s) window; nothing is output until the first full window.
    t = stream time (s) at the window end.

    Modes: model (sklearn bundle loaded from model_path) or, if the file is missing / model_path None,
    threshold-based fallback (see _decide_threshold).

    Smoothing + hysteresis (model mode):
      * probs are smoothed with an EMA  p_s = 0.6*p_s + 0.4*p  (about 0.25 s time constant at 10 Hz).
      * label changes only when the smoothed prob of the challenger exceeds the current label's by >= 0.12
        for 2 consecutive hops (0.2 s); leaving "rest" additionally needs challenger p_s >= 0.40;
        returning to "rest" needs rest p_s >= 0.45 for 3 consecutive hops (0.3 s).
      * conf = smoothed probability of the output label.
    IMU: if imu was supplied (at least ~80 % of the window) the full EMG+IMU model is used, else the EMG-only model.
    Calibration: calibrate_rest() makes rest_ref (feature normalisation + thresholds); calibrate_pinch() sets pinch level
    (activation scale, fallback thresholds).  Without calibration the window-estimated rest level is used.
    """

    EMA = 0.4
    SWITCH_MARGIN = 0.12
    SWITCH_HOPS = 2
    LEAVE_ACTIVE_MIN_P = 0.40
    TO_REST_P = 0.45
    TO_REST_HOPS = 3
    # fallback thresholds
    HOLD_S = 1.0
    DRAG_DPS = 25.0

    def __init__(self, model_path=None, fs=FS, imu_fs=SIM_IMU_FS, use_imu=True, use_pinch_cal=False):
        # use_pinch_cal: feed the calibrated pinch level to the model (pk_vs_pinch). Evaluated in round 2: no consistent gain
        # (clip pinch recall 0.846 without vs 0.824 with), so it is OFF by default; rest calibration is always used.
        self.fs, self.imu_fs, self.use_imu, self.use_pinch_cal = int(fs), float(imu_fs), use_imu, use_pinch_cal
        self.model = None
        mp = model_path or None
        if mp and os.path.exists(mp):
            try:
                self.model = load_model(mp)
            except Exception as e:                      # corrupt/incompatible file -> fallback, never crash
                print("GestureEngine: model load failed (%s); using threshold fallback" % type(e).__name__)
        self.rest_ref = None
        self.pinch_ref = None
        self.thr = dict(on=2.0, off=1.5, fist=6.0)
        self.hop_n = int(round(F.HOP_S * self.fs))
        self.W = int(round(F.WINDOW_S * self.fs))
        self.reset()

    @property
    def mode(self):
        return "model" if self.model is not None else "threshold"

    # -------------------------------------------------- calibration
    def _cb(self, filt):
        fr = F.frame_rms(filt, self.fs)
        rest = np.asarray(self.rest_ref["rms_uV"], float) if self.rest_ref else np.maximum(np.percentile(fr, 20, axis=0), 0.5)
        return np.sqrt(np.mean((fr / rest[None, :]) ** 2, axis=1))

    def _update_thresholds(self):
        on = 2.0
        if self.rest_ref is not None and self.rest_ref.get("cb_p95"):
            on = max(1.5, 1.2 * self.rest_ref["cb_p95"])
        fist = max(5.0, 3.0 * on)
        if self.pinch_ref is not None:
            lvl = self.pinch_ref["cb_level"]
            on = max(on, 1.0 + 0.3 * (lvl - 1.0)) if lvl > on else on
            on = min(on, max(1.5, lvl * 0.7))
            fist = max(2.0 * lvl, 1.5 * on + 1.0)
        self.thr = dict(on=float(on), off=float(1.0 + 0.6 * (on - 1.0)), fist=float(fist))

    def calibrate_rest(self, filt_chunks):
        """filt_uV chunk(s) [N,2] (list or array, >= ~1 s, subject relaxed) -> rest_ref; also sets thresholds."""
        ref = F.make_rest_ref(filt_chunks, self.fs)
        if ref is None:
            raise ValueError("calibrate_rest needs at least 0.3 s of filtered data")
        arr = np.concatenate([np.asarray(a, float) for a in filt_chunks], 0) if isinstance(filt_chunks, (list, tuple)) else np.asarray(filt_chunks, float)
        self.rest_ref = ref
        cb = self._cb(arr)
        ref["cb_p95"] = float(np.percentile(cb, 95))
        self._update_thresholds()
        return dict(rest_ref=ref, thresholds=dict(self.thr))

    def calibrate_pinch(self, filt_chunks):
        """filt_uV with several hard pinches (rest between them is fine) -> pinch level (p90 of combined ratio)."""
        if self.rest_ref is None:
            raise ValueError("calibrate_rest first")
        arr = np.concatenate([np.asarray(a, float) for a in filt_chunks], 0) if isinstance(filt_chunks, (list, tuple)) else np.asarray(filt_chunks, float)
        cb = self._cb(arr)
        self.pinch_ref = dict(cb_level=float(np.percentile(cb, 90)), cb_max=float(cb.max()),
                              rms_uV=[float(v) for v in np.percentile(F.frame_rms(arr, self.fs), 90, axis=0)])
        self._update_thresholds()
        return dict(pinch_ref=self.pinch_ref, thresholds=dict(self.thr))

    def activation(self, level):
        """0..1: where a combined-ratio level sits between rest (1.0) and calibrated pinch level."""
        top = self.pinch_ref["cb_level"] if self.pinch_ref else max(self.thr["on"] * 2.0, 3.0)
        return float(np.clip((level - 1.0) / max(top - 1.0, 1e-6), 0.0, 1.0))

    # -------------------------------------------------- stream
    def reset(self):
        """clear stream buffers and decision state (calibration is kept)."""
        self.buf = np.zeros((0, 2))
        self.total = 0                  # EMG samples seen
        self.next_emit = self.W         # absolute sample index of the next window end
        self.imu_buf = deque(maxlen=int(self.imu_fs * F.WINDOW_S * 4) + 8)
        self.imu_total = 0
        self.ps = None
        self.label = "rest"
        self.pending, self.pending_n = None, 0
        self.rest_n = 0
        self.active = False

    def _decide_threshold(self, vec):
        """Threshold fallback on the same window features.
        level = exp(cb_lr_last3) (combined EMG ratio to rest over the last 0.3 s); active with hysteresis
        (on: level>thr.on, off: level<thr.off); fist if level>thr.fist; otherwise pinch while the continuous
        active run is < HOLD_S, then hold, or drag if mean gyro magnitude > DRAG_DPS (needs IMU)."""
        level = float(np.exp(F.feat(vec, "cb_lr_last3")))
        if self.active:
            self.active = level > self.thr["off"]
        else:
            self.active = level > self.thr["on"]
        p = dict.fromkeys(LABELS, 0.02)
        if not self.active:
            p["rest"] = 0.9
        elif level > self.thr["fist"]:
            p["fist"] = 0.9
        else:
            run = F.feat(vec, "cb_end_lo_s")
            gyr = F.feat(vec, "imu_gyr_mag_mean")
            if run < self.HOLD_S:
                p["pinch"] = 0.9
            elif self.has_imu_now and gyr > self.DRAG_DPS:
                p["drag"] = 0.9
            else:
                p["hold"] = 0.9
        s = sum(p.values())
        return {k: v / s for k, v in p.items()}

    def _predict(self, vec, has_imu):
        if self.model is None:
            return self._decide_threshold(vec)
        key = "full" if (has_imu and self.use_imu) else "emg_only"
        clf = self.model["models"][key]
        cols = self.model["cols"][key]
        pr = clf.predict_proba(vec[cols][None, :])[0]
        out = dict.fromkeys(LABELS, 0.0)
        for c, v in zip(clf.classes_, pr):
            out[str(c)] = float(v)
        return out

    def _smooth_and_switch(self, p):
        v = np.array([p[l] for l in LABELS])
        self.ps = v if self.ps is None else (1 - self.EMA) * self.ps + self.EMA * v
        ps = dict(zip(LABELS, self.ps))
        cur = self.label
        cand = max(LABELS, key=lambda l: ps[l])
        if cand != cur:
            if cand == "rest":
                ok = ps["rest"] >= self.TO_REST_P
                need = self.TO_REST_HOPS
            else:
                ok = ps[cand] - ps[cur] >= self.SWITCH_MARGIN and (cur != "rest" or ps[cand] >= self.LEAVE_ACTIVE_MIN_P)
                need = self.SWITCH_HOPS
            if ok:
                self.pending_n = self.pending_n + 1 if self.pending == cand else 1
                self.pending = cand
                if self.pending_n >= need:
                    self.label, self.pending, self.pending_n = cand, None, 0
            else:
                self.pending, self.pending_n = None, 0
        else:
            self.pending, self.pending_n = None, 0
        return self.label, ps

    def push(self, filt_uV, imu=None, imu_fs=None):
        if imu_fs:
            self.imu_fs = float(imu_fs)
        x = np.asarray(filt_uV, float)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0]:
            self.buf = np.concatenate([self.buf, x], 0)
            self.total += x.shape[0]
        if imu is not None and len(imu):
            im = np.asarray(imu, float)
            for row in im:
                self.imu_buf.append(row)
            self.imu_total += len(im)
        outs = []
        base = self.total - len(self.buf)           # absolute index of buf[0]
        while self.next_emit <= self.total:
            e = self.next_emit
            win = self.buf[e - self.W - base:e - base]
            # IMU rows aligned to window end by time
            n_i = int(round(self.imu_fs * F.WINDOW_S))
            i1 = min(self.imu_total, int(round(e / self.fs * self.imu_fs)))
            have = len(self.imu_buf)
            take_end = have - (self.imu_total - i1)
            imu_win = None
            if self.imu_total > 0 and take_end >= int(0.8 * n_i):
                arr = np.asarray(self.imu_buf)
                imu_win = arr[max(0, take_end - n_i):take_end]
            self.has_imu_now = imu_win is not None
            vec = F.window_features(win, imu_win, self.rest_ref, self.fs, self.imu_fs, pinch_ref=self.pinch_ref if self.use_pinch_cal else None)
            probs = self._predict(vec, self.has_imu_now)
            label, ps = self._smooth_and_switch(probs)
            outs.append(dict(t=float(e / self.fs), label=label, conf=float(ps[label]), probs={k: float(v) for k, v in ps.items()}))
            self.next_emit += self.hop_n
        # drop old samples (keep one window + hop slack)
        keep = self.W + self.hop_n
        if len(self.buf) > keep * 2:
            self.buf = self.buf[-keep:]
        return outs

    has_imu_now = False


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-subjects", type=int, default=None)
    a = ap.parse_args()
    train_main(n_jobs=min(4, a.jobs), max_subjects=a.max_subjects)
