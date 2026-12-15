"""Tiny mock of the Mirage WS server (UI dev only). Serves web/ and /ws on port 8811.
Run: .venv/bin/python web/dev_mock.py
"""
import asyncio, json, math, os, time
import numpy as np
from scipy.signal import lfilter
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

WEB = os.path.dirname(os.path.abspath(__file__))
FS, FRAME_S, IMU_FS = 2000, 0.05, 100
GEST = ["rest", "pinch", "hold", "fist", "drag"]
AMP = {"rest": 3.0, "pinch": 45.0, "hold": 70.0, "fist": 160.0, "drag": 95.0}
CURL = {"rest": 0.15, "pinch": 0.5, "hold": 0.6, "fist": 1.0, "drag": 0.6}
SEQ = [("rest", 2.5), ("pinch", 4), ("rest", 2), ("hold", 4), ("rest", 2), ("fist", 4), ("rest", 2), ("drag", 5)]
app = FastAPI()


class State:
    def __init__(self):
        self.running = False
        self.gesture = "auto"
        self.hum = False
        self.t0 = 0.0
        self.sim_t = 0.0
        self.cal = ("idle", 0.0, "")
        self.cal_t0 = None
        self.env = 3.0
        self.mdf = []
        self.mdf_next = 0.0
        self.zi = [np.zeros(1), np.zeros(1)]
        self.rng = np.random.default_rng(1)
        self.n = 0


def truth_at(st):
    if st.gesture != "auto":
        return st.gesture
    tot = sum(d for _, d in SEQ)
    t = st.sim_t % tot
    for g, d in SEQ:
        if t < d:
            return g
        t -= d
    return "rest"


def make_frame(st):
    n = int(FS * FRAME_S)
    t_idx = (st.n * n + np.arange(n)) / FS
    truth = truth_at(st) if st.running else None
    raw, filt = [], []
    if st.running:
        st.sim_t += FRAME_S
        target = AMP[truth]
        st.env += (target - st.env) * 0.25
        for ch in range(2):
            w = st.rng.standard_normal(n)
            x, st.zi[ch] = lfilter([0.5, -0.5], [1, -0.6], w, zi=st.zi[ch])
            x = x / 0.55 * (st.env * (1.0 if ch == 0 else 0.6)) / 3 + st.rng.standard_normal(n) * 0.8
            hum = 38 * (1 if ch == 0 else 0.7) * np.sin(2 * np.pi * 50 * t_idx + ch)
            filt.append(x)
            raw.append(x + hum + 6 * np.sin(2 * np.pi * 0.3 * t_idx))  # raw always shows honest hum
    else:
        raw, filt = [[], []], [[], []]
    st.n += 1

    imu = orient = pose = None
    gesture = {"label": "rest", "conf": 0.0, "probs": {g: 0.2 for g in GEST}}
    metrics = None
    if st.running:
        k = 5
        ti = st.sim_t - FRAME_S + np.arange(k) / IMU_FS
        sway = 1.0 if truth == "drag" else 0.15
        acc = [[0.05 * sway * math.sin(2 * math.pi * 1.2 * t), 0.4 * sway * math.sin(2 * math.pi * 0.8 * t + 1), 1.0 + 0.05 * math.cos(2 * math.pi * 1.5 * t)] for t in ti]
        gyr = [[25 * sway * math.cos(2 * math.pi * 1.2 * t), 60 * sway * math.cos(2 * math.pi * 0.8 * t + 1), 10 * sway * math.sin(2 * math.pi * 2 * t)] for t in ti]
        imu = {"fs": IMU_FS, "acc": acc, "gyr": gyr}
        pitch = 12 * sway * math.sin(2 * math.pi * 0.8 * st.sim_t + 1) + 5
        roll = 20 * sway * math.sin(2 * math.pi * 1.2 * st.sim_t)
        orient = {"pitch": pitch, "roll": roll}
        cp, sp, cr, sr = math.cos(math.radians(pitch)), math.sin(math.radians(pitch)), math.cos(math.radians(roll)), math.sin(math.radians(roll))
        rot = [[cr, 0, sr], [sp * sr, cp, -sp * cr], [-cp * sr, sp, cp * cr]]
        c = CURL[truth] + 0.0
        joints = [[0, 0, 0]]
        xs = [-0.035, -0.015, 0.0, 0.015, 0.03]
        for f in range(5):
            bx = xs[f] if f else -0.03
            by = 0.09 if f else 0.03
            th = 0.0
            x, y, z = bx, by, 0.0
            seg = 0.035 if f else 0.03
            for j in range(4):
                th += c * 0.55
                y += seg * math.cos(th)
                z += seg * math.sin(th) * (-1)
                x += (0.012 * (-1 if f == 0 else 0))
                joints.append([x, y, z])
        pose = {"joints": joints, "rot": rot}
        lag_truth = truth
        p = np.full(5, 0.04) + st.rng.random(5) * 0.04
        p[GEST.index(lag_truth)] += 0.75 if lag_truth != "pinch" else 0.55
        p /= p.sum()
        lab = GEST[int(np.argmax(p))]
        gesture = {"label": lab, "conf": float(p.max()), "probs": {g: float(v) for g, v in zip(GEST, p)}}
        act = float(min(1, st.env / 160))
        if st.sim_t >= st.mdf_next and act > 0.15:
            st.mdf.append([round(st.sim_t, 1), 95 - 0.8 * st.sim_t + float(st.rng.normal(0, 1.5))])
            st.mdf = st.mdf[-60:]
            st.mdf_next = st.sim_t + 2
        metrics = {"activation": act, "rms_uV": [float(st.env * 0.35), float(st.env * 0.22)], "snr_db": [18.5 + act * 4, 15.2 + act * 4], "quality": "GOOD",
                   "hum_uV": [38.0, 26.6], "median_freq_hz": [88.2 - 0.3 * st.sim_t, 82.0],
                   "fatigue": {"slope_hz_per_min": -48.0, "trend": "falling" if len(st.mdf) > 4 else "insufficient_data", "mdf_history": st.mdf}}
    # calibration
    if st.cal_t0 is not None:
        e = time.time() - st.cal_t0
        if e < 3:
            st.cal = ("rest", e / 6, "Relax your hand")
        elif e < 6:
            st.cal = ("pinch", e / 6, "Pinch thumb and index")
        else:
            st.cal = ("done", 1.0, "Calibration complete")
            st.cal_t0 = None
    state, prog, msg = st.cal
    return {"type": "frame", "t": time.time() - st.t0, "fs": FS, "raw": [list(map(float, r)) for r in raw], "filt": [list(map(float, r)) for r in filt],
            "imu": imu, "orient": orient, "pose": pose, "gesture": gesture, "truth": truth, "metrics": metrics,
            "device": {"mode": "sim" if st.running else "none", "port": None, "status": "simulator running" if st.running else "no device"},
            "cal": {"state": state, "progress": prog, "msg": msg}, "hum_filter": st.hum,
            "sim": {"running": st.running, "gesture": st.gesture}}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    st = State()
    st.t0 = time.time()
    await sock.send_text(json.dumps({"type": "hello", "ai_enabled": False, "gestures": GEST, "version": "mock-0"}))

    async def rx():
        while True:
            m = json.loads(await sock.receive_text())
            c = m.get("cmd")
            if c == "sim_start":
                st.running = True; st.gesture = m.get("gesture", "auto")
            elif c == "sim_stop":
                st.running = False
            elif c == "sim_reset":
                st.sim_t = 0; st.mdf = []; st.mdf_next = 0; st.cal = ("idle", 0.0, "")
            elif c == "sim_gesture":
                st.gesture = m.get("gesture", "auto")
            elif c == "calibrate":
                st.cal_t0 = time.time()
            elif c == "hum":
                st.hum = bool(m.get("on"))
            elif c == "ai":
                await sock.send_text(json.dumps({"type": "ai", "enabled": False, "text": "", "busy": False}))

    task = asyncio.create_task(rx())
    try:
        nxt = time.time()
        while not task.done():
            await sock.send_text(json.dumps(make_frame(st)))
            nxt += FRAME_S
            await asyncio.sleep(max(0, nxt - time.time()))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8811, log_level="warning")
