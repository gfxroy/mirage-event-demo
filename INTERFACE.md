# INTERFACE CONTRACT (all build agents must follow; folder = event_demo/, port 8800, never /tmp)
Code layout (python package `mirage/` inside event_demo, run with event_demo/.venv python 3.12 created with --system-site-packages):
- mirage/config.py      .env loader (manual parse; never print/log values), constants
- mirage/dsp.py         [AGENT A]
- mirage/features.py    [AGENT A]
- mirage/gestures.py    [AGENT A]  (train + live engine)
- mirage/metrics.py     [AGENT A]
- mirage/simsrc.py      [AGENT B]  sim cache + live sim streamer
- web/hand3d.js (+ page pieces) [AGENT B]
- mirage/protocol.py, mirage/sources.py, mirage/server.py, mirage/ai.py, web/index.html app.js style.css, run.sh, "Mirage Demo.command" [AGENT C]
Units/conventions: EMG chunks are float32 array [N,2] in **mV at the ADC pin** (idle ~1650, same as bench2ch frames), fs=2000 Hz, ch0=ch1 (GPIO1, gain EXPECT_G 298), ch1=ch2 (GPIO2, gain 1850) - gains from v3/bench2ch/bench_check.py EXPECT_G (read it, do not guess). Electrode-referred uV = (mV - dc)*1000/gain. IMU: float32 [M,6] = ax,ay,az in **g**, gx,gy,gz in **deg/s**, with its own rate imu_fs (sim 100 Hz, wristband text 50 Hz). Pose: joint_positions [21,3] metres + wrist_rot [3,3] at 100 Hz (sim only).
Gesture labels (exact strings): "rest","pinch","hold","fist","drag"  (sim class hold_and_drag -> "drag"; sim class `move` (no contact) -> "rest", say so in docs).

## dsp.py [A]
class SemgPipeline(fs=2000, gains=(298,1850), hum_hz=50): 
  process(chunk_mV[N,2]) -> dict(raw_uV[N,2] (DC removed only, electrode-referred uV, NO other filtering), filt_uV[N,2] (causal 20-450 Hz Butterworth order 4 + 50 Hz notch and harmonics up to <450, no look-ahead), hum_uV[2] (50 Hz amplitude on raw over last 1 s))
  reset(). Stateful, any chunk size. Reuse design of v2/tool/dashboard.py and semg-sw/host/filters.py (copy/import, cite).
## features.py [A]
window_features(filt_uV[W,2], imu[M,6]|None, rest_ref=dict|None) -> 1-D float vector; WINDOW_S, HOP_S constants; FEATURE_NAMES. Must work identically for training (from sim npz) and live. Features amplitude-normalised by rest_ref (calibration) so real and sim scales are comparable.
## gestures.py [A]
train_main() trains classical sklearn model on idea-sim/dataset_sim_v2 (subject-held-out split by subject_id), saves model + eval json (window-level and event/clip-level accuracy, confusion matrix, per-class recall; honest) to event_demo/models/.
class GestureEngine: __init__(model_path=None); calibrate_rest(filt_uV chunks) / calibrate_pinch(...) -> rest_ref + thresholds; push(filt_uV[N,2], imu[M,6]|None) -> list of dict(t, label, conf, probs{label:p}) at HOP_S; reset(). Temporal smoothing + hysteresis (documented). Classical ML only.
## metrics.py [A]
class HealthMetrics: push(filt_uV, raw_uV) ; snapshot() -> dict(activation (0..1 vs calibrated rest/pinch), rms_uV[2], snr_db[2] (active band power vs rest/noise floor, define precisely), quality ("GOOD"/"CHECK"/"BAD" using contact_monitor.py judge thresholds), hum_uV[2], median_freq_hz[2] (Welch/FFT on 1-2 s sliding windows of filt during activity), fatigue{slope_hz_per_min, trend:"stable|falling|insufficient_data", mdf_history:[(t,hz)]})
## simsrc.py [B]
build_cache(): pre-generates (once; stored under event_demo/cache/, gitignored not needed) sim clips for all 6 sim classes x several subjects/seeds using idea-sim/sim (import with sys.path, run from its root as needed; set SIM_DURATION etc BEFORE import; kit profile hardware/user_kit_profile.json). cache keys: emg_V (ch,N)@2000, imu_accel m/s2, imu_gyro rad/s @100, joint_positions, wrist_rot, label.
class SimStreamer(add_hum=True, hum_uV=..., seed=0): start(gesture|"auto"), stop(), set_gesture(...); pull(dt_s) -> dict(emg_mV[N,2] (converted from sim volts using the gains + 1650 mV DC + optional documented mains hum injection, the converted units exactly as hardware), imu[M,6] (g, deg/s), pose{joints[21,3], rot[3,3]}|None, truth_label, t) in real-time-synced order; auto-cycle sequence rest->pinch->hold->fist->drag with rests between. Also function `frames_as_bench2ch(...)` that encodes sim chunks into REAL bench2ch frames (use bench_check.encode_*) so the app can feed sim through the SAME parser as hardware.
## web/hand3d.js [B]
export function createHand(containerEl) -> {setPose(joints21x3, rot3x3), setGesture(label), resize(), dispose()}; reuses idea-sim/viewer vendored three.js + assets/opensim_hand.* (copy needed files into event_demo/web/vendor and event_demo/web/assets, do not modify idea-sim); shows wrist/forearm orientation from wrist_rot; smooth animated hand.
## server.py [C]
FastAPI + uvicorn on 127.0.0.1:8800, static web/, WebSocket /ws pushing JSON frames every ~50 ms: {t, raw:[[..],[..]] (uV, ~100 samples/ch), filt:[[..],[..]], imu:{acc:[[ax,ay,az]..],gyr:[..]}, orient:{pitch,roll}, pose:{joints,rot}|null, gesture:{label,conf,probs}, truth|null, metrics:{...}, device:{mode:"sim|serial|udp|none", port, status}, cal:{state,progress}}; commands via WS/HTTP: simulate start/stop/reset/gesture select/auto-cycle, calibrate start (rest 3 s then pinch x3), hum toggle, AI request. Sources auto-detect: serial (/dev/cu.usbmodem*, /dev/cu.usbserial*: send `P\n`, accept "pong bench2ch", then `G\n`; also detect production text lines `ax=...`), UDP 8773 supreme_stream packets ('EM' header; register 'SV1R' to 8771) - if time permits; BLE: not feasible (no EMG over BLE) - say so. Simulate path MUST go sim -> encode real bench2ch frames -> same protocol Parser -> same DSP/gesture/metrics code as hardware.
## ai.py [C]
Reads ANTHROPIC_API_KEY and AI_MODEL from event_demo/.env ONLY (manual parse, never print/log/echo/send to the browser; error messages must not include it). Uses the `anthropic` package (pip install into .venv; if install fails use urllib https to the Messages API). Retries on API errors (3 tries with backoff). No key -> panel shows "add key to enable", app never crashes. Prompts get ONLY aggregate metrics/gesture counts (no raw data). Output: short live insight / health summary.
