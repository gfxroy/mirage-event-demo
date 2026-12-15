# SCAN NOTES (Dec 15) - what exists, what to reuse, what is broken/missing
All facts below were read from files by scan agents; "UNKNOWN" = not determined. Nothing was run on hardware.

## Physics sim: ~/mirage/work/idea-sim (REUSE, do not edit)
- Headless API: `sim.pipeline.simulate(subject, movement_class, seed, with_kinematics=True, profile=None)` (sim/pipeline.py:30). Subjects: `sim.subjects.load_subject_library('subjects.json')` (100). Profile: `sim.hardware.HardwareProfile.load('hardware/user_kit_profile.json')` (2 ch, 2000 Hz).
- Returns: `emg_channels` (ch,samples) volts input-referred @2000 Hz; `imu_accel` (N,3) m/s^2, `imu_gyro` (N,3) rad/s @100 Hz; `joint_positions` (T,21,3) m @100 Hz; `wrist_rot` (T,3,3); `events`. NO joint angles returned.
- Classes: rest, pinch, hold, hold_and_drag, fist (+ `move`: hand moves, no contact). Timing/amplitude random from seed. First clip per subject builds a person model (~10 s), later ~2.5 s. Imports fine with plain python3.12 (numpy+scipy) and idea-sim/.venv.
- Datasets: dataset_sim_v2 = 3000 npz clips (binary label, but `source_class` has pinch/hold/hold_and_drag/rest/move/fist, 500 each), keys emg_volts, emg_counts, accel, gyro, contact, subject_id. Models there are a binary torch CNN (AUC 0.89, event recall 0.15) - NOT usable as gesture classifier, torch not needed.
- 3D viewer (idea-sim/viewer): static three.js (vendored, offline). It only plays pre-made 3 s JSON clips (`motion.html`, hard-coded `./data/`); NO live input. So live hand = new page reusing its vendored three + OpenSim mesh (viewer/assets/opensim_hand.*) and joint_positions. Port 8765 is taken by an unrelated app.
- HONEST CAVEATS (their own reports): never validated on real recordings; in sim, pinch EMG is barely above rest (proximal muscles 0.3-5 uV); ~25% of samples show 50 Hz hum; wrist IMU response is a prediction. Do not quote sim accuracy as real accuracy.

## Real device protocols (do NOT flash anything; production firmware owned by Supreme V1 CEO)
- bench2ch (latest sEMG bench sketch; v3/bench2ch/bench2ch.ino): USB-CDC, frame `A5 5A | type u8 | len u16 LE | payload | CRC16-CCITT-FALSE`. DATA(1): seq u32, t_us u32, missed u32, flags u8, n u8(=50), n x (ch1 u16, ch2 u16) = mV at ADC pin (idle ~1650), 2000 Hz/ch, 40 frames/s. No IMU. ASCII commands + newline: `P` ping -> INFO "pong bench2ch fw1 ch1=GPIO1 ch2=GPIO2 2000Hz", `G` start, `X` stop. Reference parser/encoder: v3/bench2ch/bench_check.py (CRC :44, Parser :54, decode_data :72, encode_* helpers).
- Production wristband "Supreme V1" (mpu_test.ino, /Users/aaditya/supreme_v1/...): text line @50 Hz, 115200: `ax=.. ay=.. az=.. g | gx=.. gy=.. gz=.. dps | emg=%d emg2=%d pinch=%d gv=%d touch=%d target=%d ...`; IMU yes (g, dps), emg = RMS counts (not raw). Regex at supreme_v1/visualizer/server.py:75.
- supreme_stream.ino (idea-sim/firmware/supreme_stream): Wi-Fi UDP port 8773: 'E''M' ver flags first_idx n ... n x {u16 e1,u16 e2,u8 g} + 6 x i16 IMU (16384 LSB/g, 131 LSB/dps), header `<2sBBIHBBI` (idea-sim/recorder/collector.py:21); register with "SV1R" to band port 8771. Which firmware is on the band now: UNKNOWN.
- BLE: name "Supreme V1", Nordic-UART style service 6e400001-b5a3-f393-e0a9-e50e24dcca9e; 6e400003 = 16 B IMU telemetry, 6e400004 = 10 B mouse packet. NO raw EMG over BLE -> BLE EMG is not feasible; bleak not installed.
- No /dev/cu.usbmodem* present now (no device plugged). All existing tools glob /dev/cu.usbmodem*.

## Reusable code
- v3/bench2ch/live_dash.py + v2/tool/dashboard.py + index.html: SSE dashboard (:8777), Raw/Filtered tabs, 20-450 band-pass (order 4) + notch 50 Hz harmonics, rest/pinch calibration with hysteresis thresholds, hum/SNR. Pinch only (no fist/hold/drag). Imports only work inside that tree. No fatigue metric anywhere.
- v3/bench2ch/bench_check.py (assemble, band_rms, mm_ratio, hum share, SNR), contact_monitor.py judge() (hum uV, DC, clip, drift), spot_test.py analyse().
- ~/mirage/work/semg-sw/host: causal filters (DC blocker, notch cascade 50/100/150, Butterworth 20-450), threshold gesture state machine, IMU complementary filter (imu.py), simulator, protocol (27 B frame, different format). semg-sw needs pyserial/pyqtgraph (not installed) only for GUI/serial.
- Browser: three.js r187 vendored in v4/webapp/vendor/three and idea-sim/viewer/vendor.

## Environment
- python3 = /Library/Frameworks/Python.framework/Versions/3.12 (numpy, scipy, sklearn, matplotlib, fastapi, uvicorn, websockets OK; NO pyserial, bleak, flask, anthropic, torch). Node 22. Google Chrome installed; no Playwright browser cache (use Chrome executablePath). Disk free only ~8 GB: no torch/big installs. 10 cores.
- API key: event_demo/.env (ANTHROPIC_API_KEY, AI_MODEL) - read only by the app, never printed.

## Broken / missing -> plan
- No live-drivable 3D hand -> build live hand page (reuse mesh+three).
- Sim EMG: pinch weak -> classifier accuracy will be modest; report honestly (subject-held-out). IMU/duration features help hold/drag.
- No fatigue metric -> median-frequency trend (new). No hold/fist/drag detector -> classical ML (sklearn).
- Hardware cannot be tested at the event (no device): serial/UDP parsers tested against the real encoders (bench_check.encode_*) and fake ports, not real hardware.
