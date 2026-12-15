# Mirage sEMG gesture lab - event demo

Software-only demo. Physics simulator (idea-sim) -> real bench2ch frames -> the same parser/DSP/classifier/metrics a real wristband would use -> live browser UI.

## Run (offline, no key needed)
- Double-click `Mirage Demo.command`, or in a terminal: `cd ~/mirage/work/claude/semg-handoff/event_demo && ./run.sh`
- It opens http://127.0.0.1:8800 . Ctrl-C in the terminal stops it. If the port is busy it tells you and kills nothing.
- First run on a fresh copy builds the sim cache (~2 min) and trains the model (~4 min); both are already built here (`cache/`, `models/`).
- Optional AI panel: put `ANTHROPIC_API_KEY` and `AI_MODEL` in `event_demo/.env` (or env vars). No key = panel says "add key to enable"; everything else works. Only aggregate metrics are sent (never raw signal).

## What you see
- **Simulate** (big button): on first start it auto-runs calibration (rest 3 s, then pinch x3, ~18 s), then auto-cycles rest/pinch/hold/fist/drag. Pick one gesture with the picker, **Reset** clears the session.
- **3D hand** (idea-sim OpenSim bones, orbit with the mouse) driven by sim joint positions + wrist rotation; badge = detected gesture + confidence, "Truth" badge = what the sim is really doing.
- **EMG**: Raw (DC removed only; honest 50 Hz hum) and Filtered (20-450 Hz band-pass + 50 Hz notch and harmonics) together or toggled. **Hum filter** switch affects the filtered trace.
- **IMU**: accel + gyro plots, pitch/roll.
- **Latency card** (sim only): ms from the simulator's truth window start to the first matching detected label (includes the 1.5 s window + smoothing); last / median / p90 of the last 20 events, misses = not detected within 4 s. **Model accuracy** button (top right): held-out eval.json (clip accuracy, per-class recall, confusion heatmap, EMG+IMU vs EMG-only) from `GET /api/eval`; SIMULATED data only.
- **Health**: activation, SNR, signal quality (GOOD/CHECK/BAD from the contact_monitor thresholds), median frequency, fatigue trend, AI insight.
- Real hardware: plug the bench2ch ESP32 over USB; `/dev/cu.usbmodem*` is auto-detected (`P` ping -> "pong bench2ch" -> `G`). Production text lines (IMU only) and the Wi-Fi UDP 8773 stream are also parsed. BLE is not possible (the band sends no raw EMG over BLE). Hardware paths are tested only against fake ports (pty/UDP loopback), never real hardware.

## Honest numbers (all on SIMULATED data; never validated on real recordings)
- Hum cancellation (tests/test_dsp.py): tones exactly on the notch are removed numerically; with mains drifting +-0.3 Hz, ~-30 dB per tone; mixed 50.2/100.4/150.6 Hz hum of 155 uV rms came out at 2.2 uV rms (-37 dB). Passband -0.3..-0.65 dB over 60-330 Hz.
- Classifier (sklearn HistGradientBoosting, subject-held-out: 75 train / 25 test subjects, `models/eval.json`; the pre-round-2 numbers are kept in `models/eval_before_round2.json`). Round 2 added pinch-oriented features (Teager-Kaiser energy, 50 ms burst/onset-slope, band ratio at the burst peak, IMU micro-tap at contact, optional pinch-level feature). **Before -> after (EMG+IMU model):** clip-level accuracy 0.907 -> 0.921 (balanced 0.900 -> 0.915); pinch recall 0.809 -> 0.846 at clip level (0.802 -> 0.812 per window); hold 0.859 -> 0.859; fist 0.898 -> 0.930; drag 0.985 -> 0.985; window-level accuracy 0.915 -> 0.919 (majority baseline 0.609). EMG-only model (no IMU): clip 0.791 -> 0.787 (pinch 0.838 -> 0.860, hold 0.547 -> 0.492, drag 0.646). Per-user *pinch-level* calibration as a model feature (leave-one-out, honest) did NOT help consistently (clip pinch 0.824, hold 0.891, fist 0.891, overall 0.916), so it is OFF by default (`GestureEngine(use_pinch_cal=False)`); rest calibration is always used. The clip decision rule was tuned after a first run (plain longest-duration rule: 0.842 now), so treat 0.921 as mildly optimistic. Threshold fallback without a model: 0.631. Pinch recall is still the weakest class, because sim pinch EMG is barely above rest.
- Live end-to-end (tests/live_events.py, real WebSocket, auto-calibration, 120 s, new model): 22/22 gesture events detected within 2.5 s of onset, 4.1% of quiet-rest frames showed a false gesture (2.9% with the old model in the same test; one run each, so treat as noise-level). Live latency card, 110 s run: 15 events detected, 0 missed, median 1350 ms, p90 1550 ms (hold 1350, fist 1450, drag 1400 ms). Pinch had no entry in that run (the tracker skips events whose label already matched at onset; I did not investigate further). This is latency against the simulator's truth window start, so it is not a physical onset latency. This streams cached sim subjects, some of which are in the training set, so it is a pipeline check, not a held-out score.
- Decision lag: the classifier uses a 1.5 s window, so hold/drag are reported about 1 s after onset; pinch in the sim lasts only ~0.4 s of contact.
- Demo choice: the auto-cycle leaves out the sim `move` class (arm moves, no contact). It is labelled rest in training, but in live testing it triggered false pinch calls. Use `SimStreamer(move_in_cycle=True)` to bring it back.
- Signal quality often reads CHECK/BAD in sim because the sim clips carry real-looking mains hum (median ~15 uV, up to 360 uV) plus 6 uV we inject; that is what the raw trace shows. Fatigue is a median-frequency slope; the sim does not model fatigue, so expect "stable".
- Sim caveats from the idea-sim reports: pinch EMG is barely above rest in the sim, the IMU response is a prediction. Do not quote these accuracies as real-world.

## Tests
`.venv/bin/python -m pytest -q tests` -> 64 passed (latency tracker, /api/eval, protocol vs real bench_check encoders, serial/UDP fakes, DSP, metrics, gestures, server/WebSocket, AI with a mock client, sim streaming). Extra: `tests/live_events.py` (needs the server running), `tests/final_shots.mjs` (headless Chrome screenshots to `tests/shots_final/`).

## 30-second demo script
1. (0-5 s) "No hardware here, so this is our physics simulation of the forearm feeding the exact pipeline the wristband uses." Click **Simulate**.
2. (5-12 s) Hand appears; calibration runs by itself (rest, then three pinches). Point at Raw: "that thick 50 Hz wobble is real mains hum" - Filtered below: "20-450 Hz band-pass plus notch removes it" (flip the Hum filter switch).
3. (12-22 s) Auto-cycle: pinch, hold, fist, drag. Point at the gesture badge vs "Truth" badge, the IMU plots and the wrist tilting in 3D.
4. (22-30 s) Health cards: SNR, signal quality, median frequency/fatigue. Press **Insight** for the Claude summary. Be upfront: "all numbers are on simulated data, held-out subject accuracy about 0.9 clip-level; real-hardware validation is next."
