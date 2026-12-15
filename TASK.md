# EVENT DEMO TASK: Mirage sEMG live app for the Claude hackathon (read fully, then do it)

Aaditya is AT the event right now and wants to WIN. Software-only demo: NO hardware at the event. Be fast but correct.

## Rules
- Do NOT hallucinate. Never invent numbers, file names, APIs or results. Verify everything by actually running it.
- Never work in /tmp. Work only in ~/mirage/work/claude/semg-handoff/event_demo/ (new files there). Reuse, do not replace, existing code.
- Do NOT touch or flash the main wristband firmware (owned by Supreme V1 CEO). No flashing at all.
- No secrets in chat or files. Claude API key will be added later via env var; app must run fine with no key.
- Max 4 parallel jobs on this Mac. Don't touch other Claude sessions (ttys000, ttys003).
- Keep usage efficient (Bedrock credits). Plan with Opus, write code with Sonnet.
- Simple, clean, minimal, modern UI.

## STEP 1: SCAN FIRST (before building anything)
Scan everything we already have and write a short SCAN_NOTES.md (what exists, what to reuse, what is broken/missing):
- ~/mirage/work (all of it), especially ~/mirage/work/idea-sim (physics sim: sim/*.py, viewer/, recorder/, models, README_RUN.md, HANDOFF.md, FINAL_REPORT.md), 
- ~/mirage/work/claude/semg-handoff/ (CLAUDE.md, RESUME_STATE.md, SIM_TASK.md), v3 (bench2ch, live_dash.py, live_dash_both.py, bench_check.py, contact_monitor.py, spot_test.py), v4 (webapp, pcb_stack etc.),
- the serial/BLE protocol the ESP32 wristband actually sends (read the bench sketches + live_dash.py; do not guess the packet format).

## STEP 2: BUILD ONE APP he can just open
Deliverable: ONE app in event_demo/ launched by double-click (a .command file) or one command (./run.sh), which starts everything and opens the UI (browser window is fine). Must run on this Mac offline. Very nice, clean, minimal, modern UI.

Features:
1. Live sEMG pipeline: device auto-connect (serial now, BLE if feasible; auto-detect the Mirage ESP32 wristband using the real format from the bench sketches so it works with real hardware later), calibration flow (rest, then pinch), DSP: 20-450 Hz bandpass, 50 Hz notch + harmonics hum cancellation, noise removal. ALWAYS show BOTH a Raw view and a Filtered view side by side/toggle (raw shows honest 50 Hz hum).
2. Gesture detection that distinguishes: rest, pinch, hold, fist, hold-and-drag. Plain code / classical ML only (no AI). Show detected gesture live with confidence. Train/validate on the existing physics-sim data and report honest accuracy.
3. Health metrics: muscle fatigue (median frequency trend), signal quality / SNR, activation level. 
4. BIG "Simulate" button. When clicked: a 3D hand appears and animates/moves (pinch, hold, fist, drag) driven by the EXISTING physics simulator in ~/mirage/work/idea-sim (reuse its sim/ code, viewer/ 3D hand and data; do not rewrite it). The app then shows, LIVE and in sync with the hand:
   - the physics-derived EMG signals (raw and filtered) streamed through the SAME pipeline as real hardware,
   - live IMU data: accelerometer and gyro plots, plus the hand/wrist orientation visibly moving in 3D,
   - the detected gesture and health metrics updating live.
   Include a Stop/Reset and a way to pick which gesture the sim performs (or auto-cycle).
5. Optional AI panel: Claude API live insights / health summary. Key is NOT available yet: read it from an env var, and gracefully disable the panel (show "add key to enable") when absent. Never crash without it.

## STEP 3: VERIFY (required before saying done)
Actually run the app, simulate, take screenshots of the UI (look at them), run automated tests for the DSP (hum attenuation numbers), the classifier accuracy, and the sim->pipeline stream. Fix what fails. Write event_demo/README.md with exact run steps, and a 30-second demo script for Aaditya.

Report progress in short bullet updates. Start now with STEP 1, then give me a short plan before building.
