# Round 2 (Sonnet only, save usage)
Keep everything working; all 56 tests must still pass. Do not hallucinate; report real numbers only.
0. Stop the leftover Agent C background shell cleanly, then restart the app server once so localhost:8800 still works.
1. Improve PINCH detection (weakest, recall 0.81) with classical methods: better short-window features (onset slope, TKEO/Teager energy, band ratios), IMU micro-tap at contact, per-user calibration adaptation of thresholds. Re-run the subject-held-out eval and show before/after.
2. Demo polish for judges: a small "Model accuracy" panel (held-out confusion matrix + per-class recall from models/eval.json, labelled SIMULATED), and live latency (ms from gesture onset to detection) on screen.
3. Keep README 30-second demo script updated. Tell me what changed and the new numbers.
