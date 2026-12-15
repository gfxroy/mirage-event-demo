"""Live end-to-end check through the real WebSocket: sim -> bench2ch frames -> parser -> DSP -> engine.
Usage: python tests/live_accuracy.py [calibrate] [seconds]"""
import asyncio, json, sys, collections
import websockets
async def main(cal, secs):
    async with websockets.connect("ws://127.0.0.1:8800/ws", origin="http://127.0.0.1:8800", max_size=None) as ws:
        async def send(d): await ws.send(json.dumps(d))
        await send({"cmd": "sim_reset"}); await send({"cmd": "sim_start", "gesture": "auto"})
        if cal:
            await send({"cmd": "calibrate"})
            while True:
                m = json.loads(await ws.recv())
                if m.get("type") == "frame" and m["cal"]["state"] == "done": break
            print("calibrated; cal msg:", m["cal"]["msg"])
            await send({"cmd": "sim_start", "gesture": "auto"})
        conf = collections.Counter(); n = 0; t0 = None; mm = []
        while True:
            m = json.loads(await ws.recv())
            if m.get("type") != "frame": continue
            t0 = t0 or m["t"]
            if m["t"] - t0 > secs: break
            if m["t"] - t0 < 3 or not m["truth"]: continue
            conf[(m["truth"], m["gesture"]["label"])] += 1; n += 1; mm.append(m["metrics"])
        labs = ["rest","pinch","hold","fist","drag"]
        print("frames", n, "acc", round(sum(v for (a,b),v in conf.items() if a==b)/n, 3))
        for a in labs:
            tot = sum(conf[(a,b)] for b in labs)
            print(f"{a:6s} n={tot:4d}", " ".join(f"{b}:{conf[(a,b)]:4d}" for b in labs))
        last = mm[-1]; print("last metrics:", {k: last[k] for k in ("activation","snr_db","quality","median_freq_hz")}, last["fatigue"]["trend"], last["fatigue"]["slope_hz_per_min"])
        await send({"cmd": "sim_stop"})
asyncio.run(main(len(sys.argv) > 1 and sys.argv[1] == "calibrate", float(sys.argv[2]) if len(sys.argv) > 2 else 60))
