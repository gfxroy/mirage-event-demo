"""Live measurement against a RUNNING server: python -m tests.bench_live [seconds]  (frame rate, payload, orientation, cpu of server pid)"""
import asyncio, json, sys, time, subprocess, urllib.request
import numpy as np, websockets


async def main(secs, pid):
    async with websockets.connect("ws://127.0.0.1:8800/ws", max_size=None) as ws:
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8800/api/sim_start", data=b'{"gesture":"auto"}', method="POST", headers={"content-type": "application/json"}))
        frames, sizes, t0, gaps, last = [], [], time.time(), [], None
        cpu0 = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        while time.time() - t0 < secs:
            m = await ws.recv()
            now = time.time()
            d = json.loads(m)
            if d["type"] != "frame":
                continue
            if last: gaps.append(now - last)
            last = now
            frames.append(d); sizes.append(len(m))
        wall = time.time() - t0
        cpu1 = subprocess.run(["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        def sec(s):
            p = [float(x) for x in s.replace("-", ":").split(":")]; return sum(v * m for v, m in zip(reversed(p), (1, 60, 3600)))
        g = np.array(gaps) * 1000
        print("frames %d in %.1f s = %.2f fps; gap ms mean %.1f p95 %.1f max %.1f" % (len(frames), wall, len(frames) / wall, g.mean(), np.percentile(g, 95), g.max()))
        print("payload bytes mean %.0f max %d; samples/frame mean %.1f" % (np.mean(sizes), max(sizes), np.mean([len(f["raw"][0]) for f in frames])))
        print("server cpu seconds used %.2f over %.1f s wall -> %.1f %% of one core" % (sec(cpu1) - sec(cpu0), wall, 100 * (sec(cpu1) - sec(cpu0)) / wall))
        print("truth seen", sorted({f["truth"] for f in frames}), "gesture labels", sorted({f["gesture"]["label"] for f in frames}))
        o = np.array([[f["orient"]["pitch"], f["orient"]["roll"]] for f in frames if f["orient"]])
        print("orient pitch range %.1f..%.1f roll %.1f..%.1f" % (o[:, 0].min(), o[:, 0].max(), o[:, 1].min(), o[:, 1].max()))
        a = np.array([r for f in frames if f["imu"] for r in f["imu"]["acc"]]); print("acc |g| mean %.2f min %.2f max %.2f" % (np.linalg.norm(a, axis=1).mean(), np.linalg.norm(a, axis=1).min(), np.linalg.norm(a, axis=1).max()))
        print("last metrics", json.dumps(frames[-1]["metrics"])[:300])
        print("device", frames[-1]["device"])

asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 20, int(open("logs/server.pid").read())))
