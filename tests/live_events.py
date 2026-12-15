"""Event-level live check over the real WebSocket (auto sim incl. auto-calibration).
An event = contiguous truth!=rest segment. Detected if the SAME label is shown >=0.3 s within [start, end+2.5 s] (decision lag allowance).
False activity = predicted non-rest for frames where truth is rest and no event ended in the last 2.5 s / starts in the next 0.5 s."""
import asyncio, json, sys, websockets, collections
async def main(secs):
    async with websockets.connect("ws://127.0.0.1:8800/ws", origin="http://127.0.0.1:8800", max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"sim_reset"})); await ws.send(json.dumps({"cmd":"sim_start","gesture":"auto"}))
        fr=[]; cal_done=None
        while True:
            m=json.loads(await ws.recv())
            if m.get("type")!="frame": continue
            if cal_done is None:
                if m["cal"]["state"]=="done": cal_done=m["t"]; print("auto-calibration finished, msg:", m["cal"]["msg"])
                continue
            fr.append((m["t"]-cal_done, m["truth"] or "rest", m["gesture"]["label"], m["metrics"]))
            if fr[-1][0]>secs: break
        await ws.send(json.dumps({"cmd":"sim_stop"}))
    ev=[]; cur=None
    for t,tr,pr,_ in fr:
        if tr!="rest":
            if cur and cur[0]==tr and t-cur[2]<0.5: cur[2]=t
            else: cur=[tr,t,t]; ev.append(cur)
    res=collections.defaultdict(lambda:[0,0])
    for lab,s,e in ev:
        if s<3: continue
        hit=sum(0.05 for t,tr,pr,_ in fr if s<=t<=e+2.5 and pr==lab)
        res[lab][1]+=1; res[lab][0]+= hit>=0.3
    print("events detected / total:", {k:tuple(v) for k,v in res.items()}, "total", sum(v[0] for v in res.values()),"/",sum(v[1] for v in res.values()))
    def near(t): return any(s-0.5<=t<=e+2.5 for _,s,e in ev)
    quiet=[(t,pr) for t,tr,pr,_ in fr if tr=="rest" and not near(t) and t>3]
    print("quiet-rest frames:",len(quiet),"false non-rest fraction:",round(sum(p!="rest" for _,p in quiet)/max(len(quiet),1),3))
    last=fr[-1][3]; print("metrics:", {k:last.get(k) for k in ("activation","snr_db","quality","median_freq_hz")}, last["fatigue"]["trend"], last["fatigue"]["slope_hz_per_min"])
asyncio.run(main(float(sys.argv[1]) if len(sys.argv)>1 else 120))
