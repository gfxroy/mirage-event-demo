import asyncio, json, websockets
async def main():
    async with websockets.connect("ws://127.0.0.1:8800/ws", origin="http://127.0.0.1:8800", max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"sim_reset"})); await ws.send(json.dumps({"cmd":"sim_start","gesture":"auto"}))
        t0=None; last=-9; row=[]
        while True:
            m=json.loads(await ws.recv())
            if m.get("type")!="frame": continue
            t0=t0 or m["t"]; t=m["t"]-t0
            if t>45: break
            if t-last>=0.75:
                last=t; g=m["gesture"]; row.append(f"{t:4.1f} {m['truth'] or '-':5s} {g['label']:5s}{g['conf']:.2f} act={m['metrics'].get('activation')}")
        print("\n".join(row)); await ws.send(json.dumps({"cmd":"sim_stop"}))
asyncio.run(main())
