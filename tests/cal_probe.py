import asyncio, json, websockets
async def main():
    async with websockets.connect("ws://127.0.0.1:8800/ws", origin="http://127.0.0.1:8800", max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"sim_stop"})); await asyncio.sleep(0.5)
        await ws.send(json.dumps({"cmd":"sim_start","gesture":"auto"}))
        t0=None; last=None
        while True:
            m=json.loads(await ws.recv())
            if m.get("type")!="frame": continue
            t0=t0 or m["t"]
            c=(m["cal"]["state"],m["cal"]["msg"])
            if c!=last: print(round(m["t"]-t0,1),c); last=c
            if m["t"]-t0>22: break
asyncio.run(main())
