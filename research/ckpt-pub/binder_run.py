"""Run the Linux build of fastdelta3 on a free no-account Linux server (mybinder.org) and bring back the printed result.
Only the compiled binary and a small prep script are uploaded to the temporary container; nothing is published."""
import aiohttp, asyncio, json, base64, uuid, sys, time
import os; BUILD = os.environ.get("BINDER", "https://mybinder.org") + "/build/gh/binder-examples/requirements/HEAD"
FILES = {"fd3": "C:/tmp/ckpt-pub/chk/fd3_x86", "prep.py": "C:/tmp/ckpt-pub/payload/prep.py", "rb.sh": "C:/tmp/ckpt-pub/rb.sh"}
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=900)) as s:
        url = token = None
        async with s.get(BUILD, headers={"Accept": "text/event-stream"}) as r:
            async for line in r.content:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                ev = json.loads(line[5:]); ph = ev.get("phase"); print("binder:", ph, (ev.get("message") or "").strip()[:100], flush=True)
                if ph == "ready": url, token = ev["url"], ev["token"]; break
                if ph == "failed": sys.exit("binder launch failed")
        if not url.endswith("/"): url += "/"
        H = {"Authorization": "token " + token}; print("server host:", url.split("/")[2], flush=True)
        for name, path in FILES.items():
            b = open(path, "rb").read()
            async with s.put(url + "api/contents/" + name, headers=H, json={"type": "file", "format": "base64", "content": base64.b64encode(b).decode()}) as r:
                print("upload", name, len(b), r.status, flush=True)
        async with s.post(url + "api/kernels", headers=H, json={}) as r: kid = (await r.json())["id"]
        ws = await s.ws_connect(url.replace("https://", "wss://") + f"api/kernels/{kid}/channels", headers=H)
        mid = uuid.uuid4().hex
        code = "import subprocess; subprocess.Popen('nohup bash rb.sh > log.txt 2>&1 &', shell=True); print('started')"
        await ws.send_json({"header": {"msg_id": mid, "username": "u", "session": uuid.uuid4().hex, "msg_type": "execute_request", "version": "5.3"},
                            "parent_header": {}, "metadata": {}, "channel": "shell",
                            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False}})
        t0 = time.time()
        while time.time() - t0 < 60:
            m = await ws.receive_json()
            if m.get("parent_header", {}).get("msg_id") != mid: continue
            if m["msg_type"] == "stream": print("kernel:", m["content"]["text"].strip(), flush=True)
            if m["msg_type"] == "error": print("kernel error:", m["content"].get("evalue"), flush=True)
            if m["msg_type"] == "status" and m["content"]["execution_state"] == "idle": break
        await ws.close()
        last = ""; t0 = time.time()
        while time.time() - t0 < 1500:
            await asyncio.sleep(20)
            try:
                async with s.get(url + "api/contents/log.txt", headers=H, params={"content": "1"}) as r:
                    if r.status != 200: print("log not readable yet:", r.status, flush=True); continue
                    txt = (await r.json()).get("content") or ""
            except Exception as e:
                print("poll error:", repr(e)[:120], flush=True); continue
            if txt != last: print(txt[len(last):], end="", flush=True); last = txt
            if "ALL DONE" in txt: break
        open("C:/tmp/ckpt-pub/binder_result_" + os.environ.get("TAG", "x") + ".txt", "w").write(last)
        async with s.post(url + "api/shutdown", headers=H) as r: print("\nserver shut down:", r.status)
asyncio.run(main())
