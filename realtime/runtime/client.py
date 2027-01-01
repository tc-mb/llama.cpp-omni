import json, os, time, urllib.request as http, sys
from pathlib import Path

base = "http://127.0.0.1:19095"
api = base + "/v1/stream/"
def post(method, **data):
    request = http.Request(api + method, json.dumps(data).encode(), {"Content-Type":"application/json"})
    return http.urlopen(request,timeout=600)

def call(method, **data):
    with post(method, **data) as res:
        obj = json.load(res)
        print(method, obj, flush=True)
        if not obj.get("success"):
            raise RuntimeError(obj)

if sys.argv[1] == "init":
    engine_pid = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for i in range(90):
        if engine_pid and not Path(f"/proc/{engine_pid}").exists():
            raise RuntimeError("llama-omni-server exited during startup. Check server-<layers>.log")
        try:
            with http.urlopen(base + "/health",timeout=2) as r:
                if json.load(r)["status"] == "ok":
                    break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("server unavailable")
    call("omni_init", media_type=2, use_tts=True, duplex_mode=False,
         fc_mode=False, vision_backend="cuda",
         output_dir=str(Path.home()/"minicpm55/output"))
    call("prefill", audio_path_prefix=str(Path.cwd()/"tools/omni/assets/default_ref_audio/default_ref_audio.wav"), cnt=0)
else:
    call("prefill", audio_path_prefix=sys.argv[3] if len(sys.argv)>3 else "", img_path_prefix=sys.argv[2] if len(sys.argv)>2 else "", text=sys.argv[1], cnt=1)
    with post("decode",stream=True,round_idx=-1,debug_dir=str(Path.home()/"minicpm55/output")) as res:
        answer = ""
        for line in res:
            if not line.startswith(b"data:"):continue
            data=line[5:].strip()
            if data==b"[DONE]":break
            event=json.loads(data)
            answer+=event.get("content","")
            print(event.get("content",""),end="",flush=True)
        print()
        if not answer.strip():
            raise RuntimeError("empty output")
