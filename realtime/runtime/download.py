import requests, time, hashlib, pathlib, concurrent.futures as cf, os, random
root=pathlib.Path("D:/llama-omni-models/MiniCPM-o-5_5-gguf")
repo="openbmb/MiniCPM-o-5_5-gguf"
info=requests.get("https://huggingface.co/api/models/"+repo+"?blobs=true",timeout=30).json()
files=[f for f in info["siblings"] if f["rfilename"].endswith(".gguf") and "/" in f["rfilename"] or f["rfilename"]=="MiniCPM-o-5_5-Q4_K_M.gguf"]
chunk=16*1024**2
def fetch(job):
    name,size,start=job
    dest=root/name
    end=min(start+chunk,size)-1
    part=dest.with_suffix(".chunk"+str(start))
    if part.exists() and part.stat().st_size==end-start+1:return
    for attempt in range(25):
        try:
            url="https://huggingface.co/"+repo+"/resolve/"+info["sha"]+"/"+name
            if attempt%5!=4:url="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf/resolve/master/"+name
            with requests.get(url,headers={"Range":f"bytes={start}-{end}"},stream=True,timeout=45) as resp:
                resp.raise_for_status()
                assert resp.headers.get("Content-Range")==f"bytes {start}-{end}/{size}",resp.headers.get("Content-Range")
                with part.open("wb") as out:
                    for buf in resp.iter_content(262144):out.write(buf)
            assert part.stat().st_size==end-start+1
            print(time.strftime("%H:%M:%S"),name,start,flush=True)
            return
        except Exception as exc:
            print("retry",name,start,type(exc).__name__,str(exc)[:35],flush=True)
            time.sleep(random.random()*4+1)
    raise RuntimeError(job)
def download(f):
    name,size=f["rfilename"],f["size"]
    dest=root/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    def valid():
        return dest.exists() and dest.stat().st_size==size and hashlib.file_digest(dest.open("rb"),"sha256").hexdigest()==f["lfs"]["sha256"]
    if valid():return
    jobs=[(name,size,s) for s in range(0,size,chunk)]
    with cf.ThreadPoolExecutor(10 if size>2e9 else 3) as pool:list(pool.map(fetch,jobs))
    with dest.with_suffix(".assembling").open("wb") as out:
        for _,_,s in jobs:out.write(dest.with_suffix(".chunk"+str(s)).read_bytes())
    os.replace(dest.with_suffix(".assembling"),dest)
    if not valid():
        for _,_,s in jobs:dest.with_suffix(".chunk"+str(s)).unlink()
        raise RuntimeError(name)
    for _,_,s in jobs:dest.with_suffix(".chunk"+str(s)).unlink()
    print("verified",name,flush=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(download,files))
print("DONE")
