"""FP16 batched matrix multiplication correctness check against CPU results."""
import time
import torch
torch.set_num_threads(6)
torch.manual_seed(1119)
print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),flush=True)
start=time.monotonic()
limit=start+36
cases=[(16,24,256,6400),(16,48,256,6400),(8,256,256,1024),(8,128,256,256)]
runs=outputs=0
while time.monotonic()<limit:
    for b,m,k,n in cases:
        # Every possible sum has magnitude <= 1024, exactly representable in FP16.
        a=torch.randint(-2,3,(b,m,k),dtype=torch.float32)
        w=torch.randint(-2,3,(b,k,n),dtype=torch.float32)
        ref=torch.bmm(a,w).half()
        x=a.cuda().half()
        y=w.cuda().half()
        expected=ref.cuda()
        for repeat in range(24):
            actual=torch.bmm(x,y)
            err=torch.count_nonzero(actual!=expected).item()
            if err:
                print('mismatches',err,(b,m,k,n),'repeat',repeat,'run',runs,flush=True)
                raise SystemExit(1)
            outputs+=actual.numel()
            runs+=1
        if runs%384==0:
            print('time_s',round(time.monotonic()-start,2),'calls',runs,'elements',outputs,flush=True)
        del a,w,x,y,actual,ref,expected
        if time.monotonic()>=limit: break
print('done seconds',round(time.monotonic()-start,2),'calls',runs,'elements',outputs,'mismatches',0,flush=True)
