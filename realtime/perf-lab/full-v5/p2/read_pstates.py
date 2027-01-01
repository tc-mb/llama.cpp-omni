"""Read NVAPI P-state table and offsets without writing driver settings."""
import ctypes as c
from datetime import datetime, timezone
import json
u=c.c_uint32
p=c.c_void_p
class Clock(c.Structure):
    _fields_=[('domain',u),('type',u),('flags',u),('delta_kHz',c.c_int32),('range',c.c_int32*2),('data',u*5)]
class State(c.Structure):
    _fields_=[('id',u),('flags',u),('clocks',Clock*8),('voltage',u*24)]
class States(c.Structure):
    _fields_=[('version',u),('flags',u),('count',u),('nclocks',u),('nbase',u),('states',State*16),('ov',u*25)]
assert c.sizeof(States)==7416
nv=c.WinDLL('nvapi64.dll',winmode=0x800)
get=nv.nvapi_QueryInterface
get.argtypes=[u]
get.restype=p
def check(id,*args):
    function=get(id)
    if not function: raise RuntimeError(hex(id))
    status=c.CFUNCTYPE(c.c_int,*([p]*len(args)))(function)(*args)
    if status: raise RuntimeError((hex(id),status))
check(0x0150e828)
handles=(p*64)()
count=u()
check(0xe5ac921f,handles,c.byref(count))
assert count.value==1
s=States()
s.version=(3<<16)|c.sizeof(States)
check(0x6ff81213,handles[0],c.byref(s))
assert 0<s.count<=16 and 0<s.nclocks<=8
results={'utc':datetime.now(timezone.utc).isoformat()}
for item in s.states[:s.count]:
    results['P'+str(item.id)]={str(k.domain):{'delta_kHz':k.delta_kHz,'base_or_min_kHz':k.data[0],'max_kHz':k.data[1] if k.type else None} for k in item.clocks[:s.nclocks] if k.domain in (0,4)}
print(json.dumps(results,indent=2))
