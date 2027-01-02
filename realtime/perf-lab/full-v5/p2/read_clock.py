"""Read-only queries from the device, using Windows NVML."""
import ctypes as c
import json
from datetime import datetime,timezone
nv=c.WinDLL('nvml.dll',winmode=0x800)
class Offset(c.Structure):
    _fields_=[('version',c.c_uint),('type',c.c_int),('pstate',c.c_int),('offset',c.c_int),('minimum',c.c_int),('maximum',c.c_int)]
def check(code):
    if code: raise RuntimeError(code)
check(nv.nvmlInit_v2())
try:
    device=c.c_void_p()
    check(nv.nvmlDeviceGetHandleByIndex_v2(0,c.byref(device)))
    output={'utc':datetime.now(timezone.utc).isoformat()}
    for field in ['PerformanceState','PowerManagementLimit','PowerManagementDefaultLimit']:
        value=c.c_uint()
        code=getattr(nv,'nvmlDeviceGet'+field)(device,c.byref(value))
        if not code: output[field]=value.value
    for domain,idx in [('graphics',0),('memory',2)]:
        now=c.c_uint()
        code=nv.nvmlDeviceGetClockInfo(device,idx,c.byref(now))
        if not code: output[domain+'_clock_MHz']=now.value
        for state in (0,2):
            v=Offset(c.sizeof(Offset)|(1<<24),idx,state)
            code=nv.nvmlDeviceGetClockOffsets(device,c.byref(v))
            output[domain+'_p'+str(state)+'_offset_MHz']={'status':code,'MHz':v.offset if not code else None}
    print(json.dumps(output,indent=2))
finally:
    check(nv.nvmlShutdown())
