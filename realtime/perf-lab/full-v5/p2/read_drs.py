"""Read-only NVAPI DRS query. Windows x64 Python. No SaveSettings entry point."""
import ctypes as C,datetime as dt,json
nv=C.WinDLL("nvapi64.dll",winmode=0x800)
P,U=C.c_void_p,C.c_uint32
query=nv.nvapi_QueryInterface
query.argtypes=[U];query.restype=P
def call(code,args,*values):
    ptr=query(code)
    if not ptr: raise RuntimeError(hex(code))
    return C.CFUNCTYPE(C.c_int,*args)(ptr)(*values)
def check(rc):
    if rc: raise RuntimeError(rc)
class Setting(C.Structure):
    _pack_=4
    _fields_=[('version',U),('name',C.c_wchar*2048),('id',U),('type',U),('location',U),('is_predefined',U),('valid_default',U),('default',U*1025),('current',U*1025)]
assert C.sizeof(Setting)==12320
check(call(0x0150e828,[]))
s=P()
check(call(0x0694d52e,[P],C.byref(s)))
out=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat())
try:
    check(call(0x375dbd6b,[P],s))
    for label,id in [('base',0xda8466a0),('global',0x617bff9f)]:
        h=P()
        check(call(id,[P,P],s,C.byref(h)))
        v=Setting()
        v.version=C.sizeof(v)|1<<16
        rc=call(0x73bf8338,[P,P,U,P],s,h,0x50166C5E,C.byref(v))
        out[label]=dict(status=rc,id=hex(v.id),name=v.name,type=v.type,location=v.location,predefined=v.is_predefined,default=v.default[0] if v.valid_default else None,current=v.current[0] if rc==0 else None)
finally:
    check(call(0xdad9cff8,[P],s))
print(json.dumps(out,indent=2))
