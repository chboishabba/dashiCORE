"""Compiled sparse edit receivers, including retained compatibility shader."""
import json,tempfile
from pathlib import Path
from gpu_dashi_shader_build import build
from gpu_dashi_spirv_scalar import Module,Epoch,MASK
from check_dashi_spirv_geometry import call

def synthetic():
    e=Epoch();e.access("mutable",0,(0,2),7,False)
    e.access("mutable",0,(0,2),8,True)
    e.access("mutable",0,(0,2),8,False)
    for group,lane,write in ((0,1,False),(0,1,True),(1,0,False),(1,0,True),(0,0,True)):
        e.group=group;e.lane=lane;e.clear()
        try:e.access("mutable",0,(0,2),8,write)
        except ValueError:pass
        else:raise AssertionError("mutable cross-invocation conflict")
    e=Epoch();e.access("mutable",1,(0,3),1,False)
    e.lane=1;e.access("mutable",1,(0,3),1,False)
    try:e.access("mutable",1,(0,3),2,True)
    except ValueError:pass
    else:raise AssertionError("mutable write after foreign read")
    print(json.dumps(dict(status="PASS_SYNTHETIC_MUTABLE_EPOCH",refusals=6)))

def compiled():
    cases=refusals=0
    with tempfile.TemporaryDirectory(prefix="dashi-sparse-compiled-") as tmp:
        for kind in ("fibre_edit","fibre_edit_both"):
            both=kind.endswith("_both")
            code,receipt=build(kind,"u32");path=Path(tmp)/(kind+".spv");path.write_bytes(code)
            m=Module(call(["spirv-dis","--raw-id",str(path)]))
            m.abi({0:1,1:1} if both else {0:1},False)
            for p in (0,998244353):
                for cap in (1,2,65):
                    size=5;words=7;n=min(2,cap);mod=p or (1<<32)
                    delta=[3,mod-2][:n];slots=[1,3][:n]
                    raw=[0,mod-1,2,4,5];fine=list(range(words))
                    tail=[n,n] if both else [n]
                    tail+=sum(([i,v] for i,v in zip(slots,delta)),[])+[0]*(2*(cap-n))
                    if both:tail+=sum(([i,20+i] for i in range(n)),[])+[0]*(2*(cap-n))
                    state=raw+tail;want=state.copy()
                    for i,v in zip(slots,delta):want[i]=(want[i]+v)%mod
                    expect={0:slots}
                    bindings={0:state};out=0
                    if both:
                        expect[1]=list(range(n));bindings[1]=fine;out=(0,1)
                    result=m.dispatch(bindings,out,[size,cap,p,words if both else 0],
                                      (cap+63)//64,mutable=expect)
                    if both:
                        assert result[0]==want and result[1]==[20+i if i<n else v for i,v in enumerate(fine)]
                    else:assert result==want
                    cases+=1
                    try:m.dispatch(bindings,out,[size,cap,p,words if both else 0],
                                  (cap+63)//64,mutable={**expect,0:[]})
                    except ValueError:refusals+=1
                    else:raise AssertionError("unreported sparse writes")
                    if cap>1:
                        bad=state.copy();offset=size+(2 if both else 1)
                        bad[offset+2]=slots[0]
                        try:m.dispatch({**bindings,0:bad},out,[size,cap,p,words if both else 0],
                                       (cap+63)//64,mutable=expect)
                        except ValueError:refusals+=1
                        else:raise AssertionError("duplicate sparse writes")
            print(json.dumps(dict(shader=kind,build_key=receipt["key"],binary_sha256=receipt["binary_sha256"])),flush=True)
    print(json.dumps(dict(status="PASS_COMPILED_SPARSE_SELECTED",cases=cases,refusals=refusals,physical_execution=False)))

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--synthetic-only",action="store_true")
    args=ap.parse_args();synthetic()
    if not args.synthetic_only:compiled()
