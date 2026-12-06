"""Host-only metadata content controls; no SPIR-V or GPU execution."""
from gpu_dashi_metadata_admission import check_metadata
from gpu_dashi_ntt import FIELDS
from gpu_dashi_rank20 import decode_table
from types import SimpleNamespace
import numpy as np

def main():
    ok=bad=0
    def op(k,n,params,t,m=None):
        return SimpleNamespace(kind=k,n=n,params=params,table=np.asarray(t,dtype=np.uint32),
                               phase=None if m is None else np.asarray(m,dtype=np.uint32))
    def accept(o):
        nonlocal ok
        assert check_metadata(o,set());ok+=1
    def refuse(o):
        nonlocal bad
        try:check_metadata(o,set())
        except ValueError:bad+=1;return
        raise AssertionError(o.kind)
    for p,g in FIELDS.items():
        for n in (2,4,8,16,27,119,479,243):
            if (p-1)%n:continue
            for iv in (False,True):
                z=pow(g,(p-1)//n,p);z=pow(z,-1,p) if iv else z
                roots=[pow(z,j,p)*(1<<32)%p for j in range(n)]
                meta=[p,-pow(p,-1,1<<32)%(1<<32),(1<<64)%p,pow(n,-1,p) if iv else 1]+list(range(n))
                args=(n,1,1,257)
                accept(op("ntt_tiled",n,args,roots,meta))
                r=roots.copy();r[-1]=(r[-1]+1)%p;refuse(op("ntt_tiled",n,args,r,meta))
                m=meta.copy();m[-1]=0;refuse(op("ntt_tiled",n,args,roots,m))
                m=meta.copy();m[1]^=1;refuse(op("ntt_tiled",n,args,roots,m))
    p=483729409
    accept(op("extension_project",486,(243,81,2,0),[p,64,0,81,3,1,81]))
    refuse(op("extension_project",486,(243,81,2,0),[p,64,0,81,3,3,81]))
    refuse(op("extension_project",486,(243,81,2,0),[p,64,0,81,2,1,81]))
    lut=decode_table();meta=[1,2,1,1,64,3,9,1,3,1,1,2]
    accept(op("fibre_project",6,(27,3,9,1),meta,lut))
    m=meta.copy();m[5]=9;refuse(op("fibre_project",6,(27,3,9,1),m,lut))
    m=meta.copy();m[9]=4;refuse(op("fibre_project",6,(27,3,9,1),m,lut))
    l=lut.copy();l[0]^=1;refuse(op("fibre_project",6,(27,3,9,1),meta,l))
    accept(op("rank20_eisenstein",2,(1,20,1,0),[242],lut))
    refuse(op("rank20_eisenstein",2,(1,20,1,0),[243],lut))
    print(dict(positive=ok,refusals=bad))
if __name__=="__main__":main()
