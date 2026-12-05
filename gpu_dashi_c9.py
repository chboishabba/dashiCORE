"""C9 fixed-kernel cyclic product, exactly 9 base-field coordinates.

Source geometry: TriadicDepthTwoDFTGroupBridge, original Eisenstein pair
arithmetic, and classical polynomial CRT. No primitive ninth root required.
The fixed kernel absorbs inverse CRT factor 1/3 and Montgomery encoding.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_ntt import check_field

def split(a,p):
    return [(int(a[i]+a[i+3]+a[i+6])%p,int(a[i]-a[i+6])%p,int(a[i+3]-a[i+6])%p)
            for i in range(3)]

def compile_c9(kernel,p,workspace_limit=256<<20):
    check_field(p)
    a=np.asarray(kernel)
    if a.shape!=(9,) or not np.issubdtype(a.dtype,np.integer):
        raise ValueError("nine integer kernel coefficients required")
    a=(a%p).astype(np.int64)
    R=1<<32
    scale=pow(3,-1,p)*(R%p)%p
    meta=readonly(np.array([p,(-pow(p,-1,R))%R]+[v*scale%p for row in split(a,p) for v in row],dtype=np.uint32))
    op=Op("c9_crt",9,(9,0,0,0),meta,meta)
    out=NativePlan(9,np.dtype("uint32"),False,(op,),"c9-crt-3-plus-6",p)
    if 3*out.capacity*4+2*out.metadata_bytes>workspace_limit:
        raise ValueError("workspace limit")
    return out

def emulate_c9(plan,x):
    from gpu_dashi_ntt import montgomery
    p=plan.modulus
    if x.dtype!=np.uint32 or x.shape!=(9,) or np.any(x>=p):
        raise ValueError("canonical C9 source required")
    a=split(x.astype(np.int64),p)
    meta=list(map(int,plan.ops[0].phase));ni=meta[1]
    b=[meta[2+3*j:5+3*j] for j in range(3)]
    out=[0]*9
    for r in range(3):
        C=A=B=0
        for i,(s,u,v) in enumerate(a):
            d,e,f=b[(r-i)%3]
            C=(C+montgomery(s,d,p,ni))%p
            t0=montgomery(u,e,p,ni);t1=montgomery(v,f,p,ni)
            t2=montgomery((u+v)%p,(e+f)%p,p,ni)
            U,V=(t0-t1)%p,(t2-t0-2*t1)%p
            if i>r:U,V=-V,U-V
            A=(A+U)%p;B=(B+V)%p
        out[r]=(C+2*A-B)%p
        out[r+3]=(C-A+2*B)%p
        out[r+6]=(C-A-B)%p
    return np.array(out,dtype=np.uint32)
