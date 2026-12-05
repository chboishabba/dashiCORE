"""Joint radix/fusion DP, with a bounded measured selection interface.

Enumerate exact divisor transitions and all admitted <=4-stage local
groups; don't optimize radix order independently of the fusion boundary.
The proxy is not hardware timing. Rust owns explicit gather validity.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import prod,isfinite
import numpy as np
from gpu_dashi_fourier_plan import (NativePlan,Op,MAX_N,FUSED_TILE,ct,
    rust_schedule,pack_initial_gathers,smooth,dispatch_groups)

@dataclass(frozen=True)
class Weights:
    arithmetic:float=1
    traffic:float=1
    dispatch:float=10000
    sync:float=10
    padded:float=1

def candidates(n,dtype,weights=Weights(),keep=4):
    dtype=np.dtype(dtype)
    if not 2<=n<=MAX_N or not smooth(n) or dtype not in (np.dtype("complex64"),np.dtype("complex128")):
        raise ValueError("smooth native transform")
    w=tuple(vars(weights).values())
    if not all(isfinite(v) and v>=0 for v in w) or not any(w) or not 1<=keep<=16:
        raise ValueError("joint cost parameters")
    def groups(rem,prefix=(),R=1):
        if prefix:yield prefix,R
        if len(prefix)==4:return
        for r in range(2,17):
            if R*r<=FUSED_TILE and rem%(R*r)==0:
                yield from groups(rem,prefix+(r,),R*r)
    @lru_cache(None)
    def dp(m):
        if m==n:return ((0.,()),)
        out=[]
        for rs,R in groups(n//m):
            B=min(m,FUSED_TILE//R)
            count=n//(m*R)*((m+B-1)//B)
            if count>65535:continue
            # Multi-output radix2/3/4 vs generic per-output accumulation.
            arithmetic=n*sum({2:5,3:8,4:9}.get(r,8*r) for r in rs)
            traffic=2*n*dtype.itemsize
            sync=count*(len(rs)+1)
            padded=count*((R*B+63)//64*64)-n
            c=(weights.arithmetic*arithmetic+weights.traffic*traffic+
               weights.dispatch+weights.sync*sync+weights.padded*padded)
            for old,path in dp(m*R):out.append((c+old,(rs,)+path))
        return tuple(sorted(out)[:keep])
    return dp(1)

def compile_joint(n,inverse,dtype,binary,groups,workspace_limit=256<<20):
    dtype=np.dtype(dtype);groups=tuple(tuple(g) for g in groups)
    stages=tuple(r for g in groups for r in g)
    if not groups or prod(stages)!=n or any(not 1<=len(g)<=4 or prod(g)>FUSED_TILE or any(not 2<=r<=16 for r in g) for g in groups):
        raise ValueError("invalid joint partition")
    schedule=lambda nn,inv:rust_schedule(binary,nn,inv,tuple(reversed(stages)))
    ops=ct(n,inverse,dtype,schedule)
    out=[];i=0;m=1
    for group in groups:
        packed=sum((r-1)<<(4*j) for j,r in enumerate(group))
        R=prod(group);last=ops[i+len(group)-1];a=ops[i]
        if tuple(op.params[2] for op in ops[i:i+len(group)])!=group:raise ValueError("Rust stage order mismatch")
        flags=len(group)|(256 if i==0 else 0)|(512 if last.params[3] else 0)
        out.append(Op("tiled",n,(n,m,packed,flags),a.table,a.phase))
        i+=len(group);m*=R
    p=NativePlan(n,dtype,inverse,pack_initial_gathers(out),"joint-fused")
    if 3*p.capacity*dtype.itemsize+2*p.metadata_bytes>workspace_limit or any(dispatch_groups(op)>65535 for op in p.ops):
        raise ValueError("native joint resource limit")
    return p
