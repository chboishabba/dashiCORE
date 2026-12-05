"""Exact mixed-radix NTT on the common resident global fibre executor.

Paper9 owns original integer multiplication, Montgomery word proof and CRT/carry.
This receiver extends its scalar arithmetic to the Fourier tile geometry.
Positive forward root convention follows Paper9. No GPU fallback.
"""
from math import isqrt
from functools import lru_cache
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,FUSED_TILE,readonly,ct,fuse_global,tiled_geometry

# Original Paper9 primes plus conventional NTT-friendly ternary lanes.
FIELDS={998244353:3,1004535809:3,1811939329:13,2013265921:31,
        483729409:23,1088391169:11}

@lru_cache(None)
def check_field(p):
    if p not in FIELDS or not 2<p<2**31 or any(p%d==0 for d in range(2,isqrt(p)+1)):
        raise ValueError("unsupported or nonprime field")
    g=FIELDS[p];m=p-1;f=[];d=2
    while d*d<=m:
        if m%d==0:
            f.append(d)
            while m%d==0:m//=d
        d+=1
    if m>1:f.append(m)
    if any(pow(g,(p-1)//d,p)==1 for d in f):
        raise ValueError("nonprimitive root")
    return g

def compile_ntt(n,p,inverse,schedule,workspace_limit=256<<20,*,fuse=True):
    g=check_field(p)
    if not 1<=n<=MAX_N or (p-1)%n:
        raise ValueError("incompatible NTT length")
    dtype=np.dtype("uint32")
    if n==1:return NativePlan(n,dtype,inverse,(),"ntt",p)
    if 12*n>workspace_limit:raise ValueError("workspace budget exceeded")
    # Reuse the checked original schedule without constructing complex roots.
    manifest=schedule(n,inverse)
    idx=np.asarray(manifest["gather"],dtype=np.uint32)
    if idx.shape!=(n,) or not np.array_equal(np.sort(idx),np.arange(n)):
        raise ValueError("invalid gather")
    z=pow(g,(p-1)//n,p)
    if inverse:z=pow(z,-1,p)
    word=1<<32
    ni=(-pow(p,-1,word))%word
    R=word%p
    values=np.empty(n,dtype=dtype);v=R
    for i in range(n):
        values[i]=v;v=v*z%p
    roots=readonly(values)
    meta=readonly(np.concatenate((np.array([p,ni,R*R%p,pow(n,-1,p) if inverse else 1],dtype=dtype),idx)))
    stages=[];span=1
    for nn,s,r,norm in manifest["stages"]:
        if nn!=n or not 2<=r<=16 or s!=span*r or n%s or norm!=int(inverse and s==n):
            raise ValueError("invalid Rust stage")
        stages.append(Op("first" if span==1 else "stage",n,(n,s,r,norm),roots,meta if span==1 else None))
        span=s
    if span!=n:raise ValueError("incomplete schedule")
    partition=fuse_global(stages) if fuse else stages
    ops=[]
    for i,op in enumerate(partition):
        if op.kind=="tiled":
            nn,m,packed,flags=op.params
            flags=flags&7
        else:
            nn,s,r,norm=op.params;m=s//r;packed=r-1;flags=1
        flags|=(256 if i==0 else 0)|(512 if i==len(partition)-1 else 0)
        node=Op("ntt_tiled",n,(n,m,packed,flags),roots,meta)
        tiled_geometry(node)
        ops.append(node)
    plan=NativePlan(n,dtype,inverse,tuple(ops),"ntt",p)
    if 3*n*4+2*plan.metadata_bytes>workspace_limit:
        raise ValueError("workspace budget exceeded")
    return plan

def montgomery(x,y,p,ni):
    """Literal Paper9 word model, not optimized CPU execution."""
    mask=(1<<32)-1
    ab=x*y
    q=((ab&mask)*ni)&mask
    mp=q*p
    low=(ab&mask)+(mp&mask)
    assert low&mask==0
    t=(ab>>32)+(mp>>32)+(low>>32)
    assert t<2*p
    return t-p if t>=p else t

def emulate(plan,x):
    p=plan.modulus
    if len(x)!=plan.n or any(not 0<=int(v)<p for v in x):
        raise ValueError("noncanonical residue input")
    data=list(map(int,x))
    for op in plan.ops:
        n,m,packed,flags=op.params
        _,R,B,groups=tiled_geometry(op)
        chunks=(m+B-1)//B
        roots=list(map(int,op.table));meta=list(map(int,op.phase));ni=meta[1]
        out=[None]*n
        for group in range(groups):
            base=group//chunks*m*R;k0=group%chunks*B
            a=[0]*(R*B)
            for i in range(R*B):
                j,k=divmod(i,B);k+=k0
                if k<m:
                    addr=base+j*m+k
                    a[i]=montgomery(data[meta[4+addr]],meta[2],p,ni) if flags&256 else data[addr]
            span=1
            for h in range(flags&7):
                r=1+((packed>>(4*h))&15);span*=r;prev=span//r
                b=[0]*(R*B)
                for i in range(R*B):
                    j,k=divmod(i,B);k+=k0;l=j%span;off=j//span*span
                    if k<m:
                        b[i]=sum(montgomery(a[(off+t*prev+l%prev)*B+i%B],
                                  roots[t*(l*m+k)*(n//(m*span))%n],p,ni)
                                  for t in range(r))%p
                a=b
            for i,v in enumerate(a):
                j,k=divmod(i,B);k+=k0
                if k<m:
                    addr=base+j*m+k
                    assert out[addr] is None
                    out[addr]=montgomery(v,meta[3],p,ni) if flags&512 else v
        assert None not in out
        data=out
    return np.array(data,dtype=np.uint32)
