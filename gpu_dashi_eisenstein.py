"""Binary-word exact Eisenstein tensor receiver.

No root of order 3**depth required. Each scalar is two ordinary canonical
residues in Fp[omega]/(omega**2+omega+1), interleaved as uint32 words.
Original Paper10 axis order is preserved (no cyclic digit reversal).
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,readonly,tiled_geometry,fuse_global,dispatch_groups
from gpu_dashi_ntt import check_field

PAPER9=(998244353,1004535809)

def compile_tensor(depth,p,inverse=False,workspace_limit=256<<20,*,fuse=True):
    if not isinstance(depth,int) or not 0<=depth<=12 or p not in PAPER9:
        raise ValueError("admitted Paper9 tensor depth/field required")
    check_field(p)
    if p%3!=2:raise ValueError("expected irreducible Eisenstein extension")
    n=3**depth;dtype=np.dtype("uint32")
    if n>MAX_N or 24*n>workspace_limit:raise ValueError("tensor workspace limit")
    if depth==0:return NativePlan(2,dtype,inverse,(),"eisenstein-tensor",p)
    R=1<<32
    meta=readonly(np.array([p,(-pow(p,-1,R))%R,pow(n,-1,p)*R%p],dtype=dtype))
    stages=[Op("stage",n,(n,3**(j+1),3,0),meta) for j in range(depth)]
    groups=fuse_global(stages) if fuse else stages
    ops=[]
    for i,op in enumerate(groups):
        if op.kind=="tiled":
            nn,m,packed,flags=op.params;flags&=7
        else:
            nn,s,r,_=op.params;m=s//r;packed=r-1;flags=1
        flags|=(1024 if inverse else 0)|(512 if inverse and i==len(groups)-1 else 0)
        node=Op("eisenstein_tiled",2*n,(n,m,packed,flags),meta,meta)
        tiled_geometry(node)
        if dispatch_groups(node)>65535:raise ValueError("tensor dispatch bound; use admitted fusion")
        ops.append(node)
    out=NativePlan(2*n,dtype,inverse,tuple(ops),"eisenstein-tensor",p)
    if 3*out.capacity*4+2*out.metadata_bytes>workspace_limit:raise ValueError("tensor workspace limit")
    return out

def pack_pairs(x,p):
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=2 or not np.issubdtype(a.dtype,np.integer):
        raise ValueError("integer Eisenstein pairs required")
    return np.asarray(a%p,dtype=np.uint32).reshape(-1)

def unpack_pairs(x):
    if x.dtype!=np.uint32 or x.ndim!=1 or len(x)%2:raise ValueError("pair word layout")
    return x.reshape(-1,2)

def emulate_tensor(plan,x):
    """Exact original tensor arithmetic, independent of shader tile layout."""
    p=plan.modulus
    if x.dtype!=np.uint32 or x.shape!=(plan.n,) or np.any(x>=p):raise ValueError("invalid words")
    a=x.astype(np.int64).reshape(-1,2)
    n=len(a);m=1
    def rot(v):return np.stack((-v[:,1],v[:,0]-v[:,1]),axis=1)
    def rot2(v):return np.stack((v[:,1]-v[:,0],-v[:,0]),axis=1)
    while m<n:
        v=a.reshape(-1,3,m,2);x0=v[:,0].reshape(-1,2);x1=v[:,1].reshape(-1,2);x2=v[:,2].reshape(-1,2)
        y0=(x0+x1+x2)%p;y1=(x0+rot(x1)+rot2(x2))%p;y2=(x0+rot2(x1)+rot(x2))%p
        if plan.inverse:y1,y2=y2,y1
        a=np.stack([v.reshape(-1,m,2) for v in (y0,y1,y2)],axis=1).reshape(-1,2);m*=3
    if plan.inverse:a=a*pow(n,-1,p)%p
    return a.astype(np.uint32).reshape(-1)
