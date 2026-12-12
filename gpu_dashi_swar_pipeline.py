"""Fused SWAR phase pipeline and packed first dense tensor stage.

Reuse Pack5, C9 rank pairs, and the original Eisenstein tiled receiver.
Geometry is tensor (C3)^d, never cyclic C_(3^d).
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N,fuse_global,tiled_geometry
from gpu_dashi_rank20 import decode_table
from gpu_dashi_c9_rank import unpack_c9_rank
from gpu_dashi_geometric_tensor import phase
from gpu_dashi_eisenstein import PAPER9
from gpu_dashi_ntt import check_field

def signed_digits(k):
    """Represent base3 digits 0,1,2 as 0,+1,-1 in two bitplanes."""
    s=p=0;i=0
    while k:
        d=k%3
        if d:s|=1<<i
        if d==1:p|=1<<i
        i+=1;k//=3
    return s,p

def low_masks(f):
    return tuple(sum(1<<j for j in range(9) if phase(j,f)==r) for r in (0,1))

def compile_swar(depth,indices,workspace_limit=256<<20,*,chunk=256):
    if not isinstance(depth,int) or not 2<=depth<=12:raise ValueError("tensor depth")
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("chunk words")
    n=3**depth;blocks=n//9;words=(blocks+1)//2
    ks=tuple(indices)
    if not ks or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks) or len(set(ks))!=len(ks):
        raise ValueError("original frequency addresses")
    k=len(ks);groups=(words+chunk-1)//chunk
    if ((k+3)//4)*groups>65535:raise ValueError("dispatch bound; split consumer")
    size=2*k*groups
    if 12*max(words,size)+2*(16*k+976)>workspace_limit:raise ValueError("workspace budget")
    rows=[]
    for f in map(int,ks):
        rows.extend((*low_masks(f%9),*signed_digits(f//9)))
    lut=decode_table();table=readonly(np.array(rows,dtype=np.uint32))
    ops=[Op("swar_phase",size,(blocks,k,chunk,groups),table,lut)]
    if groups>1:
        dummy=readonly(np.array([0],dtype=np.uint32))
        ops.append(Op("swar_phase_reduce",2*k,(k,groups,0,0),dummy))
    return NativePlan(words,np.dtype("uint32"),False,tuple(ops),"swar-phase-pipeline",output_n=2*k,tensor_request=(depth,tuple(map(int,ks))))

def compile_packed_dense(depth,p,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 2<=depth<=12 or p not in PAPER9:raise ValueError("tensor field/depth")
    check_field(p);n=3**depth;blocks=n//9;words=(blocks+1)//2
    masks=readonly(np.array([v for f in range(9) for v in low_masks(f)],dtype=np.uint32))
    lut=decode_table()
    first=Op("packed_tensor_first",2*n,(blocks,p,0,0),masks,lut)
    R=1<<32
    meta=readonly(np.array([p,(-pow(p,-1,R))%R,R%p],dtype=np.uint32))
    stages=[Op("stage",n,(n,3**(j+1),3,0),meta) for j in range(2,depth)]
    ops=[first]
    for op in fuse_global(stages):
        if op.kind=="tiled":
            nn,m,packed,flags=op.params;flags&=7
        else:
            nn,s,r,_=op.params;m=s//r;packed=r-1;flags=1
        a=Op("eisenstein_tiled",2*n,(nn,m,packed,flags),meta,meta)
        tiled_geometry(a);ops.append(a)
    out=NativePlan(words,np.dtype("uint32"),False,tuple(ops),"packed-dense-tensor",p,2*n)
    if 3*out.capacity*4+2*out.metadata_bytes>workspace_limit:raise ValueError("workspace")
    return out

def emulate_swar(plan,x):
    op=plan.ops[0];blocks,k,chunk,groups=op.params
    ranks=unpack_c9_rank(x,blocks)
    a=((ranks[:,None]//np.array([3**i for i in range(9)],dtype=np.uint32))%3).astype(np.int32)-1
    out=[]
    for m0,m1,s,p in op.table.reshape(-1,4):
        m0,m1,s,p=map(int,(m0,m1,s,p))
        c=[a[:,[j for j in range(9) if m0>>j&1]].sum(axis=1),
           a[:,[j for j in range(9) if m1>>j&1]].sum(axis=1)]
        c.append(a.sum(axis=1)-c[0]-c[1])
        q=[]
        for b in range(blocks):
            bs,bp=signed_digits(b);live=bs&s
            q.append((live.bit_count()-2*((bp^p)&live).bit_count())%3)
        q=np.array(q);c=[sum(int(v[q==(r-j)%3].sum()) for j,v in enumerate(c)) for r in range(3)]
        out.extend((c[0]-c[2],c[1]-c[2]))
    return np.array(out,dtype=np.int32).view(np.uint32)

def emulate_packed_dense(plan,x):
    from gpu_dashi_eisenstein import compile_tensor,emulate_tensor,pack_pairs
    blocks=plan.ops[0].params[0];n=blocks*9;p=plan.modulus
    rank=unpack_c9_rank(x,blocks)
    a=((rank[:,None]//np.array([3**i for i in range(9)],dtype=np.uint32))%3).astype(np.int32).reshape(-1)-1
    depth=0
    while 3**depth<n:depth+=1
    # Independent original full tensor oracle, not shader execution.
    return emulate_tensor(compile_tensor(depth,p),pack_pairs(np.stack((a,np.zeros(n,dtype=np.int32)),axis=1),p))
