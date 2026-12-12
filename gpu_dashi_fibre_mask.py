"""Consumer-relative coarse/fine tensor mask geometry.

The common kernel of requested high characters defines the exact quotient.
Original packed source is not replaced or declared recoverable from the
quotient alone. Finer consumers reopen from the original source.
"""
from dataclasses import dataclass
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_rank20 import decode_table
from gpu_dashi_swar_pipeline import signed_digits,low_masks
from gpu_dashi_c9_rank import unpack_c9_rank

def digits(n,d):
    return [(n//3**i)%3 for i in range(d)]
def rank(ds):
    return sum(int(v)*3**i for i,v in enumerate(ds))

@dataclass(frozen=True)
class Fibre:
    depth:int
    rows:tuple
    pivots:tuple
    free:tuple
    @property
    def q(self):return 3**len(self.pivots)
    @property
    def size(self):return 3**len(self.free)
    def project(self,b):
        if not 0<=b<3**self.depth:raise ValueError("higher-fibre address")
        v=digits(b,self.depth)
        return rank(sum(a*x for a,x in zip(row,v))%3 for row in self.rows)
    def reopen(self,y,z):
        if not 0<=y<self.q or not 0<=z<self.size:raise ValueError("quotient/relative address")
        v=[0]*self.depth
        for j,a in zip(self.free,digits(z,len(self.free))):v[j]=a
        for j,row,a in zip(self.pivots,self.rows,digits(y,len(self.pivots))):
            v[j]=(a-sum(row[i]*v[i] for i in self.free))%3
        return rank(v)
    def coefficients(self,h):
        if not 0<=h<3**self.depth:raise ValueError("character address")
        v=digits(h,self.depth);c=[v[j] for j in self.pivots]
        if any(sum(a*row[i] for a,row in zip(c,self.rows))%3!=v[i] for i in range(self.depth)):
            raise ValueError("consumer requires finer quotient")
        return rank(c)

def common_fibre(d,high):
    if not isinstance(d,int) or not 0<=d<=10:raise ValueError("higher depth")
    hs=tuple(high)
    if not hs or any(not isinstance(h,(int,np.integer)) or not 0<=h<3**d for h in hs):raise ValueError("high characters")
    # Incremental elimination, at most d independent rows. Then RREF.
    basis={}
    for h in hs:
        v=digits(int(h),d)
        for j in sorted(basis):
            c=v[j]
            if c:v=[(a-c*b)%3 for a,b in zip(v,basis[j])]
        if not any(v):continue
        j=next(i for i,a in enumerate(v) if a)
        v=[a*v[j]%3 for a in v]
        for i,row in list(basis.items()):
            c=row[j]
            if c:basis[i]=[(a-c*b)%3 for a,b in zip(row,v)]
        basis[j]=v
    pivots=tuple(sorted(basis))
    return Fibre(d,tuple(tuple(basis[j]) for j in pivots),pivots,tuple(j for j in range(d) if j not in basis))

def validate_fibre(f):
    if not isinstance(f,Fibre) or not isinstance(f.depth,int) or not 0<=f.depth<=10:
        raise ValueError("tensor fibre depth")
    if not all(isinstance(v,tuple) for v in (f.rows,f.pivots,f.free)):
        raise ValueError("immutable fibre geometry")
    if len(f.rows)!=len(f.pivots) or any(not isinstance(row,tuple) or len(row)!=f.depth or any(not isinstance(v,(int,np.integer)) or not 0<=v<3 for v in row) for row in f.rows):
        raise ValueError("tensor row chart")
    if f!=common_fibre(f.depth,[rank(row) for row in f.rows] or [0]):
        raise ValueError("noncanonical tensor RREF")
    return f

def compile_fibre(depth,indices,workspace_limit=256<<20,*,chunk=256):
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded fibre chunk")
    if not isinstance(depth,int) or not 2<=depth<=12:raise ValueError("tensor depth")
    ks=tuple(indices);n=3**depth
    if not ks or len(ks)>65535 or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks) or len(set(ks))!=len(ks):
        raise ValueError("selected original frequencies")
    ks=tuple(map(int,ks));blocks=n//9;f=common_fibre(depth-2,[k//9 for k in ks])
    lows=tuple(sorted({k%9 for k in ks}));L=len(lows);Q=f.q
    # Metadata: rank, free count, number of local masks; free positional
    # weights; pivot positional weights and signed masks on free digits;
    # local phase-class masks. No per-original-address table.
    parts=(f.size+chunk-1)//chunk
    if Q*parts>65535:raise ValueError("fibre dispatch bound")
    meta=[len(f.pivots),len(f.free),L,parts,chunk]
    meta.extend(3**i for i in f.free)
    for j,row in zip(f.pivots,f.rows):
        meta.extend((3**j,*signed_digits(rank(row[i] for i in f.free))))
    for low in lows:meta.extend(low_masks(low))
    consumer=[v for k in ks for v in (lows.index(k%9),*signed_digits(f.coefficients(k//9)))]
    lut=decode_table()
    ops=[Op("fibre_project",2*L*Q*parts,(blocks,Q,f.size,parts),readonly(np.array(meta,dtype=np.uint32)),lut)]
    if parts>1:
        ops.append(Op("fibre_join",2*L*Q,(L*Q,parts,0,0),readonly(np.array([0],dtype=np.uint32))))
    ops.append(Op("fibre_consume",2*len(ks),(Q,len(ks),L,0),readonly(np.array(consumer,dtype=np.uint32)),lut))
    ops=tuple(ops)
    p=NativePlan((blocks+1)//2,np.dtype("uint32"),False,ops,"coarse-fine-mask",output_n=2*len(ks),tensor_request=(depth,ks))
    if 12*p.capacity+2*p.metadata_bytes>workspace_limit:raise ValueError("fibre workspace")
    return p,f

def emulate_fibre(plan,f,x):
    a,b=plan.ops[0],plan.ops[-1];blocks,Q,S,parts=a.params
    L=int(a.table[2]);chunk=int(a.table[4])
    ranks=unpack_c9_rank(x,blocks)
    trits=((ranks[:,None]//np.array([3**j for j in range(9)],dtype=np.uint32))%3).astype(np.int64)-1
    partial=np.zeros((Q,parts,9),dtype=np.int64)
    for y in range(Q):
        for z in range(S):partial[y,z//chunk]+=trits[f.reopen(y,z)]
    coarse=partial.sum(axis=1)
    off=5+len(f.free)+3*len(f.pivots)
    pairs=np.empty((L,Q,2),dtype=np.int64)
    for i,(m0,m1) in enumerate(a.table[off:].reshape(-1,2)):
        c0=coarse[:,[j for j in range(9) if int(m0)>>j&1]].sum(axis=1)
        c1=coarse[:,[j for j in range(9) if int(m1)>>j&1]].sum(axis=1)
        c2=coarse.sum(axis=1)-c0-c1
        pairs[i]=np.stack((c0-c2,c1-c2),axis=1)
    out=[]
    for low,s,p in b.table.reshape(-1,3):
        u=v=0
        for y,(a0,b0) in enumerate(pairs[int(low)]):
            ys,yp=signed_digits(y);live=ys&int(s)
            t=(live.bit_count()-2*((yp^int(p))&live).bit_count())%3
            aa,bb=((a0,b0),(-b0,a0-b0),(b0-a0,-a0))[t]
            u+=int(aa);v+=int(bb)
        out.extend((u,v))
    return np.array(out,dtype=np.int32).view(np.uint32)
