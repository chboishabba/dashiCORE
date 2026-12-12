"""Exact video-style predictor/residual receiver for selected tensor spectra.

The caller supplies a previous exact source/spectrum (same ordered frequencies).
Translation and sign predict the next source and spectrum. Explicit signed
corrections reconstruct the actual successor; no hash-only or lossy reuse.
This tranche transports predicted spectral pairs and correction words via host
IO; it is not yet a GPU-resident multi-frame cache.
"""
from dataclasses import dataclass
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N
from gpu_dashi_geometric_tensor import phase

def _trits(x,depth):
    a=np.asarray(x)
    if a.shape!=(3**depth,) or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):
        raise ValueError("original balanced trit carrier required")
    return a.astype(np.int8)

def _ks(depth,indices):
    ks=tuple(indices)
    if not ks or any(not isinstance(k,(int,np.integer)) or not 0<=k<3**depth for k in ks) or len(set(ks))!=len(ks):
        raise ValueError("distinct original tensor frequencies required")
    return tuple(map(int,ks))

def translate_source(a,depth,shift,sign):
    a=_trits(a,depth)
    if not isinstance(shift,(int,np.integer)) or not 0<=shift<len(a) or sign not in (-1,1):
        raise ValueError("invalid original tensor translation or orientation")
    # Digitwise j-shift, not cyclic subtraction mod 3**depth.
    pos=np.arange(len(a),dtype=np.int32);q=pos.copy()
    src=np.zeros_like(q);place=1;h=int(shift)
    for _ in range(depth):
        src+=((q%3-h%3)%3)*place;q//=3;h//=3;place*=3
    return a[src]*sign

def rotate(a,b,r):
    return (a,b) if r==0 else (-b,a-b) if r==1 else (b-a,-a)

def predict_pairs(previous_pairs,depth,indices,shift,sign):
    ks=_ks(depth,indices);n=3**depth
    a=np.asarray(previous_pairs)
    if a.shape!=(len(ks),2) or not np.issubdtype(a.dtype,np.integer) or np.any(a < -n) or np.any(a > n):
        raise ValueError("bounded exact source spectrum required")
    if not isinstance(shift,(int,np.integer)) or not 0<=shift<n or sign not in (-1,1):
        raise ValueError("invalid predictor")
    return np.array([tuple(sign*v for v in rotate(int(u),int(v),phase(int(shift),k))) for k,(u,v) in zip(ks,a)],dtype=np.int32)

@dataclass(frozen=True)
class DeltaReceipt:
    depth:int
    shift:int
    sign:int
    addresses:np.ndarray
    differences:np.ndarray
    @property
    def packed_bytes(self):
        # Fixed-width payload model: u32 shift + orientation and u32 count
        # (two u32 header words), one u32 correction word per changed position.
        # Frame identity, frequencies and previous state are external known context.
        return 8+4*len(self.addresses)

def make_receipt(previous,current,depth,shift,sign):
    cur=_trits(current,depth)
    pred=translate_source(previous,depth,shift,sign)
    delta=cur-pred
    ix=np.flatnonzero(delta).astype(np.uint32)
    return DeltaReceipt(depth,int(shift),int(sign),readonly(ix),readonly(delta[ix].astype(np.int8)))

def reconstruct(previous,receipt):
    x=translate_source(previous,receipt.depth,receipt.shift,receipt.sign).astype(np.int16)
    ix=receipt.addresses;dv=receipt.differences
    if ix.ndim!=1 or dv.shape!=ix.shape or ix.dtype!=np.uint32 or not np.issubdtype(dv.dtype,np.integer) or np.any(ix>=len(x)) or np.any(dv==0) or np.any(dv<-2) or np.any(dv>2) or np.any(ix[1:]<=ix[:-1]):
        raise ValueError("invalid correction fibre")
    x[ix]+=dv
    return _trits(x,receipt.depth)

def compile_delta(depth,indices,count,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 1<=depth<=12:raise ValueError("admitted tensor depth")
    n=3**depth;ks=_ks(depth,indices);k=len(ks)
    if not isinstance(count,int) or not 0<=count<=n or k>65535:raise ValueError("correction count")
    # Each correction packs 20-bit original address and 3-bit biased delta.
    op=Op("spectral_delta",2*k,(n,count,k,0),
          readonly(np.array(ks,dtype=np.uint32)),readonly(np.array([0],dtype=np.uint32)))
    p=NativePlan(2*k+count,np.dtype("uint32"),False,(op,),"spectral-delta",output_n=2*k,tensor_request=(depth,ks))
    if 3*p.capacity*4+2*p.metadata_bytes>workspace_limit:raise ValueError("delta workspace budget")
    return p

def pack_delta_words(plan,predicted_pairs,receipt):
    n,count,k,_=plan.ops[0].params
    if 3**receipt.depth!=n or len(receipt.addresses)!=count:raise ValueError("receipt mismatch")
    a=np.asarray(predicted_pairs)
    if a.shape!=(k,2) or not np.issubdtype(a.dtype,np.integer) or np.any(a < -n) or np.any(a > n):
        raise ValueError("predicted pair bounds")
    ix=receipt.addresses;dv=receipt.differences
    if ix.dtype!=np.uint32 or ix.shape!=(count,) or dv.shape!=(count,) or not np.issubdtype(dv.dtype,np.integer) or np.any(ix>=n) or np.any(dv==0) or np.any(dv<-2) or np.any(dv>2) or np.any(ix[1:]<=ix[:-1]):
        raise ValueError("invalid correction fibre")
    corrections=ix|((dv.astype(np.int32)+2).astype(np.uint32)<<20)
    out=np.concatenate((a.astype(np.int32).reshape(-1).view(np.uint32),corrections))
    validate_delta_words(plan,out)
    return out

def validate_delta_words(plan,x):
    n,count,k,_=plan.ops[0].params
    if x.dtype!=np.uint32 or x.shape!=(2*k+count,):raise ValueError("delta word layout")
    a=x[:2*k].view(np.int32);w=x[2*k:]
    ix=w&((1<<20)-1);v=w>>20
    if np.any(a < -n) or np.any(a > n) or np.any(ix>=n) or np.any(v>4) or np.any(v==2) or np.any(ix[1:]<=ix[:-1]):
        raise ValueError("invalid delta words")

def emulate_delta(plan,x):
    validate_delta_words(plan,x)
    n,count,k,_=plan.ops[0].params
    out=x[:2*k].view(np.int32).reshape(k,2).astype(np.int64)
    for i,f in enumerate(plan.ops[0].table):
        for w in map(int,x[2*k:]):
            addr=w&((1<<20)-1);v=(w>>20)-2
            out[i]+=rotate(v,0,phase(addr,int(f)))
    return out.astype(np.int32).reshape(-1).view(np.uint32)
