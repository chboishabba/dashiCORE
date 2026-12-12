"""Paired sparse harmonic metadata, explicit residual and dense control.

This module plans device projection only. No replacement FFT, NNLS or
automatic fallback. The tail bound is for the represented dictionary in
exact arithmetic, not a calibrated physical/FP measurement certificate.
"""
from dataclasses import dataclass,replace
import hashlib,math
import numpy as np
from gpu_dashi_fourier_plan import Op,readonly
from gpu_dashi_audio_projection import (compile_audio_projection,validate_audio_plan,
    pack_pcm,unpack_statistics,dictionary_receipt)

@dataclass(frozen=True)
class SparseAudio:
    plan:object
    order:tuple
    tail:tuple
    dense_sha256:str
    retained_per_row:int

def _tail_bound(v):
    # Every represented coefficient is bounded above by ceil(v*2^40)/2^40.
    # The scale is a power of two, and 0<=v<=1+roundoff. Integer sum and
    # integer square root give an outward dyadic norm, including subnormals.
    scale=1<<40
    s=sum(math.ceil(float(x)*scale)**2 for x in v)
    q=math.isqrt(s)
    return (q+(q*q<s))/scale

def compile_sparse_audio(n,dtype,schedule,columns,keep,workspace_limit=256<<20):
    a=np.asarray(columns)
    if a.ndim!=2 or a.shape[0]==0 or a.shape[0]%2 or type(keep) is not int or not 1<=keep<=a.shape[1]:
        raise ValueError("two equal-size family axes and valid retained count required")
    half=a.shape[0]//2
    order=tuple(v for j in range(half) for v in (j,j+half))
    dense=compile_audio_projection(n,dtype,schedule,a[list(order)],workspace_limit)
    offsets=[0];indices=[];weights=[];tail=[]
    for j in range(0,len(order),2):
        masks=[]
        for i in order[j:j+2]:
            row=a[i]
            ix=np.argsort(-row,kind="stable")[:keep]
            mask=np.zeros(len(row),dtype=bool);mask[ix]=True
            masks.append(mask);tail.append(_tail_bound(row[~mask]))
        ix=np.flatnonzero(masks[0]|masks[1])
        v=np.zeros(len(ix),dtype=dense.dtype)
        v.real=np.where(masks[0][ix],a[order[j],ix],0)
        v.imag=np.where(masks[1][ix],a[order[j+1],ix],0)
        indices.extend(map(int,ix));weights.extend(v);offsets.append(len(indices))
    # Energy plus canonical padding occupies the final pair, no dict entries.
    offsets.append(len(indices))
    table=readonly(np.asarray(weights,dtype=dense.dtype))
    phase=readonly(np.asarray(offsets+indices,dtype=np.uint32))
    b=Op("audio_sparse_project",dense.result_n,(n//2+1,len(order),dense.result_n,len(indices)),table,phase)
    p=replace(dense,ops=dense.ops[:-1]+(b,))
    validate_audio_plan(p)
    if 3*p.capacity*p.dtype.itemsize+2*p.metadata_bytes>workspace_limit:raise ValueError("sparse audio workspace")
    return SparseAudio(p,order,tuple(tail),hashlib.sha256(a.tobytes()).hexdigest(),keep)

class ResidentSparseAudioProjection:
    def __init__(self,handles,compiled):
        from gpu_dashi_fourier_resident import ResidentFourier
        self.compiled=compiled;self.plan=compiled.plan
        if self.plan.ops[-1].kind!="audio_sparse_project":raise ValueError("not sparse")
        validate_audio_plan(self.plan)
        self.owner=ResidentFourier(handles,self.plan)
    def project_head(self,frame):
        raw,ms=self.owner.run_io(pack_pcm(frame,self.plan))
        z,q=unpack_statistics(raw,self.plan)
        # Return original family-major order; no exact Projection is emitted.
        order=list(self.compiled.order);head=np.empty_like(z);tail=np.empty(len(z))
        head[order]=z;tail[order]=self.compiled.tail
        return head,q,tail,ms
    def close(self):self.owner.close()
