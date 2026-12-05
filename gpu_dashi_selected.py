"""Consumer-indexed backward cut of the literal native CT graph.

Donor: PNPDAGCutsetFactorizationExact (retain original bypass/consumer).
This is structural demand propagation, not a generic sublinear FFT or P=NP claim.
"""
from dataclasses import dataclass
import numpy as np
from gpu_dashi_fourier_plan import (NativePlan,Op,MAX_N,readonly,ct,compile_plan,
                                    affine,smooth,phase_table)

@dataclass(frozen=True)
class CutReceipt:
    requested: tuple
    live_counts: tuple
    dependency_edges: int
    dense_edges: int
    index_bytes: int
    mode: str

def compile_selected(n,indices,inverse,dtype,schedule,workspace_limit=256<<20,*,force_cut=False):
    dtype=np.dtype(dtype)
    if not 1<=n<=MAX_N or dtype not in (np.dtype("complex64"),np.dtype("complex128")):
        raise ValueError("unsupported carrier or precision")
    ks=tuple(indices)
    if not ks or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks) or len(set(ks))!=len(ks):
        raise ValueError("distinct original output addresses required")
    # Order is explicitly consumer order, not sorted frequency order.
    ks=tuple(map(int,ks))
    full=compile_plan(n,inverse,dtype,schedule,workspace_limit)
    def full_path():
        ops=full.ops+(affine(np.asarray(ks),np.ones(len(ks),dtype=dtype),n,dtype),)
        result=NativePlan(n,dtype,inverse,ops,full.algorithm+"-selected",output_n=len(ks))
        if 3*result.capacity*dtype.itemsize+2*result.metadata_bytes>workspace_limit:
            raise ValueError("selected full path exceeds workspace")
        return result,CutReceipt(ks,(n,len(ks)),0,0,4*len(ks),"full")
    if n==1 or not smooth(n):
        if force_cut and n!=1:raise ValueError("structural cut currently requires CT")
        return full_path()
    stages=ct(n,inverse,dtype,schedule)
    needed=np.asarray(ks,dtype=np.int64)
    reversed_layers=[];counts=[len(ks)];edges=dense=0
    for op in reversed(stages):
        nn,span,r,norm=op.params;m=span//r
        j=np.arange(r,dtype=np.int64)[None,:]
        k=needed[:,None]%span
        source=(needed[:,None]//span)*span+j*m+k%m
        exponent=j*k*(n//span)%n
        edges+=source.size;dense+=n*r
        if op.kind=="first":
            # This is an original input address, not an omitted bypass.
            original=op.phase[source]
            previous=np.unique(original)
            local=original
        else:
            previous=np.unique(source)
            local=np.searchsorted(previous,source)
        table=np.concatenate((local.astype(np.uint32).ravel(),exponent.astype(np.uint32).ravel()))
        reversed_layers.append(Op("selected",len(needed),(len(needed),r,norm,n),op.table,readonly(table)))
        needed=previous;counts.append(len(needed))
    ops=tuple(reversed(reversed_layers))
    cut=NativePlan(n,dtype,inverse,ops,"ct-consumer-cut",output_n=len(ks))
    # Explicit conservative logical proxy. Fused full path gets its actual
    # amplitude-pass count; charge cut metadata and non-fused dispatches.
    cut_cost=edges*(dtype.itemsize+8)+sum(op.n*dtype.itemsize for op in ops)
    full_cost=2*n*dtype.itemsize*len(full.ops)+4*len(ks)
    admitted=3*cut.capacity*dtype.itemsize+2*cut.metadata_bytes<=workspace_limit
    if not admitted or (not force_cut and cut_cost>=full_cost):
        if force_cut:raise ValueError("cut exceeds workspace")
        return full_path()
    return cut,CutReceipt(ks,tuple(reversed(counts)),edges,dense,8*edges,"cut")

def emulate_selected(plan,x):
    # This is the independent compact DAG interpreter; full plans use their
    # existing emulation path rather than invent a second FFT.
    from check_dashi_fourier_native import emulate
    for op in plan.ops:
        if op.kind!="selected":
            from dataclasses import replace
            x=emulate(replace(plan,ops=(op,)),x);continue
        count,r,norm,n=op.params
        idx=op.phase[:count*r].reshape(count,r)
        exp=op.phase[count*r:].reshape(count,r)
        y=np.zeros(count,dtype=plan.dtype)
        for j in range(r):y+=x[idx[:,j]]*op.table[exp[:,j]]
        if norm:y/=n
        x=y
    return x
