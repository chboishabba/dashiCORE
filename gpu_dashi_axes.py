"""Batched smooth axes and twiddle-free coprime Good-Thomas chart."""
from dataclasses import replace
from math import prod,gcd
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,ct,_as_tiled,affine,optimize,readonly,MAX_N,smooth,dispatch_groups

def _shape(shape,dtype):
    shape=tuple(shape);dtype=np.dtype(dtype)
    if not shape or any(not isinstance(n,int) or n<1 for n in shape) or prod(shape)>MAX_N or dtype not in (np.dtype("complex64"),np.dtype("complex128")):
        raise ValueError("shape or scalar contract")
    return shape,dtype

def _axis(shape,axis,inverse,dtype,schedule):
    n=shape[axis];total=prod(shape)
    if n==1:return ()
    if not smooth(n):raise ValueError("native batched axis requires supported smooth length")
    # Exact chart permutation; fuse adjacent axis boundaries via existing affine optimizer.
    idx=np.moveaxis(np.arange(total,dtype=np.uint32).reshape(shape),axis,-1).reshape(-1)
    perm=affine(idx,np.ones(total,dtype=dtype),total,dtype)
    restore=affine(np.argsort(idx),np.ones(total,dtype=dtype),total,dtype)
    body=tuple(replace(op,kind="batch_tiled",n=total) for op in _as_tiled(ct(n,inverse,dtype,schedule)))
    return (perm,)+body+(restore,)

def _admit(p,workspace):
    if 3*p.capacity*p.dtype.itemsize+2*p.metadata_bytes>workspace or any(dispatch_groups(op)>65535 for op in p.ops):
        raise ValueError("native batch resource budget")
    return p

def compile_axes(shape,axes,inverse,dtype,schedule,workspace_limit=256<<20):
    shape,dtype=_shape(shape,dtype);axes=tuple(axes)
    if not axes or len(set(axes))!=len(axes) or any(not isinstance(i,int) or not 0<=i<len(shape) for i in axes):
        raise ValueError("distinct explicit axes")
    total=prod(shape);ops=tuple(op for ax in axes for op in _axis(shape,ax,inverse,dtype,schedule))
    return _admit(NativePlan(total,dtype,inverse,optimize(ops,dtype),"batched-axes"),workspace_limit)

def compile_good_thomas(m,n,inverse,dtype,schedule,workspace_limit=256<<20):
    shape,dtype=_shape((m,n),dtype);N=m*n
    if m<2 or n<2 or gcd(m,n)!=1:raise ValueError("coprime factors required")
    a=np.arange(m,dtype=np.int64)[:,None];b=np.arange(n,dtype=np.int64)[None,:]
    # x=e_m*a+e_n*b; local output (c,d) corresponds to k=n*c+m*d mod N.
    gather=(a*n*pow(n,-1,m)+b*m*pow(m,-1,n))%N
    output=(a*n+b*m)%N
    ones=np.ones(N,dtype=dtype)
    body=compile_axes(shape,(0,1),inverse,dtype,schedule,workspace_limit)
    ops=(affine(gather.reshape(-1),ones,N,dtype),)+body.ops+(affine(np.argsort(output.reshape(-1)),ones,N,dtype),)
    return _admit(NativePlan(N,dtype,inverse,optimize(ops,dtype),"good-thomas"),workspace_limit)

def emulate_axes(plan,x):
    from check_dashi_fourier_native import emulate
    for op in plan.ops:
        if op.kind=="batch_tiled":
            local=replace(op,kind="tiled",n=op.params[0])
            n=local.n
            x=np.concatenate([emulate(replace(plan,n=n,ops=(local,)),x[i:i+n]) for i in range(0,len(x),n)])
        else:x=emulate(replace(plan,ops=(op,)),x)
    return x
