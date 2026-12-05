"""Common resident two-operand NTT and exact image coordinates.

Paper9 supplies Montgomery and CRT/carry owners. Both changing operands
stay Montgomery encoded across the forward/product/inverse boundary.
"""
from dataclasses import replace
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,readonly,smooth,dispatch_groups
from gpu_dashi_ntt import compile_ntt,check_field,emulate

def budget(p,limit):
    if 3*p.capacity*p.dtype.itemsize+2*p.metadata_bytes>limit:raise ValueError("workspace limit")
    if any(dispatch_groups(op)>65535 for op in p.ops):raise ValueError("dispatch limit")
    return p

def flags(op,clear=0,add=0,phase=None,kind=None,n=None):
    nn,m,packed,f=op.params
    return replace(op,kind=kind or op.kind,n=op.n if n is None else n,
                   params=(nn,m,packed,(f&~clear)|add),phase=op.phase if phase is None else phase)

def compile_product(a,b,p,schedule,workspace_limit=256<<20,*,cyclic=False,direct=True):
    check_field(p)
    if not isinstance(a,int) or not isinstance(b,int) or a<1 or b<1 or (cyclic and a!=b):
        raise ValueError("operand lengths")
    if a+b==2:raise ValueError("singleton use scalar multiplication")
    n=a+b-1
    direct=cyclic and direct and smooth(a) and (p-1)%a==0
    M=a if direct else 1<<(n-1).bit_length()
    if M>MAX_N or (p-1)%M:raise ValueError("transform capacity or field")
    fw=compile_ntt(M,p,False,schedule,workspace_limit)
    iv=compile_ntt(M,p,True,schedule,workspace_limit)
    # Batched original forward stages. Retain Montgomery output instead of
    # decode+re-encode; inverse first load fuses their pointwise product.
    meta=readonly(np.concatenate((fw.ops[0].phase,np.array([a,b],dtype=np.uint32))))
    f=[flags(op,clear=512,phase=meta,kind="ntt_two_forward",n=2*M) for op in fw.ops]
    g=list(iv.ops);g[0]=flags(g[0],add=8192)
    out=a if cyclic else n
    ops=f+g
    if cyclic and not direct:
        ops.append(Op("ntt_fold",a,(a,p,M,0),readonly(np.array([0],dtype=np.uint32))))
    return budget(NativePlan(a+b,np.dtype("uint32"),False,tuple(ops),
                   "two-operand-direct-cyclic" if direct else ("two-operand-binary-cyclic" if cyclic else "two-operand-linear"),p,out),workspace_limit)

def pack_product(a,b,p):
    def v(x):
        x=np.asarray(x)
        if x.ndim!=1 or not len(x) or not np.issubdtype(x.dtype,np.integer):raise ValueError("integer coefficients")
        return np.asarray(x%p,dtype=np.uint32)
    return np.concatenate((v(a),v(b)))

def direct_product(a,b,p,cyclic=False):
    a=list(map(int,a));b=list(map(int,b));n=len(a) if cyclic else len(a)+len(b)-1
    out=[0]*n
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[(i+j)%n]=(out[(i+j)%n]+x*y)%p
    return np.array(out,dtype=np.uint32)

def image_support(spectrum,p):
    s=np.asarray(spectrum)
    if s.ndim!=1 or not len(s) or s.dtype!=np.uint32 or np.any(s>=p):
        raise ValueError("canonical kernel spectrum")
    active=np.flatnonzero(s).astype(np.uint32)
    mapping=np.full(len(s),0xffffffff,dtype=np.uint32)
    mapping[active]=np.arange(len(active),dtype=np.uint32)
    return readonly(active),readonly(mapping)

def compile_image(spectrum,p,schedule,workspace_limit=256<<20):
    """Return only nonzero-kernel spectral coordinates, in original order.

    Actual spectrum of fixed kernel must be bound by producer; this is not
    a hash or guessed sparsity claim. Rank-zero image has no payload and uses
    the explicit zero receiver outside Vulkan.
    """
    check_field(p);active,mapping=image_support(spectrum,p);n=len(spectrum);r=len(active)
    if n<2 or r==0:raise ValueError("singleton or zero image uses scalar/zero receiver")
    fw=compile_ntt(n,p,False,schedule,workspace_limit)
    f=list(fw.ops);last=f[-1]
    m=readonly(np.concatenate((last.phase,mapping,spectrum[active])))
    f[-1]=flags(last,add=32768,phase=m,n=r)
    return budget(NativePlan(n,np.dtype("uint32"),False,tuple(f),"cyclic-image",p,r),workspace_limit),active

def compile_image_restore(spectrum,p,schedule,workspace_limit=256<<20):
    check_field(p);active,mapping=image_support(spectrum,p);n=len(spectrum);r=len(active)
    if n<2 or r==0:raise ValueError("singleton or zero image uses scalar/zero receiver")
    iv=compile_ntt(n,p,True,schedule,workspace_limit);g=list(iv.ops)
    g[0]=flags(g[0],add=16384,phase=readonly(np.concatenate((g[0].phase,mapping))))
    return budget(NativePlan(r,np.dtype("uint32"),True,tuple(g),"cyclic-image-restore",p,n),workspace_limit)

def emulate_image(spectrum,p,x,schedule):
    active,_=image_support(spectrum,p);n=len(spectrum)
    a=emulate(compile_ntt(n,p,False,schedule),x)
    return np.fromiter((int(a[i])*int(spectrum[i])%p for i in active),dtype=np.uint32,count=len(active))
