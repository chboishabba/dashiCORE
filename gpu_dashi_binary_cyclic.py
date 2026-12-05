"""Fixed-kernel cyclic convolution on arbitrary lengths using binary NTT.

No Nth root required. Original Paper9 linear-product arithmetic remains owner.
Kernel spectrum preparation is explicit; caller may produce it with an actual
native NTT and read back once at setup. Runtime uses one resident plan.
"""
from dataclasses import replace
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,readonly
from gpu_dashi_ntt import compile_ntt,check_field,emulate as ntt_emulate

def padded_length(n):
    if not isinstance(n,int) or n<1:raise ValueError("positive cyclic length")
    m=1<<(2*n-2).bit_length()
    if m>MAX_N:raise ValueError("binary padding exceeds native capacity")
    return m

def compile_kernel_preparation(n,p,schedule,workspace_limit=256<<20):
    m=padded_length(n)
    return compile_ntt(m,p,False,schedule,workspace_limit)

def kernel_input(kernel,p):
    a=np.asarray(kernel)
    if a.ndim!=1 or not np.issubdtype(a.dtype,np.integer):raise ValueError("integer kernel required")
    m=padded_length(len(a));out=np.zeros(m,dtype=np.uint32);out[:len(a)]=a%p
    return out

def compile_cyclic(n,p,spectrum,schedule,workspace_limit=256<<20):
    check_field(p);m=padded_length(n);dtype=np.dtype("uint32")
    if n==1:raise ValueError("singleton convolution use scalar product")
    if spectrum.dtype!=dtype or spectrum.shape!=(m,) or np.any(spectrum>=p):raise ValueError("canonical binary kernel spectrum required")
    fw=compile_ntt(m,p,False,schedule,workspace_limit);iv=compile_ntt(m,p,True,schedule,workspace_limit)
    # Padding and fixed spectrum are fused into first original gather.
    def patch(op,flag,extra):
        nn,start,packed,flags=op.params
        return replace(op,params=(nn,start,packed,flags|flag),phase=readonly(np.concatenate((op.phase,extra))))
    f=list(fw.ops);g=list(iv.ops)
    f[0]=patch(f[0],2048,np.array([n],dtype=dtype))
    R=(1<<32)%p
    encoded=np.fromiter((int(v)*R%p for v in spectrum),dtype=dtype,count=m)
    g[0]=patch(g[0],4096,encoded)
    dummy=readonly(np.array([0],dtype=dtype))
    ops=tuple(f+g+[Op("ntt_fold",n,(n,p,m,0),dummy)])
    out=NativePlan(n,dtype,False,ops,"binary-cyclic-convolution",p)
    if 3*out.capacity*4+2*out.metadata_bytes>workspace_limit:raise ValueError("convolution workspace limit")
    return out

def emulate_cyclic(n,p,x,spectrum,schedule):
    """Independent host composition of the same padded NTT mathematical plan."""
    if x.dtype!=np.uint32 or x.shape!=(n,) or np.any(x>=p):raise ValueError("invalid source")
    m=padded_length(n);a=np.zeros(m,dtype=np.uint32);a[:n]=x
    f=ntt_emulate(compile_ntt(m,p,False,schedule),a)
    v=np.fromiter((int(a)*int(b)%p for a,b in zip(f,spectrum)),dtype=np.uint32,count=m)
    y=ntt_emulate(compile_ntt(m,p,True,schedule),v).astype(np.uint64)
    out=y[:n].copy();out[:n-1]+=y[n:2*n-1]
    return (out%p).astype(np.uint32)

def prepare_cyclic(handles,kernel,p,schedule,workspace_limit=256<<20):
    """Explicit one-time native preparation; setup readback/upload is charged."""
    from gpu_dashi_fourier_resident import ResidentFourier
    x=kernel_input(kernel,p)
    plan=compile_kernel_preparation(len(kernel),p,schedule,workspace_limit)
    receiver=ResidentFourier(handles,plan)
    # On uncertain retirement, existing receiver refuses release. Do not fall back.
    spectrum,_=receiver.run_io(x)
    receiver.close()
    return compile_cyclic(len(kernel),p,spectrum,schedule,workspace_limit)
