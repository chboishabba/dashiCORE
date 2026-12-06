"""Selected exact tensor Fourier coefficients on balanced-trit bitplanes.

Distinct from dense ABI and 15-bit locality codec. Support/positive planes
preserve original trit values; phase masks express original tensor characters.
Result is interleaved signed int32 bit patterns stored in uint32.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N

def _words(a):
    a=np.asarray(a,dtype=np.uint32)
    v=np.zeros(32*((len(a)+31)//32),dtype=np.uint32);v[:len(a)]=a
    return np.bitwise_or.reduce(v.reshape(-1,32)<<np.arange(32,dtype=np.uint32),axis=1)

def pack_trits(x):
    a=np.asarray(x)
    if a.ndim!=1 or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):
        raise ValueError("balanced ternary vector required")
    if not len(a):raise ValueError("empty source")
    return np.stack((_words(a!=0),_words(a==1)),axis=1).reshape(-1)

def compile_packed_tensor(depth,indices,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 0<=depth<=12:
        raise ValueError("admitted tensor depth")
    n=3**depth;ks=tuple(indices)
    if not ks or len(set(ks))!=len(ks) or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks):
        raise ValueError("distinct original frequencies")
    w=(n+31)//32;k=len(ks)
    if k>65535:raise ValueError("packed dispatch bound; split consumer")
    # Metadata stores just two phase masks; phase2 is derived by subtraction.
    # Payload budget includes setup staging and two amplitude + IO buffers.
    if 3*max(2*w,2*k)*4+2*(8*w*k+4)>workspace_limit:
        raise ValueError("packed character workspace limit")
    if 2*max(w,k)>2*MAX_N:raise ValueError("packed carrier limit")
    positions=np.arange(n,dtype=np.uint32)
    masks=np.empty((k,w,2),dtype=np.uint32)
    for row,f in enumerate(ks):
        q=int(f);phase=np.zeros(n,dtype=np.uint32);stride=1
        while q:
            phase=(phase+(q%3)*(positions//stride%3))%3
            stride*=3;q//=3
        masks[row,:,0]=_words(phase==0);masks[row,:,1]=_words(phase==1)
    dummy=readonly(np.array([0],dtype=np.uint32))
    op=Op("packed_eisenstein",2*k,(w,n,k,0),readonly(masks.reshape(-1)),dummy)
    return NativePlan(2*w,np.dtype("uint32"),False,(op,),"packed-selected-tensor",output_n=2*k,tensor_request=(depth,tuple(map(int,ks))))

def unpack_result(words):
    if words.dtype!=np.uint32 or words.ndim!=1 or len(words)%2:raise ValueError("signed pair word layout")
    return words.view(np.int32).reshape(-1,2)

def emulate_packed(plan,x):
    if x.dtype!=np.uint32 or x.shape!=(plan.n,):raise ValueError("invalid packed input")
    op,=plan.ops;w,n,k,_=op.params
    masks=op.table.reshape(k,w,2);x=x.reshape(w,2)
    out=[]
    def signed(s,p,m):
        a=s&m
        return 2*(a&p).bit_count()-a.bit_count()
    for row in masks:
        c=[0,0,0]
        for i,((s,p),(m0,m1)) in enumerate(zip(x,row)):
            valid=(1<<min(32,n-32*i))-1
            s=int(s)&valid;p=int(p)&s;m0=int(m0);m1=int(m1)
            c[0]+=signed(s,p,m0);c[1]+=signed(s,p,m1);c[2]+=signed(s,p,valid&~(m0|m1))
        out.extend((c[0]-c[2],c[1]-c[2]))
    return np.asarray(out,dtype=np.int32).view(np.uint32)
