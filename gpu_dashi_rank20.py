"""Fixed-width optimal 5-trit byte / 20-trit uint32 transport.

Original owner: DASHI.Codec.TriadicPAdicCodec, Pack5Contract and
Docs/TriadicPAdicCodecFormalisation.md section 3. Each byte uses the
original little-endian base3 rank (0..242), not the 27-state dense ABI
or the 15-bit locality codec. Four byte-local ranks per uint32.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N

def pack_rank20(trits):
    a=np.asarray(trits)
    if a.ndim!=1 or not len(a) or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):
        raise ValueError("nonempty balanced ternary vector required")
    # Tail is neutral trit zero (rank digit 1).
    v=np.ones(20*((len(a)+19)//20),dtype=np.uint32)
    v[:len(a)]=a.astype(np.int32)+1
    byte=(v.reshape(-1,5)*np.array([1,3,9,27,81],dtype=np.uint32)).sum(axis=1,dtype=np.uint32)
    return np.bitwise_or.reduce(byte.reshape(-1,4)<<np.array([0,8,16,24],dtype=np.uint32),axis=1)

def validate_rank20(words):
    if words.dtype!=np.uint32 or words.ndim!=1:
        raise ValueError("rank20 uint32 layout required")
    for shift in (0,8,16,24):
        if np.any(((words>>np.uint32(shift))&np.uint32(255))>242):
            raise ValueError("unused five-trit byte rank")

def unpack_rank20(words,n):
    validate_rank20(words)
    if not isinstance(n,int) or n<1 or len(words)!=(n+19)//20:
        raise ValueError("rank20 length mismatch")
    b=((words[:,None]>>np.array([0,8,16,24],dtype=np.uint32))&255).reshape(-1,1)
    return ((b//np.array([1,3,9,27,81],dtype=np.uint32))%3).astype(np.int8).reshape(-1)[:n]-1

def decode_table():
    # Each entry: 5 support bits, then 5 positive bits.
    # 243..255 refused at host boundary, not semantic trits.
    a=np.arange(243,dtype=np.uint32)[:,None]
    digits=a//np.array([1,3,9,27,81],dtype=np.uint32)%3
    bits=1<<np.arange(5,dtype=np.uint32)
    s=((digits!=1)*bits).sum(axis=1,dtype=np.uint32)
    p=((digits==2)*bits).sum(axis=1,dtype=np.uint32)
    return readonly(s|(p<<5))

def compile_rank20_tensor(depth,indices,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 0<=depth<=12:
        raise ValueError("admitted tensor depth")
    n=3**depth;ks=tuple(indices)
    if not ks or len(set(ks))!=len(ks) or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks):
        raise ValueError("distinct original tensor frequencies")
    w=(n+19)//20;k=len(ks)
    if k>65535:raise ValueError("rank20 dispatch bound; split consumer")
    if max(w,2*k)>2*MAX_N:raise ValueError("carrier limit")
    if 12*max(w,2*k)+2*(4*w*k+243*4)>workspace_limit:
        raise ValueError("rank20 workspace limit")
    positions=np.arange(n,dtype=np.uint32)
    phases=np.empty((k,w),dtype=np.uint32)
    for row,f in enumerate(ks):
        q=int(f);phase=np.zeros(n,dtype=np.uint32);stride=1
        while q:
            phase=(phase+(q%3)*(positions//stride%3))%3
            stride*=3;q//=3
        # Phase 0/1/2 encoded by same rank with trit -1/0/+1.
        phases[row]=pack_rank20(phase.astype(np.int8)-1)
    op=Op("rank20_eisenstein",2*k,(w,n,k,0),readonly(phases.reshape(-1)),decode_table())
    return NativePlan(w,np.dtype("uint32"),False,(op,),"rank20-selected-tensor",output_n=2*k,tensor_request=(depth,tuple(map(int,ks))))

def emulate_rank20(plan,x):
    validate_rank20(x)
    op,=plan.ops;w,n,k,_=op.params
    if x.shape!=(w,):raise ValueError("rank20 input size")
    a=unpack_rank20(x,n).astype(np.int64)
    out=[]
    for row in op.table.reshape(k,w):
        phase=unpack_rank20(row,n)+1
        c=[int(a[phase==j].sum()) for j in range(3)]
        out.extend([c[0]-c[2],c[1]-c[2]])
    return np.array(out,dtype=np.int32).view(np.uint32)
