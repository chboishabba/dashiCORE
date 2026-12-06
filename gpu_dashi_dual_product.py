"""Two original Paper9 prime lanes, native CRT coefficient outputs.

Four forward lanes and two inverse lanes on common resident executor.
Original grouped carry ABI is transported, not a new carry-scan owner.
Signed bounded products and nonnegative radix-2^16 limb products separate.
"""
from dataclasses import replace
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,readonly,dispatch_groups
from gpu_dashi_ntt import compile_ntt
from gpu_dashi_fourier_word_admission import tiled_receipt

P0,P1=998244353,1004535809
def _words(v):return [v&0xffffffff,v>>32]

def compile_dual(a,b,U,V,schedule,workspace_limit=256<<20,*,limb=False):
    if any(not isinstance(t,int) for t in (a,b,U,V)) or a<1 or b<1 or a+b==2 or not 0<=U<P0 or not 0<=V<P0:
        raise ValueError("signed operand bounds")
    if limb and (a%2 or b%2 or U>65535 or V>65535):raise ValueError("radix16 limb shape")
    length=a+b-1;M=1<<(length-1).bit_length();H=min(a,b)*U*V
    if M>MAX_N or 2*H>=P0*P1:raise ValueError("dual range/capacity")
    ops=[]
    for inverse in (False,True):
        x=compile_ntt(M,P0,inverse,schedule,workspace_limit)
        y=compile_ntt(M,P1,inverse,schedule,workspace_limit)
        if len(x.ops)!=len(y.ops) or any(u.params!=v.params for u,v in zip(x.ops,y.ops)):
            raise ValueError("common original stage shape required")
        if not np.array_equal(x.ops[0].phase[4:],y.ops[0].phase[4:]):raise ValueError("common gather required")
        meta=readonly(np.concatenate((x.ops[0].phase[:4],y.ops[0].phase[:4],
              x.ops[0].phase[4:],np.array([a,b,U,V],dtype=np.uint32))))
        roots=readonly(np.concatenate((x.ops[0].table,y.ops[0].table)))
        for op in x.ops:
            n,m,r,f=op.params
            f=(f|65536) if inverse else (f&~512)
            tiled_receipt(n,m,r,f,2 if inverse else 4)
            ops.append(Op("ntt_dual",(2 if inverse else 4)*M,(n,m,r,f),roots,meta))
    R=1<<32;ni=-pow(P1,-1,R)%R;inv=pow(P0,-1,P1)*(R%P1)%P1
    crt=readonly(np.array([ni,inv]+_words(P0*P1)+_words(P0*P1//2),dtype=np.uint32))
    out=2*M if limb else 4*M
    ops.append(Op("dual_crt_group" if limb else "dual_crt_signed",out,
                  (M,length,*_words(H)),crt))
    p=NativePlan(a+b,np.dtype("uint32"),False,tuple(ops),
                 "dual-limb-product" if limb else "dual-signed-product",output_n=out)
    if 3*p.capacity*4+2*p.metadata_bytes>workspace_limit or any(dispatch_groups(op)>65535 for op in p.ops):
        raise ValueError("dual workspace/dispatch")
    return p

def validate_dual_input(plan,x):
    M=plan.ops[0].params[0];meta=plan.ops[0].phase
    a,b,U,V=map(int,meta[8+M:12+M])
    if x.dtype!=np.uint32 or x.shape!=(a+b,):raise ValueError("dual input layout")
    v=x.view(np.int32).astype(np.int64)
    if plan.algorithm in ("dual-limb-product","dual-limb-integer") and np.any(v<0):raise ValueError("nonnegative limb coefficient")
    if np.any(np.abs(v[:a])>U) or np.any(np.abs(v[a:])>V):raise ValueError("operand bound")

def pack_dual(plan,a,b):
    arr=[]
    for x in (a,b):
        x=np.asarray(x)
        if x.ndim!=1 or not np.issubdtype(x.dtype,np.integer) or np.any(x<-P0+1) or np.any(x>P0-1):
            raise ValueError("signed coefficient range")
        arr.append(x.astype(np.int32))
    out=np.concatenate(arr).view(np.uint32);validate_dual_input(plan,out);return out

def unpack_signed(plan,words):
    M,length,_,_=plan.ops[-1].params
    if plan.algorithm!="dual-signed-product" or words.dtype!=np.uint32 or words.shape!=(4*M,):
        raise ValueError("signed CRT output layout")
    a=words.reshape(-1,4)
    if np.any(a[:,2:]!=0):raise ValueError("device CRT refusal")
    return [int(l)+(int(h)<<32)-(1<<64 if int(h)>>31 else 0) for l,h in a[:length,:2]]

def grouped_records(plan,words):
    """Original Paper9 limb_carry_init input ABI: lo,hi,top,refused."""
    M=plan.ops[-1].params[0]
    if plan.algorithm!="dual-limb-product" or words.dtype!=np.uint32 or words.shape!=(2*M,):
        raise ValueError("grouped CRT output layout")
    a=words.reshape(-1,4)
    if np.any(a[:,3]):raise ValueError("device CRT refusal")
    return a
