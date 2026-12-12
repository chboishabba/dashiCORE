"""Resident original Paper9 dual-prime NTT -> grouped carry -> uint32 integer.

No intermediate coefficient readback, no host carry, no new prime.
The original ordered transition scan is transported with a refusal bit.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,dispatch_groups
from gpu_dashi_dual_product import compile_dual,validate_dual_input
from gpu_dashi_carry_status import BAD,MASK

def carry_routes(plan):
    """Explicit local buffer graph: two original amplitude owners and two
    compact summary buffers. Metadata binding2 is replaced only on block
    write / final block-prefix consumer. No external owners involved.
    """
    routes=[];current=0;prefix=None;summary=None;scratch=()
    for op in plan.ops:
        if op.kind=="carry_block_status":
            if prefix is not None:raise ValueError("duplicate carry block")
            blocks=(op.params[0]+255)//256
            scratch=(4*blocks,4*blocks);prefix=1-current;summary=2
            routes.append((current,prefix,2))
        elif op.kind=="carry_summary_status":
            if summary is None:raise ValueError("missing block summary")
            dst=5-summary;routes.append((summary,dst,-1));summary=dst
        elif op.kind=="carry_emit_blocks_status":
            if prefix is None or summary is None:raise ValueError("missing carry prefix")
            current=1-prefix;routes.append((prefix,current,summary))
        else:
            if prefix is not None:raise ValueError("unexpected post-block operation")
            dst=1-current;routes.append((current,dst,-1));current=dst
    return tuple(routes),scratch,current

def compile_limb_integer(a,b,schedule,workspace_limit=256<<20,*,hierarchical=True):
    if any(not isinstance(v,int) or v<1 for v in (a,b)):raise ValueError("positive word lengths")
    q=compile_dual(2*a,2*b,65535,65535,schedule,workspace_limit,limb=True)
    M=q.ops[-1].params[0];groups=M//2;cols=groups+2
    dummy=readonly(np.array([0],dtype=np.uint32))
    ops=list(q.ops);ops.append(Op("carry_init_status",4*cols,(groups,0,0,0),dummy))
    if hierarchical:
        B=(cols+255)//256
        ops.append(Op("carry_block_status",4*cols,(cols,0,0,0),dummy))
        s=1
        while s<B:
            ops.append(Op("carry_summary_status",4*B,(B,s,0,0),dummy));s*=2
        ops.append(Op("carry_emit_blocks_status",cols+1,(cols,B,0,0),dummy))
    else:
        s=1
        while s<cols:
            ops.append(Op("carry_scan_status",4*cols,(cols,s,0,0),dummy));s*=2
        ops.append(Op("carry_emit_status",cols+1,(cols,0,0,0),dummy))
    p=NativePlan(q.n,q.dtype,False,tuple(ops),"dual-limb-integer",output_n=cols+1)
    _,scratch,_=carry_routes(p)
    if 12*p.capacity+4*sum(scratch)+2*p.metadata_bytes>workspace_limit or any(dispatch_groups(op)>65535 for op in p.ops):
        raise ValueError("integer product workspace/dispatch")
    return p

def lengths(plan):
    M=plan.ops[0].params[0];a,b=map(int,plan.ops[0].phase[8+M:10+M])
    return a//2,b//2

def pack_integer_words(plan,a,b):
    if plan.algorithm!="dual-limb-integer":raise ValueError("integer plan")
    out=[]
    for v,n in zip((a,b),lengths(plan)):
        x=np.asarray(v)
        if x.shape!=(n,) or not np.issubdtype(x.dtype,np.integer) or np.any(x<0) or np.any(x>MASK):
            raise ValueError("original uint32 word shape/range")
        x=x.astype(np.uint32);w=np.empty(2*n,dtype=np.uint32)
        w[::2]=x&65535;w[1::2]=x>>16;out.append(w)
    q=np.concatenate(out);validate_dual_input(plan,q);return q

def unpack_integer_words(plan,words):
    if plan.algorithm!="dual-limb-integer" or words.shape!=(plan.result_n,) or words.dtype!=np.uint32:
        raise ValueError("integer output layout")
    if int(words[-1])&BAD:raise ValueError("device CRT refusal")
    n=sum(lengths(plan))
    if np.any(words[n:]!=0):raise ValueError("nonzero high carry/padding")
    return words[:n].copy()
