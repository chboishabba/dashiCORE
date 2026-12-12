"""Optimal-width nine-trit numeric rank, batched original cyclic product.

Only balanced trit amplitudes. No identification with 15-bit locality codec.
Fixed kernel support/sign masks use literal cyclic index (k-j) mod 9.
One invocation owns nine original outputs, output layout [frequency, batch].
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N
from gpu_dashi_rank20 import decode_table

def pack_c9_rank(x):
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=9 or not len(a) or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):
        raise ValueError("batch of nine balanced trits required")
    ranks=((a.astype(np.int32)+1)*np.array([3**j for j in range(9)],dtype=np.int32)).sum(axis=1,dtype=np.uint32)
    out=np.zeros(2*((len(ranks)+1)//2),dtype=np.uint32);out[:len(ranks)]=ranks
    return out[::2]|(out[1::2]<<np.uint32(15))

def validate_c9_rank(words,batch):
    if words.dtype!=np.uint32 or words.shape!=((batch+1)//2,):raise ValueError("C9 rank pair layout")
    if np.any(words>>np.uint32(30)) or np.any((words&32767)>=19683) or np.any(((words>>15)&32767)>=19683):
        raise ValueError("unused C9 rank or reserved bits")
    if batch%2 and int(words[-1])>>15:raise ValueError("noncanonical tail rank")

def unpack_c9_rank(words,batch):
    validate_c9_rank(words,batch)
    i=np.arange(batch,dtype=np.uint32)
    return (words[i//2]>>((i&1)*15))&32767

def compile_c9_rank(kernel,batch,workspace_limit=256<<20):
    a=np.asarray(kernel)
    if a.shape!=(9,) or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):
        raise ValueError("nine balanced kernel trits required")
    if not isinstance(batch,int) or not 1<=batch<=MAX_N//9:
        raise ValueError("batch capacity")
    masks=[]
    for k in range(9):
        support=positive=0
        for j in range(9):
            t=int(a[(k-j)%9])
            if t:support|=1<<j
            if t==1:positive|=1<<j
        masks.extend((support,positive))
    op=Op("c9_rank",9*batch,(batch,0,0,0),decode_table(),readonly(np.array(masks,dtype=np.uint32)))
    p=NativePlan((batch+1)//2,np.dtype("uint32"),False,(op,),"c9-rank15-batch",output_n=9*batch)
    if 3*p.capacity*4+2*p.metadata_bytes>workspace_limit:raise ValueError("batch workspace budget")
    return p

def unpack_c9_result(words,batch):
    if words.dtype!=np.uint32 or words.shape!=(9*batch,):raise ValueError("C9 output layout")
    return words.view(np.int32).reshape(9,batch).T

def emulate_c9_rank(plan,x):
    op,=plan.ops
    ranks=unpack_c9_rank(x,op.params[0])
    a=((ranks[:,None]//np.array([3**j for j in range(9)],dtype=np.uint32))%3).astype(np.int32)-1
    out=[]
    for s,p in op.phase.reshape(9,2):
        b=np.array([0 if not (int(s)>>j&1) else (1 if int(p)>>j&1 else -1) for j in range(9)],dtype=np.int32)
        out.append(a@b)
    return np.asarray(out,dtype=np.int32).reshape(-1).view(np.uint32)

def compile_c9_bounded(kernel,batch,workspace_limit=256<<20):
    """Same literal C9 outputs, independent base19 chunks of 5 and 4.
    Each coefficient in [-9,9]; 39 logical chunk bits, 2 u32 physical.
    """
    from dataclasses import replace
    p=compile_c9_rank(kernel,batch,workspace_limit)
    op=replace(p.ops[0],kind="c9_rank_bounded",n=2*batch)
    return replace(p,ops=(op,),algorithm="c9-rank-bounded",output_n=2*batch)

def unpack_bounded_result(words,batch):
    if words.dtype!=np.uint32 or words.shape!=(2*batch,):raise ValueError("bounded output layout")
    if np.any(words[:batch]>=19**5) or np.any(words[batch:]>=19**4):raise ValueError("unused output rank")
    return np.concatenate([(words[:batch,None]//np.array([19**j for j in range(5)],dtype=np.uint32)%19),
                           (words[batch:,None]//np.array([19**j for j in range(4)],dtype=np.uint32)%19)],axis=1).astype(np.int32)-9
