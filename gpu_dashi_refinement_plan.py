"""Pure checked refinement metadata, independent of Vulkan runtime."""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_fibre_cache import parent_map
from gpu_dashi_fibre_mask import rank
from gpu_dashi_swar_pipeline import signed_digits
from gpu_dashi_rank20 import decode_table
from gpu_dashi_extension_fibre import quotient_address,relative_address

def _table(x):return readonly(np.array(x,dtype=np.uint32))
def child_layout(mapping,parents):
    children=[[] for _ in range(parents)]
    for y,p in enumerate(mapping):
        if not 0<=int(p)<parents:raise ValueError("invalid parent chart")
        children[int(p)].append(y)
    if any(not v for v in children) or len({len(v) for v in children})!=1:raise ValueError("nonuniform nested quotient")
    omitted=np.zeros(len(mapping),dtype=np.uint32)
    offsets=[0];siblings=[]
    for ys in children:
        omitted[ys[-1]]=1;siblings.extend(ys);offsets.append(len(siblings))
    active=[y for y in range(len(mapping)) if not omitted[y]]
    slots=[0xffffffff]*len(mapping)
    for i,y in enumerate(active):slots[y]=i
    # Per-child parent and packed partial slot, then CSR of quotient children only.
    return active, [int(v) for v in mapping]+slots+offsets+siblings

def refinement_plan(old,new,p,chunk=256):
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded refinement chunk")
    if new.q<=old.q or new.q%old.q:raise ValueError("strict nested quotient")
    lanes=1 if p else 9
    if p:
        mapping=[quotient_address(old,relative_address(new,y,0)) for y in range(new.q)]
        S=new.s
        layout=[p,chunk,int(new.kind=="cyclic"),S]
        if new.kind!="cyclic":layout.extend(new.lattice)
        # fixed 7 words before omission flags
        layout.extend([0]*(7-len(layout)))
        kind="refine_field_project";lut=None
    else:
        mapping=parent_map(old,new);S=new.size
        layout=[len(new.pivots),len(new.free),0,0,chunk]
        layout.extend(3**i for i in new.free)
        for j,row in zip(new.pivots,new.rows):layout.extend((3**j,*signed_digits(rank(row[i] for i in new.free))))
        kind="refine_tensor_project";lut=decode_table()
    Q=new.q;parts=(S+chunk-1)//chunk
    active,finish=child_layout(mapping,old.q)
    layout.extend(active)
    a=Op(kind,len(active)*parts*lanes,(len(active),Q,S,parts),_table(layout),lut)
    b=Op("refine_finish",Q*lanes,(Q,parts,lanes,p),_table(finish))
    # input descriptor is borrowed; local scratch only stores partial sums.
    return NativePlan(1,np.dtype("uint32"),False,(a,b),"device-refine",output_n=Q*lanes)
