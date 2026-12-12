"""Pure checked refinement metadata, independent of Vulkan runtime."""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_fibre_cache import parent_map
from gpu_dashi_fibre_mask import rank,validate_fibre
from gpu_dashi_swar_pipeline import signed_digits
from gpu_dashi_rank20 import decode_table
from gpu_dashi_extension_fibre import quotient_address,relative_address,validate_quotient
from gpu_dashi_ntt import check_field

def _table(x):return readonly(np.array(x,dtype=np.uint32))
from gpu_dashi_refinement_layout import child_layout,validate_refinement_graph

def refinement_plan(old,new,p,chunk=256):
    from gpu_dashi_fourier_word_admission import extension_receipt
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded refinement chunk")
    if p:
        check_field(p);validate_quotient(old);validate_quotient(new)
        if (p-1)%old.order or (p-1)%new.order:raise ValueError("refinement field roots")
    else:
        validate_fibre(old);validate_fibre(new)
    if new.q<=old.q or new.q%old.q:raise ValueError("strict nested quotient")
    lanes=1 if p else 9
    if p:
        if old.kind!=new.kind or old.size!=new.size:raise ValueError("different extension carrier")
        if old.kind=="ramified":
            from gpu_dashi_smith_kernel import contains_lattice
            if not contains_lattice(old.lattice,new.lattice):raise ValueError("non-nested Smith kernel")
        elif old.kind!="cyclic":raise ValueError("unknown extension carrier")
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
    if kind=="refine_field_project":extension_receipt(Q,S,parts,chunk,new.order)
    active,finish=child_layout(mapping,old.q)
    if len(active)*parts>65535:raise ValueError("refinement dispatch bound")
    layout.extend(active)
    a=Op(kind,len(active)*parts*lanes,(len(active),Q,S,parts),_table(layout),lut)
    b=Op("refine_finish",Q*lanes,(Q,parts,lanes,p),_table(finish))
    # input descriptor is borrowed; local scratch only stores partial sums.
    plan=NativePlan(1,np.dtype("uint32"),False,(a,b),"device-refine",output_n=Q*lanes)
    validate_refinement_graph(plan)
    return plan
