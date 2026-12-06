"""Bind cached spectral consumers to their original quotient partition.
Pure plan construction/admission; no Vulkan or amplitude fallback.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_fibre_mask import validate_fibre
from gpu_dashi_extension_fibre import validate_quotient,extension_consumer
from gpu_dashi_swar_pipeline import low_masks,signed_digits
from gpu_dashi_rank20 import decode_table

def need(ok,msg):
    if not ok:raise ValueError(msg)

def partition(geometry,modulus):
    # Extension requests may change while the quotient partition stays fixed.
    # Do not key retained amplitude ownership on the list of requested chars.
    if modulus:
        q=validate_quotient(geometry)
        return (q.kind,q.size,q.q,q.lattice,modulus)
    f=validate_fibre(geometry)
    return ("tensor",f.depth,f.rows,f.pivots,f.free,0)

def extents(geometry,modulus):
    partition(geometry,modulus)
    if modulus:return geometry.size,geometry.q
    return (3**geometry.depth+1)//2,9*geometry.q

def compile_cache_owner(geometry,modulus,capacity):
    """Original retained coarse edit allocation, before Vulkan construction."""
    need(type(capacity) is int and 1<=capacity<=65535,"edit capacity")
    fine_words,size=extents(geometry,modulus)
    if modulus:
        from gpu_dashi_ntt import check_field
        check_field(modulus)
    op=Op("fibre_edit_both",size,(size,capacity,modulus,fine_words),
          readonly(np.array([0],dtype=np.uint32)))
    return NativePlan(size+2+4*capacity,np.dtype("uint32"),False,(op,),
                      "resident-fibre-edit",output_n=size,cache_geometry=geometry)

def compile_cached_tensor(f,indices):
    validate_fibre(f)
    ks=tuple(indices)
    need(0<len(ks)<=65535 and all(isinstance(k,(int,np.integer)) and 0<=k<9*3**f.depth for k in ks),"cached tensor request")
    ks=tuple(map(int,ks))
    rows=[v for k in ks for v in (*low_masks(k%9),*signed_digits(f.coefficients(k//9)))]
    op=Op("fibre_cached_consume",2*len(ks),(f.q,len(ks),0,0),
          readonly(np.array(rows,dtype=np.uint32)),decode_table())
    return NativePlan(9*f.q,np.dtype("uint32"),False,(op,),"cached-fibre-query",
                      output_n=2*len(ks),cache_geometry=f,cache_indices=ks)

def compile_cached_extension(q,p):
    validate_quotient(q)
    return NativePlan(q.q,np.dtype("uint32"),False,(extension_consumer(q,p),),
                      "cached-extension-query",p,len(q.chars),cache_geometry=q,cache_indices=q.chars)

def same_plan_stages(plan,want):
    need((plan.algorithm,plan.n,plan.dtype,plan.inverse,plan.modulus,plan.result_n)==
         (want.algorithm,want.n,want.dtype,want.inverse,want.modulus,want.result_n),
         "cached/refinement plan contract")
    need(len(plan.ops)==len(want.ops),"cached/refinement stage count")
    for a,b in zip(plan.ops,want.ops):
        need((a.kind,a.n,a.params)==(b.kind,b.n,b.params),"cached/refinement stage chart")
        need(np.array_equal(a.table,b.table) and np.array_equal(a.phase,b.phase),
             "cached/refinement original metadata mismatch")

def validate_cache_owner(plan,bindings):
    need(plan.algorithm=="resident-fibre-edit" and plan.cache_geometry is not None and
         plan.cache_indices is None and plan.dtype==np.dtype("uint32") and not plan.inverse and
         plan.modulus is None and len(plan.ops)==1,"cache owner plan")
    a=plan.ops[0]
    need(a.kind=="fibre_edit_both" and len(a.params)==4,"cache edit stage")
    size,capacity,p,source_words=a.params
    fine_words,coarse_words=extents(plan.cache_geometry,p)
    need(size==a.n==plan.result_n==coarse_words and source_words==fine_words and
         1<=capacity<=65535 and plan.n==size+2+4*capacity,"cache owner extents")
    need(set(bindings)=={(0,1)},"cache original fine binding")
    fine,i,nbytes=bindings[0,1]
    need(i==0 and nbytes==4*fine_words and fine.p.algorithm=="fine-source" and
         not fine.p.ops and fine.p.n==fine_words and fine.p.result_n==fine_words and
         fine.p.dtype==np.dtype("uint32"),"cache original fine extent")
    return p

def validate_cached_query(plan,bindings):
    need(plan.cache_geometry is not None and isinstance(plan.cache_indices,tuple),"cached request receipt")
    if plan.algorithm=="cached-fibre-query":
        want=compile_cached_tensor(plan.cache_geometry,plan.cache_indices);p=0
    elif plan.algorithm=="cached-extension-query":
        p=plan.modulus
        need(isinstance(p,int) and p>0,"cached field modulus")
        want=compile_cached_extension(plan.cache_geometry,p)
        need(plan.cache_indices==want.cache_indices,"cached extension request order")
    else:raise ValueError("unknown cached consumer")
    same_plan_stages(plan,want)
    need(set(bindings)=={(0,0)},"cached query binding")
    owner,i,nbytes=bindings[0,0]
    need(i==0 and nbytes==4*plan.n,"cached query buffer extent")
    op=validate_cache_owner(owner.p,owner._device_bindings)
    need(op==p and partition(owner.p.cache_geometry,op)==partition(plan.cache_geometry,p) and
         owner.p.result_n==plan.n,"cached query original partition mismatch")

def validate_refinement_geometry(plan,bindings):
    # Layout/owner roles already checked by validate_refinement_bindings.
    from gpu_dashi_refinement_plan import refinement_plan
    parent=bindings[1,3][0];target=bindings[1,1][0]
    p=validate_cache_owner(parent.p,parent._device_bindings)
    need(p==validate_cache_owner(target.p,target._device_bindings),"refinement modulus mismatch")
    chunk=int(plan.ops[0].table[1 if p else 4])
    want=refinement_plan(parent.p.cache_geometry,target.p.cache_geometry,p,chunk)
    same_plan_stages(plan,want)
