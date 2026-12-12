"""Production cached-query/quotient graph constructors; no GPU required."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_cached_query import (extents,partition,compile_cached_tensor,compile_cached_extension,
    validate_cache_owner,validate_cached_query,validate_refinement_geometry)
from gpu_dashi_fibre_mask import common_fibre
from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient
from gpu_dashi_refinement_plan import refinement_plan
from gpu_dashi_refinement_layout import validate_refinement_bindings,child_layout

def owner(g,p=0,fine=None):
    fw,cw=extents(g,p)
    if fine is None:fine=SimpleNamespace(p=NativePlan(fw,np.dtype("uint32"),False,(),"fine-source"))
    op=Op("fibre_edit_both",cw,(cw,4,p,fw),readonly(np.array([0],dtype=np.uint32)))
    plan=NativePlan(cw+18,np.dtype("uint32"),False,(op,),"resident-fibre-edit",output_n=cw,cache_geometry=g)
    out=SimpleNamespace(p=plan,_device_bindings={(0,1):(fine,0,4*fw)})
    validate_cache_owner(out.p,out._device_bindings)
    return out

def main():
    ok=bad=0
    def accept(fn,*args):
        nonlocal ok
        fn(*args);ok+=1
    def reject(fn,*args):
        nonlocal bad
        try:fn(*args)
        except ValueError:bad+=1;return
        raise AssertionError("invalid cached correspondence admitted")
    for d in range(2,11):
        for j in range(d):
            f=common_fibre(d,[3**j]);o=owner(f)
            ks=(9*3**j+1,0,9*2*3**j+2,1,1)
            p=compile_cached_tensor(f,ks);b={(0,0):(o,0,4*p.n)}
            accept(validate_cached_query,p,b)
            accept(validate_cached_query,compile_cached_tensor(f,ks[::-1]),b)
            reject(validate_cached_query,replace(p,cache_indices=ks[::-1]),b)
            reject(validate_cached_query,replace(p,cache_indices=None),b)
            reject(validate_cached_query,p,{(0,0):(o,1,4*p.n)})
            reject(validate_cached_query,p,{(0,0):(o,0,4*p.n+4)})
            other=owner(common_fibre(d,[3**((j+1)%d)]))
            reject(validate_cached_query,p,{(0,0):(other,0,4*p.n)})
            a=p.ops[0];t=a.table.copy();t[:4]=t[4:8]
            reject(validate_cached_query,replace(p,ops=(replace(a,table=readonly(t)),)),b)
            reject(compile_cached_tensor,f,[9*3**((j+1)%d)])
            reject(validate_cached_query,replace(p,output_n=p.result_n+2),b)
    for n in (8,16,32,64,128,256):
        for q in (2,4,8):
            a=cyclic_quotient(n,(n//q,));b=cyclic_quotient(n,(2*n//q%n,n//q))
            o=owner(a,998244353);p=compile_cached_extension(b,998244353)
            bind={(0,0):(o,0,4*p.n)}
            accept(validate_cached_query,p,bind)
            assert partition(a,998244353)==partition(b,998244353)
            reject(validate_cached_query,p,{(0,0):(owner(a,1004535809),0,4*p.n)})
            reject(validate_cached_query,replace(p,cache_indices=b.chars[::-1]),bind)
    for q in (3,9,27,81):
        a=ramified_quotient(((0,243//q),));b=ramified_quotient(((81//q,0),))
        p=compile_cached_extension(a,483729409)
        assert a.q==b.q
        accept(validate_cached_query,p,{(0,0):(owner(a,483729409),0,4*p.n)})
        reject(validate_cached_query,p,{(0,0):(owner(b,483729409),0,4*p.n)})
    cases=[(common_fibre(3,[1]),common_fibre(3,[1,3]),0),
           (cyclic_quotient(64,(16,)),cyclic_quotient(64,(1,)),998244353),
           (ramified_quotient(((0,81),)),ramified_quotient(((0,81),(27,0))),483729409)]
    for old,new,mod in cases:
        o=owner(old,mod);fine=o._device_bindings[0,1][0];t=owner(new,mod,fine)
        p=refinement_plan(old,new,mod)
        bind={(0,0):(fine,0,4*fine.p.n),(1,1):(t,0,4*t.p.result_n),(1,3):(o,0,4*o.p.result_n)}
        accept(validate_refinement_bindings,p,bind);accept(validate_refinement_geometry,p,bind)
        # Permute parent labels, retaining a completely valid compact layout.
        a,b=p.ops;Q=b.params[0];parents=old.q
        mapping=[(int(v)+1)%parents for v in b.table[:Q]]
        active,finish=child_layout(mapping,parents)
        arr=a.table.copy();arr[-len(active):]=active
        wrong=replace(p,ops=(replace(a,table=readonly(arr)),replace(b,table=readonly(np.array(finish,dtype=np.uint32)))))
        accept(validate_refinement_bindings,wrong,bind)
        reject(validate_refinement_geometry,wrong,bind)
    print(dict(positive=ok,refusals=bad,physical_execution=False))

if __name__=="__main__":main()
