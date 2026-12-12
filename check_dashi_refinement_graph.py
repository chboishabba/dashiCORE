"""Actual production refinement constructors; host-only cross-stage controls."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from gpu_dashi_refinement_plan import refinement_plan
from gpu_dashi_refinement_layout import validate_refinement_graph,validate_refinement_bindings
from gpu_dashi_fibre_mask import common_fibre
from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient
from gpu_dashi_fourier_plan import NativePlan,Op,readonly

def main():
    good=bad=0
    def reject(fn,*args):
        nonlocal bad
        try:fn(*args)
        except ValueError:bad+=1;return
        raise AssertionError("inconsistent refinement accepted")
    cases=[]
    for depth in (2,3,4,6,8,10):
        old=common_fibre(depth,[1])
        new=common_fibre(depth,[1,3])
        cases.append((old,new,0))
        cases.append((common_fibre(depth,[0]),new,0))
    for n in (8,64,512):
        cases.append((cyclic_quotient(n,[n//2]),cyclic_quotient(n,[1]),998244353))
    cases.append((ramified_quotient([(0,0)]),ramified_quotient([(0,3),(27,2)]),483729409))
    for old,new,modulus in cases:
        for chunk in (64,256,4096):
            p=refinement_plan(old,new,modulus,chunk)
            fw,pw,tw=validate_refinement_graph(p);good+=1
            fine=SimpleNamespace(p=NativePlan(fw,np.dtype("uint32"),False,(),"fine-source"))
            def coarse(words):
                op=Op("fibre_edit_both",words,(words,1,modulus,fw),readonly(np.zeros(1,dtype=np.uint32)))
                return SimpleNamespace(p=NativePlan(words+6,np.dtype("uint32"),False,(op,),"resident-fibre-edit",output_n=words),
                                       _device_bindings={(0,1):(fine,0,4*fw)})
            parent,target=coarse(pw),coarse(tw)
            bindings={(0,0):(fine,0,4*fw),(1,1):(target,0,4*tw),(1,3):(parent,0,4*pw)}
            validate_refinement_bindings(p,bindings);good+=1
            a,b=p.ops;table=a.table.copy()
            table[-2:]=table[-2:][::-1]
            reject(validate_refinement_graph,replace(p,ops=(replace(a,table=readonly(table)),b)))
            Q=b.params[0];table=b.table.copy();ix=np.flatnonzero(table[Q:2*Q]!=0xffffffff)+Q
            table[ix[:2]]=table[ix[:2][::-1]]
            reject(validate_refinement_graph,replace(p,ops=(a,replace(b,table=readonly(table)))))
            reject(validate_refinement_graph,replace(p,ops=(a,replace(b,params=(Q,b.params[1]+1,*b.params[2:])))))
            wrong=dict(bindings);wrong[1,3]=(parent,0,4*pw+4)
            reject(validate_refinement_bindings,p,wrong)
            wrong=dict(bindings);wrong[1,3]=(target,0,4*pw)
            reject(validate_refinement_bindings,p,wrong)
            parent._device_bindings={(0,1):(SimpleNamespace(p=fine.p),0,4*fw)}
            reject(validate_refinement_bindings,p,bindings)
    print(dict(positive=good,refusals=bad))
if __name__=="__main__":main()
