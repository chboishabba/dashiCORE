"""Actual retained cache owner, ordered query and spectral update admission.
No physical device is created. All prefix retirement is host simulation.
"""
import json
from collections import Counter
from types import SimpleNamespace as S
import numpy as np
from check_dashi_constructor_admission import admit_plan
from gpu_dashi_fourier_plan import NativePlan
from gpu_dashi_fibre_mask import common_fibre
from gpu_dashi_extension_fibre import cyclic_quotient
from gpu_dashi_ntt import FIELDS
from gpu_dashi_spectral_delta import compile_delta
from gpu_dashi_resident_successor import compile_successor
from gpu_dashi_cached_query import (extents,compile_cache_owner,compile_cached_tensor,
    compile_cached_extension,validate_cache_owner,validate_cached_query)
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_descriptor_admission import admit
from gpu_dashi_metadata_admission import check_metadata
from gpu_dashi_prefix_receipts import Prefix,PrefixTransaction,shader_effects
from gpu_dashi_resident_generation import ResidentGeneration

def queries():
    for d in range(11):
        for r in range(min(3,d)+1):
            f=common_fibre(d,[3**i for i in range(r)] or [0])
            ks=(0,1,8) if r==0 else (0,1,8,9)
            yield f,0,compile_cached_tensor(f,ks)
    for p in FIELDS:
        for n in (64,512,4096):
            for chars in ([0],[0,n//8],[0,n//2,n//4]):
                q=cyclic_quotient(n,chars)
                if (p-1)%q.order:continue
                yield q,p,compile_cached_extension(q,p)

def check(geometry,field,query,capacity):
    f,c=extents(geometry,field)
    fp=NativePlan(f,np.dtype("uint32"),False,(),"fine-source")
    fo=S(p=fp)
    cp=compile_cache_owner(geometry,field,capacity)
    co=S(p=cp,_device_bindings={(0,1):(fo,0,4*f)})
    assert validate_cache_owner(cp,co._device_bindings)==field
    validate_cached_query(query,{(0,0):(co,0,4*c)})
    routes=((0,1,-1),)
    receipts,_=check_flow(cp.ops,routes,{0:cp.n},0,c,1,True,{(0,1):("fine",f)})
    assert check_metadata(cp.ops[0],set())
    assert admit(cp.ops[0].kind,[("coarse",4*cp.n),("fine",4*f),("table",4),("phase",4)],dict(receipts[0][1]),1<<32)
    gen=ResidentGeneration()
    fine,coarse,out=[Prefix(gen,gen.admit(),n) for n in (f,cp.n,query.result_n)]
    PrefixTransaction(gen,[(fine,"replace",0,f),(coarse,"replace",0,c)]).commit()
    effects=shader_effects(cp.ops,routes,receipts,[coarse,fine],{(0,1):fine})
    try:PrefixTransaction(gen,effects)
    except RuntimeError:pass
    else:raise AssertionError("missing edit tail")
    PrefixTransaction(gen,[(coarse,"extend",c,cp.n)]+list(effects)).commit()
    receipts,_=check_flow(query.ops,routes,{},1,query.result_n,1,True,{(0,0):("coarse",c)})
    effects=shader_effects(query.ops,routes,receipts,[coarse,out],{(0,0):coarse})
    tx=PrefixTransaction(gen,effects);assert out.words==0;tx.commit();assert out.words==query.result_n
    assert coarse.version==fine.version==2
    try:validate_cached_query(query,{(0,0):(co,0,4*c-4)})
    except ValueError:pass
    else:raise AssertionError("bad query range")
    for x in (fine,coarse,out):gen.release(x.owner)
    gen.seal()

def main():
    counts=Counter()
    for d in range(1,13):
        n=3**d;ks=tuple(sorted({0,n//2,n-1}))
        for cap in (0,1,min(n,65),n):
            for fn in (compile_delta,compile_successor) if d>=2 else (compile_delta,):
                p=fn(d,ks,cap);a,b,missing=admit_plan(p);assert a==b==1 and not missing
                counts[p.algorithm]+=1
    graphs=Counter()
    for geometry,field,p in queries():
        a,b,missing=admit_plan(p);assert a==b==1 and not missing
        counts[p.algorithm]+=1
        for capacity in (1,256):
            check(geometry,field,p,capacity);graphs[p.algorithm]+=1
    print(json.dumps(dict(status="PASS_ADMISSION_ONLY",plans=sum(counts.values()),
        plan_stages=sum(counts.values()),graphs=sum(graphs.values()),graph_stages=2*sum(graphs.values()),
        graph_refusals=2*sum(graphs.values()),counts=dict(counts),graph_counts=dict(graphs),
        physical_execution=False)),flush=True)
if __name__=="__main__":main()
