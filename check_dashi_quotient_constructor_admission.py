"""Actual cyclic/Smith quotient and private refinement constructor acceptance.
No GPU commands; prefix commits simulate successful host retirement only.
"""
import argparse,json
from collections import Counter
from dataclasses import replace
import numpy as np
from check_dashi_constructor_admission import admit_plan,fixture_schedule
from gpu_dashi_fourier_plan import rust_schedule,readonly,dispatch_groups
from gpu_dashi_ntt import FIELDS
from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient,compile_extension
from gpu_dashi_quotient_spectral import compile_quotient_spectral
from gpu_dashi_fourier_plan import smooth
from gpu_dashi_fibre_mask import common_fibre
from gpu_dashi_refinement_plan import refinement_plan
from gpu_dashi_refinement_layout import validate_refinement_graph
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_metadata_admission import check_metadata
from gpu_dashi_descriptor_admission import admit
from gpu_dashi_prefix_receipts import Prefix,PrefixTransaction,shader_effects
from gpu_dashi_resident_generation import ResidentGeneration

def quotient_cases(schedule):
    for p in FIELDS:
        for n,ks in ((1,[0]),(8,[0,1,4]),(64,[0,8,16]),(512,[0,64,128]),
                     (4096,[0,16,128]),(4096,[0,2048]),(8192,[0])):
            q=cyclic_quotient(n,ks)
            if (p-1)%q.order:continue
            for chunk in (64,256,4096):
                yield compile_extension(q,p,chunk=chunk)
                for product in (False,True):
                    for mode in ("direct","dense") if q.q>1 and smooth(q.q) else ("direct",):
                        yield compile_quotient_spectral(q,p,schedule,product=product,mode=mode,chunk=chunk)[0]
        for ks in ([(0,0)],[(0,3)],[(27,2)],[(0,0),(0,3),(27,2)],[(1,0),(0,1)],[(9,9),(0,27)]):
            q=ramified_quotient(ks)
            if (p-1)%q.order:continue
            for chunk in (64,256,4096):
                yield compile_extension(q,p,chunk=chunk)
                for product in (False,True):
                    yield compile_quotient_spectral(q,p,schedule,product=product,mode="direct",chunk=chunk)[0]

def refinement_cases():
    for d in range(1,9):
        old=common_fibre(d,[0])
        for r in range(1,min(d,3)+1):
            new=common_fibre(d,[3**i for i in range(r)])
            for chunk in (64,256,4096):
                yield refinement_plan(old,new,0,chunk)
            old=new
    for p in FIELDS:
        for n in (64,512,4096):
            old=cyclic_quotient(n,[0])
            for q in (2,8,32):
                new=cyclic_quotient(n,[n//q])
                if (p-1)%new.order:continue
                for chunk in (64,256,4096):yield refinement_plan(old,new,p,chunk)
                old=new
        old=ramified_quotient([(0,0)])
        for chars in ([(0,3)],[(0,3),(27,2)],[(0,3),(27,2),(1,0)]):
            new=ramified_quotient(chars)
            if (p-1)%new.order:continue
            if new.q<=old.q:continue
            for chunk in (64,256,4096):yield refinement_plan(old,new,p,chunk)
            old=new

def admit_refinement(plan):
    f,p,t=validate_refinement_graph(plan)
    a,b=plan.ops
    routes=((0,1,-1),(1,0,-1))
    imports={(0,0):("fine",f),(1,1):("target",t),(1,3):("parent",p)}
    receipts,state=check_flow(plan.ops,routes,{},"target",t,1,True,imports)
    assert state["target"]==t
    seen=set()
    for op,(_,req) in zip(plan.ops,receipts):
        assert check_metadata(op,seen)
        assert 0<dispatch_groups(op)<=65535
    scratch=a.n
    for i,(op,(_,req)) in enumerate(zip(plan.ops,receipts)):
        infos=[("fine",4*f),("scratch",4*scratch),("table",op.table.nbytes),
               ("phase",op.phase.nbytes if op.phase is not None else op.table.nbytes)] if i==0 else [
               ("scratch",4*scratch),("target",4*t),("table",op.table.nbytes),("parent",4*p)]
        assert admit(op.kind,infos,dict(req),1<<32)
    gen=ResidentGeneration()
    fine,parent,target,temporary=[Prefix(gen,gen.admit(),n) for n in (f,p,t,scratch)]
    PrefixTransaction(gen,[(fine,"replace",0,f),(parent,"replace",0,p)]).commit()
    effects=shader_effects(plan.ops,routes,receipts,[fine,temporary],{(0,0):fine,(1,1):target,(1,3):parent})
    pending=PrefixTransaction(gen,effects)
    assert target.words==0 and temporary.words==0
    pending.commit()
    assert target.words==t and temporary.words==scratch and fine.version==parent.version==1
    # A retired fine/parent receipt is required, not a capacity claim.
    missing=Prefix(gen,gen.admit(),p)
    bad=shader_effects(plan.ops,routes,receipts,[fine,temporary],{(0,0):fine,(1,1):target,(1,3):missing})
    try:PrefixTransaction(gen,bad)
    except RuntimeError:pass
    else:raise AssertionError("uninitialized parent admitted")
    for x in (fine,parent,target,temporary,missing):gen.release(x.owner)
    gen.seal()
    return len(plan.ops)

def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fixture",action="store_true");g.add_argument("--rust")
    args=ap.parse_args()
    schedule=fixture_schedule if args.fixture else lambda n,iv:rust_schedule(args.rust,n,iv)
    counts=Counter();stages=0
    for p in quotient_cases(schedule):
        n,m,missing=admit_plan(p);assert n==m and not missing
        counts[p.algorithm]+=1;stages+=n
    print(json.dumps(dict(status="PASS_QUOTIENT_ADMISSION",counts=dict(counts),plans=sum(counts.values()),stages=stages,physical_execution=False)),flush=True)
    count=stages=0
    for p in refinement_cases():
        stages+=admit_refinement(p);count+=1
    print(json.dumps(dict(status="PASS_REFINEMENT_ADMISSION",plans=count,stages=stages,uninitialized_parent_refusals=count,physical_execution=False)),flush=True)
if __name__=="__main__":main()
