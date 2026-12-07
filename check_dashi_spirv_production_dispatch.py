"""Whole compiled production-plan differentials for out-of-place integer routes.

The actual validated shader bytes and actual constructor metadata are used.
Independent direct finite sums, convolution and explicit coefficient lifts
are the oracles. No Vulkan, CPU result substitution or physical claim.
"""
import argparse,json,random,tempfile,time
from pathlib import Path
import numpy as np
from gpu_dashi_shader_build import build
from gpu_dashi_spirv_scalar import Module,MASK
from check_dashi_spirv_geometry import call,phase
from check_dashi_constructor_admission import fixture_schedule,admit_plan
from gpu_dashi_fourier_plan import dispatch_groups
from gpu_dashi_ntt import FIELDS,compile_ntt
from gpu_dashi_products import compile_product
from gpu_dashi_c9 import compile_c9
from gpu_dashi_c9_rank import compile_c9_rank,compile_c9_bounded,pack_c9_rank
from gpu_dashi_native_recursive_product import compile_recursive_product
from gpu_dashi_eisenstein import compile_tensor,PAPER9
from gpu_dashi_geometric_tensor import compile_geometric
from gpu_dashi_packed_tensor import compile_packed_tensor,pack_trits
from gpu_dashi_rank20 import compile_rank20_tensor,pack_rank20
from gpu_dashi_swar_pipeline import compile_swar,compile_packed_dense
from gpu_dashi_fibre_mask import compile_fibre,common_fibre
from gpu_dashi_cached_query import compile_cached_tensor
from gpu_dashi_extension_fibre import cyclic_quotient
from gpu_dashi_quotient_spectral import compile_quotient_spectral
from gpu_dashi_refinement_plan import refinement_plan
from gpu_dashi_spectral_delta import compile_delta
from gpu_dashi_resident_successor import compile_successor

# Independent literal std430 contracts, not inferred from the binary under test.
ABI={
 "c9_crt":({0:1,1:1,3:1},False),
 "c9_rank":({0:1,1:1,2:1,3:2},False),
 "c9_rank_bounded":({0:1,1:1,2:1,3:2},False),
 "crt_shell_project":({0:1,1:1},True),
 "crt_shell_ntt":({0:1,1:1,2:1,3:1},True),
 "crt_shell_finish":({0:1,1:1,2:1},False),
 "crt_shell_restore":({0:1,1:1,2:1},False),
 "eisenstein_tiled":({0:2,1:2,3:1},True),
 "fibre_cached_consume":({0:1,1:2,2:4,3:1},True),
 "fibre_consume":({0:2,1:2,2:1,3:1},True),
 "fibre_project":({0:1,1:2,2:1,3:1},True),
 "fibre_join":({0:2,1:2},False),
 "swar_phase":({0:1,1:2,2:4,3:1},True),
 "swar_phase_reduce":({0:2,1:2},True),
 "geometric_eisenstein":({0:1,1:2,2:1,3:1},True),
 "ntt_spectral_cut":({0:1,1:1,2:1},False),
 "ntt_tiled":({0:1,1:1,2:1,3:1},True),
 "ntt_two_forward":({0:1,1:1,2:1,3:1},True),
 "ntt_fold":({0:1,1:1},False),
 "extension_project":({0:1,1:1,2:1},True),
 "extension_join":({0:1,1:1},False),
 "packed_eisenstein":({0:2,1:2,2:2},True),
 "packed_tensor_first":({0:1,1:2,2:2,3:1},False),
 "rank20_eisenstein":({0:1,1:2,2:1,3:1},True),
 "refine_tensor_project":({0:1,1:1,2:1,3:1},True),
 "refine_finish":({0:1,1:1,2:1,3:1},False),
 "spectral_delta":({0:1,1:2,2:1},True),
 "spectral_successor":({0:1,1:2,2:1},True),
}

def flat(v):return [int(x)&MASK for x in np.asarray(v).reshape(-1)]
def shaped(v,w):
    v=flat(v)
    if len(v)%w:raise ValueError("literal descriptor vector extent")
    return v if w==1 else [v[i:i+w] for i in range(0,len(v),w)]

def tensor(x,ks,sign=1):
    out=[]
    for k in ks:
        c=[0,0,0]
        for j,v in enumerate(x):c[sign*phase(j,k)%3]+=int(v)
        out.extend((c[0]-c[2],c[1]-c[2]))
    return out

def pair_transform(xs,ks,p,inverse):
    xs=list(zip(xs[::2],xs[1::2]));out=[];norm=pow(len(xs),-1,p) if inverse else 1
    for k in ks:
        a=b=0
        for j,(x,y) in enumerate(xs):
            r=(-phase(j,k) if inverse else phase(j,k))%3
            u,v=(x,y) if r==0 else (-y,x-y) if r==1 else (y-x,-x)
            a+=u;b+=v
        out.extend((a*norm%p,b*norm%p))
    return out

def cyclic(a,b,p,n):
    out=[0]*n
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[(i+j)%n]=(out[(i+j)%n]+int(x)*int(y))%p
    return out

def dft(a,p,w,ks):return [sum(int(x)*pow(w,j*k,p) for j,x in enumerate(a))%p for k in ks]

def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--list-cases",action="store_true")
    mode.add_argument("--case",type=int)
    args=ap.parse_args()
    if args.case is not None and args.case<0:ap.error("case index must be nonnegative")
    rng=random.Random(369);modules={};covered=set();cases=stages=0
    manifest=[];current=None
    def select(label):
        nonlocal current
        current=len(manifest);manifest.append(label)
        chosen=not args.list_cases and (args.case is None or args.case==current)
        if chosen:print(json.dumps(dict(event="case_start",case_index=current,label=label)),flush=True)
        return chosen
    with tempfile.TemporaryDirectory(prefix="dashi-production-dispatch-") as tmp:
        def stage(op,src,extra=None):
            nonlocal stages
            k=op.kind;bindings,barrier=ABI[k]
            started=time.monotonic()
            print(json.dumps(dict(event="stage_start",case_index=current,kind=k,params=list(map(int,op.params)))),flush=True)
            if k not in modules:
                code,receipt=build(k,"u32")
                spv=Path(tmp)/(k+".spv");spv.write_bytes(code)
                m=Module(call(["spirv-dis","--raw-id",str(spv)]));m.abi(bindings,barrier)
                modules[k]=m
                print(json.dumps(dict(shader=k,build_key=receipt["key"],binary_sha256=receipt["binary_sha256"])),flush=True)
            values={0:src,1:[0]*op.n,2:op.table,3:op.table if op.phase is None else op.phase}
            values.update(extra or {})
            got=modules[k].dispatch({j:shaped(values[j],w) for j,w in bindings.items()},1,
                list(map(int,op.params)),dispatch_groups(op),fuel=80000000)
            covered.add(k);stages+=1
            print(json.dumps(dict(event="stage_end",case_index=current,kind=k,seconds=time.monotonic()-started)),flush=True)
            return flat(got)
        def run(plan,x,want):
            nonlocal cases
            if not select(dict(algorithm=plan.algorithm,n=int(plan.n),inverse=bool(plan.inverse),
                               kinds=[op.kind for op in plan.ops])):return
            admit_plan(plan)
            assert len(x)==plan.n
            for op in plan.ops:x=stage(op,x)
            if x[:plan.result_n]!=flat(want):raise AssertionError((plan.algorithm,plan.n,x[:plan.result_n],flat(want)))
            cases+=1
        for p,g in FIELDS.items():
            for n in (8,12,27,32):
                if (p-1)%n:continue
                a=[rng.randrange(p) for _ in range(n)]
                for iv in (False,True):
                    w=pow(g,(p-1)//n,p);w=pow(w,-1,p) if iv else w
                    want=[v*(pow(n,-1,p) if iv else 1)%p for v in dft(a,p,w,range(n))]
                    for fuse in (False,True):run(compile_ntt(n,p,iv,fixture_schedule,fuse=fuse),a,want)
            a=[rng.randrange(p) for _ in range(5)];b=[rng.randrange(p) for _ in range(5)]
            run(compile_product(5,5,p,fixture_schedule),a+b,cyclic(a,b,p,9))
            run(compile_product(5,5,p,fixture_schedule,cyclic=True,direct=False),a+b,cyclic(a,b,p,5))
            for n in (3,9,27):
                a=[rng.randrange(p) for _ in range(n)];b=[rng.randrange(p) for _ in range(n)]
                run(compile_recursive_product(n,p,fixture_schedule),a+b,cyclic(a,b,p,n))
            kernel=np.array([rng.randrange(-3,4) for _ in range(9)],dtype=np.int32)
            a=[rng.randrange(p) for _ in range(9)]
            run(compile_c9(kernel,p),a,cyclic(a,kernel,p,9))
            q=cyclic_quotient(512,[0,128,384]);w=pow(g,(p-1)//512,p)
            a=[rng.randrange(p) for _ in range(512)];b=[rng.randrange(p) for _ in range(512)]
            for product in (False,True):
                plan,_=compile_quotient_spectral(q,p,fixture_schedule,product=product,mode="dense",chunk=64)
                u=dft(a,p,w,[0,128,384]);v=dft(b,p,w,[0,128,384])
                run(plan,a+b if product else a,[x*y%p for x,y in zip(u,v)] if product else u)
        kernel=np.array([-1,0,1,0,-1,1,1,-1,0],dtype=np.int32)
        for batch in (1,3,65):
            a=np.array([[rng.randrange(-1,2) for _ in range(9)] for _ in range(batch)],dtype=np.int32)
            want=[[sum(int(row[j])*int(kernel[(k-j)%9]) for j in range(9)) for k in range(9)] for row in a]
            packed=pack_c9_rank(a)
            run(compile_c9_rank(kernel,batch),packed,[want[i][k] for k in range(9) for i in range(batch)])
            run(compile_c9_bounded(kernel,batch),packed,[sum((v+9)*19**j for j,v in enumerate(row[lo:hi])) for lo,hi in ((0,5),(5,9)) for row in want])
        for depth in (2,3,4,7):
            n=3**depth;ks=(0,1,n//2,n-1);x=np.array([rng.randrange(-1,2) for _ in range(n)],dtype=np.int32)
            packed=pack_c9_rank(x.reshape(-1,9));want=tensor(x,ks)
            run(compile_geometric(depth,ks),packed,want)
            run(compile_rank20_tensor(depth,ks),pack_rank20(x),want)
            run(compile_packed_tensor(depth,ks),pack_trits(x),want)
            run(compile_swar(depth,ks,chunk=64),packed,want)
            plan,f=compile_fibre(depth,ks,chunk=64);run(plan,packed,want)
            if depth==7:
                low=(0,1,8);plan0,_=compile_fibre(depth,low,chunk=64);run(plan0,packed,tensor(x,low))
            def coarse(f):
                rows=[[0]*9 for _ in range(f.q)]
                for i,row in enumerate(x.reshape(-1,9)):
                    y=f.project(i)
                    for j,v in enumerate(row):rows[y][j]+=int(v)
                return flat(rows)
            run(compile_cached_tensor(f,ks),coarse(f),want)
            if depth>2:
                old=common_fibre(depth-2,[0]);new=common_fibre(depth-2,[1])
                plan=refinement_plan(old,new,0,64);a,b=plan.ops
                if select(dict(algorithm="retained_refinement",n=n,inverse=False,kinds=[a.kind,b.kind])):
                    partial=stage(a,packed);got=stage(b,partial,{3:coarse(old)})
                    assert got==coarse(new);cases+=1
            for p in PAPER9:
                if depth<=4:
                    for iv in (False,True):
                        xs=[rng.randrange(p) for _ in range(2*n)]
                        run(compile_tensor(depth,p,iv),xs,pair_transform(xs,range(n),p,iv))
                    run(compile_packed_dense(depth,p),packed,[v%p for v in tensor(x,range(n))])
            # Compare predicted + literal correction, then translated/negated
            # prior + correction against a direct full successor sum.
            prior=x.copy();prior[0]=0;prior[-1]=0
            corrected=prior.copy();corrected[0]=1;corrected[-1]=-1
            corrections=[3<<20,(n-1)|(1<<20)]
            pred=tensor(prior,ks)
            run(compile_delta(depth,ks,2),flat(pred)+corrections,tensor(corrected,ks))
            # zero shift and flipped orientation: exact source relation.
            next_src=-prior;next_src[0]=1;next_src[-1]=-1
            run(compile_successor(depth,ks,3),flat(pred)+[2,0,1]+corrections+[0],tensor(next_src,ks))
    expected=sorted(ABI)
    manifest_kinds=sorted({k for entry in manifest for k in entry["kinds"]})
    if args.list_cases:
        print(json.dumps(dict(status="PRODUCTION_CASE_MANIFEST",manifest=manifest,
            expected_kinds=expected,physical_execution=False)),flush=True)
        return
    if args.case is not None:
        if args.case>=len(manifest) or cases!=1:raise RuntimeError(("missing requested case",args.case))
        if sorted(covered)!=sorted(set(manifest[args.case]["kinds"])) or stages!=len(manifest[args.case]["kinds"]):
            raise RuntimeError("incomplete selected-case dispatch")
        print(json.dumps(dict(status="PASS_COMPILED_PRODUCTION_CASE",case_index=args.case,
            manifest_cases=len(manifest),label=manifest[args.case],cases=cases,stages=stages,
            kinds=sorted(covered),physical_execution=False)),flush=True)
        return
    missing=set(ABI)-covered
    if missing or cases!=len(manifest) or manifest_kinds!=expected:
        raise RuntimeError(("incomplete production dispatch",sorted(missing),cases,len(manifest)))
    print(json.dumps(dict(status="PASS_COMPILED_SELECTED_DISPATCH",cases=cases,stages=stages,
        kinds=sorted(covered),physical_execution=False)),flush=True)
if __name__=="__main__":main()
