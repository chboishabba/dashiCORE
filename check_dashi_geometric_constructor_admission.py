"""Extended production geometric admission, with explicit fixture/Rust separation."""
import argparse,json
from collections import Counter
from dataclasses import replace
import numpy as np
from check_dashi_constructor_admission import admit_plan,fixture_schedule
from gpu_dashi_fourier_plan import rust_schedule,readonly
from gpu_dashi_ntt import FIELDS
from gpu_dashi_eisenstein import PAPER9,compile_tensor
from gpu_dashi_geometric_tensor import compile_geometric
from gpu_dashi_swar_pipeline import compile_swar,compile_packed_dense
from gpu_dashi_fibre_mask import compile_fibre
from gpu_dashi_rank20 import compile_rank20_tensor
from gpu_dashi_packed_tensor import compile_packed_tensor
from gpu_dashi_c9 import compile_c9
from gpu_dashi_c9_rank import compile_c9_rank,compile_c9_bounded
from gpu_dashi_native_recursive_product import compile_recursive_product
from gpu_dashi_metadata_admission import check_tensor_request,check_metadata

def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fixture",action="store_true");g.add_argument("--rust")
    args=ap.parse_args()
    schedule=fixture_schedule if args.fixture else lambda n,iv:rust_schedule(args.rust,n,iv)
    counts=Counter();kinds=set();stages=content=refusals=0
    def add(p):
        nonlocal stages,content
        a,b,missing=admit_plan(p)
        assert a==b and not missing,(p.algorithm,missing)
        stages+=a;content+=b;counts[p.algorithm]+=1;kinds.update(o.kind for o in p.ops)
    def refuse(fn):
        nonlocal refusals
        try:fn()
        except ValueError:refusals+=1;return
        raise AssertionError("expected refusal")
    for depth in range(2,13):
        n=3**depth
        for ks in (tuple(sorted({0,n//2,n-1})),(0,1,2),
                   tuple(sorted({0,1,n-1})),tuple(sorted({0,n//3,n-1}))):
            add(compile_geometric(depth,ks))
            for chunk in (64,256,4096):
                add(compile_swar(depth,ks,chunk=chunk))
                add(compile_fibre(depth,ks,chunk=chunk)[0])
        for p in PAPER9:add(compile_packed_dense(depth,p))
    for depth in range(13):
        n=3**depth
        for ks in (tuple(sorted({0,n//2,n-1})),tuple(sorted({0,min(1,n-1),min(2,n-1)}))):
            for f in (compile_rank20_tensor,compile_packed_tensor):add(f(depth,ks))
        for p in PAPER9:
            for iv in (False,True):
                for fuse in (False,True):
                    if depth==12 and not fuse:
                        refuse(lambda:compile_tensor(depth,p,iv,fuse=fuse));continue
                    add(compile_tensor(depth,p,iv,fuse=fuse))
    kernel=np.array([-1,0,1,0,-1,1,1,-1,0],dtype=np.int32)
    for p in FIELDS:
        add(compile_c9(kernel,p))
        for n in (3,9,27,81,243,729,2187):
            for generic in (False,True):add(compile_recursive_product(n,p,schedule,generic=generic))
    for batch in (1,2,3,63,64,65,257):
        add(compile_c9_rank(kernel,batch));add(compile_c9_bounded(kernel,batch))
    for f in (compile_rank20_tensor,compile_packed_tensor,compile_geometric,compile_swar,
              lambda d,k:compile_fibre(d,k)[0]):
        p=f(4,(0,1,27))
        refuse(lambda:check_tensor_request(replace(p,tensor_request=(4,(1,0,27)))))
        refuse(lambda:check_tensor_request(replace(p,tensor_request=None)))
        refuse(lambda:check_tensor_request(replace(p,tensor_request=(4,(0,1,28)))))
    for f in (compile_rank20_tensor,compile_packed_tensor,compile_geometric):
        refuse(lambda:f(11,range(65536)))
    print(json.dumps(dict(status="PASS_ADMISSION_ONLY",schedule="fixture" if args.fixture else "rust",
        plans=sum(counts.values()),stages=stages,metadata_stages=content,refusals=refusals,
        kinds=sorted(kinds),counts=dict(counts),physical_execution=False)),flush=True)

if __name__=="__main__":main()
