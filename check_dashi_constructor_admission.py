"""Production constructor corpus through the original native admission owners.

No Vulkan device, shader compilation, amplitude computation or performance
claim. --fixture uses an explicit host schedule input; --rust invokes the
original native schedule executable. Full suites are not implied by subset PASS.
"""
import argparse,json
from collections import Counter
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule,dispatch_groups
from gpu_dashi_ntt import FIELDS,compile_ntt
from gpu_dashi_products import compile_product,compile_image,compile_image_restore
from gpu_dashi_dual_product import compile_dual
from gpu_dashi_limb_integer import compile_limb_integer,carry_routes
from gpu_dashi_descriptor_admission import admit
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_metadata_admission import check_metadata,check_fp_metadata,check_tensor_request
from gpu_dashi_prefix_receipts import Prefix,PrefixTransaction,shader_effects
from gpu_dashi_resident_generation import ResidentGeneration

def fixture_schedule(n,inverse):
    m=n;rad=[]
    for r in (2,3,5,7,11,13):
        while m%r==0:rad.append(r);m//=r
    if m!=1:raise ValueError("fixture schedule outside supported factors")
    def gather(i):
        j=0
        for r in rad:j=j*r+i%r;i//=r
        return j
    s=1;stages=[]
    for r in rad:s*=r;stages.append((n,s,r,int(inverse and s==n)))
    return dict(gather=[gather(i) for i in range(n)],stages=stages)

def admit_plan(p):
    check_tensor_request(p)
    routes=tuple((i%2,(i+1)%2,-1) for i in range(len(p.ops)));scratch=();final=len(p.ops)%2
    if p.algorithm=="dual-limb-integer":routes,scratch,final=carry_routes(p)
    w=p.dtype.itemsize//4;integer=p.dtype==np.dtype("uint32")
    capacities=[p.capacity*w]*2+list(scratch)
    receipts,_=check_flow(p.ops,routes,{0:p.n*w},final,p.result_n*w,w,integer)
    seen=set();covered=0;missing=set()
    for op,(src,dst,aux),(_,required) in zip(p.ops,routes,receipts):
        a=op.table;b=op.phase if op.phase is not None else a
        infos=[(("buf",src),4*capacities[src]),(("buf",dst),4*capacities[dst]),(("meta",id(a)),a.nbytes),(("meta",id(b)),b.nbytes)]
        if aux>=0:infos[2]=(("buf",aux),4*capacities[aux])
        if not admit(op.kind,infos,dict(required),1<<32):raise ValueError("unknown descriptor")
        if (check_metadata(op,seen) if integer else check_fp_metadata(op,p.dtype,seen)):covered+=1
        else:missing.add(op.kind)
        if not 0<dispatch_groups(op)<=65535:raise ValueError("dispatch bound")
    gen=ResidentGeneration();owner=gen.admit();prefixes=[Prefix(gen,owner,c) for c in capacities]
    effects=((prefixes[0],"replace",0,p.n*w),)+shader_effects(p.ops,routes,receipts,prefixes,{})+((prefixes[final],"read",0,p.result_n*w),)
    tx=PrefixTransaction(gen,effects)
    assert all(q.words==0 for q in prefixes)
    tx.commit();assert prefixes[final].words>=p.result_n*w
    gen.release(owner);gen.seal()
    return len(p.ops),covered,missing

def integer_cases(schedule):
    for p in FIELDS:
        for n in (1,2,4,8,16,32,64,128,256,512,1024,3,9,27,81,243,6,12,15,45,7,14,56):
            if (p-1)%n:continue
            for iv in (False,True):
                for fuse in (False,True):yield compile_ntt(n,p,iv,schedule,fuse=fuse)
        for a,b in ((1,2),(3,7),(15,17),(33,64),(257,129)):
            yield compile_product(a,b,p,schedule)
        for n in (2,3,9,17,64,257):
            for direct in (False,True):yield compile_product(n,n,p,schedule,cyclic=True,direct=direct)
        for n in (2,8,64,512):
            for stride in (1,2,5):
                spectrum=np.zeros(n,dtype=np.uint32);spectrum[::stride]=np.arange(1,len(spectrum[::stride])+1,dtype=np.uint32)
                yield compile_image(spectrum,p,schedule)[0];yield compile_image_restore(spectrum,p,schedule)
    for a,b in ((1,2),(3,7),(32,33),(257,129)):
        yield compile_dual(a,b,100,200,schedule)
    for a,b in ((1,1),(2,3),(32,33),(63,65),(128,129),(257,257),(513,513)):
        for hierarchical in (False,True):yield compile_limb_integer(a,b,schedule,hierarchical=hierarchical)

def geometry_cases(schedule):
    from gpu_dashi_c9 import compile_c9
    from gpu_dashi_c9_rank import compile_c9_rank,compile_c9_bounded
    from gpu_dashi_rank20 import compile_rank20_tensor
    from gpu_dashi_packed_tensor import compile_packed_tensor
    from gpu_dashi_geometric_tensor import compile_geometric
    from gpu_dashi_swar_pipeline import compile_swar,compile_packed_dense
    from gpu_dashi_fibre_mask import compile_fibre
    from gpu_dashi_eisenstein import compile_tensor
    from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient,compile_extension
    from gpu_dashi_quotient_spectral import compile_quotient_spectral
    from gpu_dashi_binary_cyclic import compile_cyclic,padded_length
    from gpu_dashi_native_recursive_product import compile_recursive_product
    from gpu_dashi_spectral_delta import compile_delta
    from gpu_dashi_resident_successor import compile_successor
    kernel=np.array([-1,0,1,0,-1,1,1,-1,0],dtype=np.int32)
    for batch in (1,2,3,63,64,65,257):
        yield compile_c9_rank(kernel,batch);yield compile_c9_bounded(kernel,batch)
    for p in FIELDS:
        yield compile_c9(kernel,p)
        for n in (2,3,17,65):
            yield compile_cyclic(n,p,np.ones(padded_length(n),dtype=np.uint32),schedule)
        for n in (3,9,27,81):yield compile_recursive_product(n,p,schedule)
        for n in (8,64,512):
            if (p-1)%n:continue
            q=cyclic_quotient(n,[0,n//2,1])
            for chunk in (64,256):
                yield compile_extension(q,p,chunk=chunk)
                for product in (False,True):
                    for mode in ("direct","dense"):
                        yield compile_quotient_spectral(q,p,schedule,product=product,mode=mode,chunk=chunk)[0]
    for p in (483729409,1088391169):
        q=ramified_quotient([(0,0),(0,3),(27,2)])
        for chunk in (64,256):
            yield compile_extension(q,p,chunk=chunk)
            yield compile_quotient_spectral(q,p,schedule,product=True,mode="direct",chunk=chunk)[0]
    for depth in (0,1,2,3,4,6,8,10):
        n=3**depth;ks=tuple(sorted({0,n//2,n-1}))
        yield compile_rank20_tensor(depth,ks);yield compile_packed_tensor(depth,ks)
        if depth>=2:
            yield compile_geometric(depth,ks)
            for chunk in (64,256):
                yield compile_swar(depth,ks,chunk=chunk)
                yield compile_fibre(depth,ks,chunk=chunk)[0]
            yield compile_delta(depth,ks,min(3,n))
            yield compile_successor(depth,ks,min(3,n))
        for p in (998244353,1004535809):
            for iv in (False,True):yield compile_tensor(depth,p,iv)
            if depth>=2:yield compile_packed_dense(depth,p)

def complex_cases(schedule):
    from gpu_dashi_fourier_plan import compile_plan,structured_plan
    from gpu_dashi_axes import compile_axes,compile_good_thomas
    from gpu_dashi_selected import compile_selected
    for dtype in (np.complex64,np.complex128):
        for n in (1,2,3,5,6,9,17,25,27,54,81,127,243,729,1009,4096,19683):
            for iv in (False,True):
                for fuse,global_fusion in ((False,False),(True,False),(True,True)):
                    yield compile_plan(n,iv,dtype,schedule,fuse=fuse,global_fusion=global_fusion)
                if n in (17,127,1009):
                    yield compile_plan(n,iv,dtype,schedule,prime_algorithm="bluestein")
                yield compile_selected(n,tuple(sorted({0,n//2,n-1})),iv,dtype,schedule)[0]
                if n in (6,27,81):
                    yield compile_selected(n,[0,n-1],iv,dtype,schedule,force_cut=True)[0]
        for shape in ((3,5),(4,9),(2,3,5)):
            for iv in (False,True):yield compile_axes(shape,tuple(range(len(shape))),iv,dtype,schedule)
        for m,n in ((3,5),(4,9),(7,8)):
            for iv in (False,True):yield compile_good_thomas(m,n,iv,dtype,schedule)
        n=27
        yield structured_plan(n,dtype,[(np.arange(n)[::-1],np.ones(n,dtype=dtype))])

def main():
    ap=argparse.ArgumentParser()
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture",action="store_true");source.add_argument("--rust")
    ap.add_argument("--suite",choices=("integer","geometry","complex","all"),default="all")
    args=ap.parse_args()
    schedule=fixture_schedule if args.fixture else lambda n,i:rust_schedule(args.rust,n,i)
    suites={"integer":integer_cases,"geometry":geometry_cases,"complex":complex_cases}
    for name,fn in suites.items():
        if args.suite not in (name,"all"):continue
        counts=Counter();kinds=set();missing=set();stages=content=0
        for p in fn(schedule):
            try:a,b,m=admit_plan(p)
            except Exception as e:
                raise RuntimeError((name,p.algorithm,p.n,p.result_n,[(o.kind,o.n,o.params) for o in p.ops])) from e
            counts[p.algorithm]+=1;stages+=a;content+=b;missing.update(m)
            kinds.update(o.kind for o in p.ops)
        print(json.dumps(dict(suite=name,schedule="fixture" if args.fixture else "rust",
            plans=sum(counts.values()),stages=stages,metadata_stages=content,kinds=sorted(kinds),
            metadata_uncovered=sorted(missing),counts=dict(counts),status="PASS_ADMISSION_ONLY",
            physical_execution=False)),flush=True)
if __name__=="__main__":main()
