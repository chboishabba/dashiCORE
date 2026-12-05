"""Selected quotient product and transform parity; optional actual Vulkan."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient,smith_chart,pairing,SIZE
from gpu_dashi_quotient_spectral import compile_quotient_spectral,emulate_quotient_spectral
from gpu_dashi_ntt import check_field
from check_dashi_native_recursive_product import binary_schedule

def direct_schedule(n,inverse):
    rs=[];m=n
    for r in (4,3,2,5,7,11,13):
        while m%r==0 and m>1:rs.append(r);m//=r
    if m!=1:raise ValueError("unsupported length")
    g=[]
    def visit(b,s,k):
        if k==len(rs):g.append(b);return
        for j in range(rs[k]):visit(b+j*s,s*rs[k],k+1)
    visit(0,1,0);span=1;stages=[]
    for r in reversed(rs):
        span*=r;stages.append((n,span,r,int(inverse and span==n)))
    return {"gather":g,"stages":stages}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust");ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0);args=ap.parse_args()
    if args.gpu and not args.rust:ap.error("GPU requires real Rust scheduler")
    schedule=(lambda n,i:rust_schedule(args.rust,n,i)) if args.rust else direct_schedule
    rng=np.random.default_rng(369);checks=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    def check(q,p,exponent,modes):
        nonlocal checks
        x=rng.integers(0,p,q.size,dtype=np.uint32);y=rng.integers(0,p,q.size,dtype=np.uint32)
        z=pow(check_field(p),(p-1)//q.order,p)
        want=[np.array([sum(int(a)*pow(z,exponent(k,j),p) for j,a in enumerate(v))%p for k in q.chars],dtype=np.uint32) for v in (x,y)]
        for mode in modes:
            for product in (False,True):
                plan,c=compile_quotient_spectral(q,p,schedule,mode=mode,product=product,chunk=64)
                source=np.concatenate((x,y)) if product else x
                answer=np.fromiter((int(a)*int(b)%p for a,b in zip(*want)),dtype=np.uint32,count=len(q.chars)) if product else want[0]
                np.testing.assert_array_equal(emulate_quotient_spectral(plan,q,source,schedule),answer);checks+=len(answer)
                if args.gpu:
                    r=ResidentFourier(h,plan);got,_=r.run_io(source);r.close()
                    np.testing.assert_array_equal(got,answer);checks+=len(answer)
    for p,n in ((998244353,576),(1004535809,81),(483729409,729)):
        for g in (1,3,9,n):
            if n%g or (p-1)%(n//g):continue
            ks=tuple(range(0,n,g))[::max(1,n//g//9)]
            if not ks:ks=(0,)
            q=cyclic_quotient(n,ks)
            check(q,p,lambda k,j:k*j%q.order,("auto","direct","dense") if q.q>1 else ("auto","direct"))
    p=483729409;chart=[smith_chart(j) for j in range(SIZE)]
    for ks in (((0,0),(0,81)),((27,0),(0,81)),((1,1),(2,2))):
        q=ramified_quotient(ks)
        check(q,p,lambda k,j:pairing(k,chart[j])//(243//q.order),("auto","direct"))
    if args.gpu:h.close()
    print("PASS",checks,"selected exact spectral coefficients; GPU",args.gpu)
if __name__=="__main__":main()
