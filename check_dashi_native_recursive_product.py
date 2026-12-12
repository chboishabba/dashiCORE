"""Recursive native shell graph vs original cyclic product.
Optional --rust uses the real scheduler; independent radix-two manifest
allows exact committed-source CPU execution without Rust. No CPU fallback.
"""
import argparse
from random import Random
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_native_recursive_product import compile_recursive_product,emulate_recursive_product,shells
from gpu_dashi_recursive_crt import cyclic_crt
from gpu_dashi_products import direct_product

def binary_schedule(n,inverse):
    rs=[];m=n
    while m>1:
        r=4 if m%4==0 else 2
        rs.append(r);m//=r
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
    if args.gpu and not args.rust:ap.error("GPU acceptance requires real Rust scheduler")
    schedule=(lambda n,i:rust_schedule(args.rust,n,i)) if args.rust else binary_schedule
    rng=Random(369);checks=0;plans=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for p in (998244353,1004535809,483729409):
        for n in (3,9,27,81,243,729):
            for generic in (False,True):
                q=compile_recursive_product(n,p,schedule,generic=generic);plans+=1
                x=np.array([rng.randrange(p) for _ in range(n)],dtype=np.uint32)
                y=np.array([rng.randrange(p) for _ in range(n)],dtype=np.uint32)
                source=np.concatenate((x,y));want=direct_product(x,y,p,True)
                np.testing.assert_array_equal(emulate_recursive_product(q,source),want);checks+=n
                np.testing.assert_array_equal(cyclic_crt(x,y,p)[0],want);checks+=n
                if args.gpu:
                    r=ResidentFourier(h,q);got,_=r.run_io(source);r.close()
                    np.testing.assert_array_equal(got,want);checks+=n
    if args.gpu:h.close()
    print("PASS",plans,"plans",checks,"coefficients; GPU",args.gpu)
if __name__=="__main__":main()
