"""Cyclic and ramified original group parity, optional Vulkan."""
import argparse
import numpy as np
from gpu_dashi_extension_fibre import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);p=483729409;g=check_field(p);count=0
    if args.gpu:
        from gpu_dashi_fourier_resident import ResidentFourier
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    def check(q,x,want):
        nonlocal count
        np.testing.assert_array_equal(evaluate(q,aggregate(q,x,p),p),want);count+=len(want)
        if args.gpu:
            r=ResidentFourier(h,compile_extension(q,p));y,_=r.run_io(x);r.close()
            np.testing.assert_array_equal(y,want);count+=len(want)
    for n in (9,27,81,243,729):
        if (p-1)%n:continue
        x=rng.integers(0,p,n,dtype=np.uint32);z=pow(g,(p-1)//n,p)
        for ks in ((0,),(0,n//3,2*n//3),(1,n-1),(3,6)):
            q=cyclic_quotient(n,ks)
            check(q,x,[sum(int(v)*pow(z,j*k,p) for j,v in enumerate(x))%p for k in ks])
    x=rng.integers(0,p,SIZE,dtype=np.uint32);z=pow(g,(p-1)//N,p);chart=[smith_chart(j) for j in range(SIZE)]
    for r in range(10):
        mask=ramified_conductor_mask(r);assert len(mask)==3**r
        ks=mask if r<=3 else tuple(mask[i] for i in sorted({0,1,len(mask)//2,len(mask)-1}))
        q=ramified_quotient(ks)
        check(q,x,[sum(int(v)*pow(z,pairing(k,b),p) for v,b in zip(x,chart))%p for k in ks])
    for ks in (((1,1),(2,2)),((1,0),(0,1)),((0,81),(27,0))):
        q=ramified_quotient(ks)
        check(q,x,[sum(int(v)*pow(z,pairing(k,b),p) for v,b in zip(x,chart))%p for k in ks])
    if args.gpu:h.close()
    print("PASS",count,"original cyclic/ramified coefficient comparisons")
if __name__=="__main__":main()
