"""Two-changing-input product and reachable-image acceptance."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_ntt import compile_ntt,emulate
from gpu_dashi_products import (compile_product,pack_product,direct_product,
    compile_image,compile_image_restore,emulate_image,image_support)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True)
    ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();schedule=lambda n,i:rust_schedule(args.rust,n,i)
    rng=np.random.default_rng(369);count=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    def run(p,x,want):
        nonlocal count
        if args.gpu:
            r=ResidentFourier(h,p);got,_=r.run_io(x)
            np.testing.assert_array_equal(got,want);r.close();count+=len(want)
    for p in (998244353,1004535809,483729409):
        for a,b in ((1,3),(3,3),(9,9),(9,17),(27,27),(81,81),(127,243)):
            x=rng.integers(0,p,a,dtype=np.uint32);y=rng.integers(0,p,b,dtype=np.uint32)
            for cyc in ((False,True) if a==b else (False,)):
                q=compile_product(a,b,p,schedule,cyclic=cyc);want=direct_product(x,y,p,cyc)
                # Independent NTT composition for CPU check.
                M=q.ops[0].params[0];u=np.zeros(M,dtype=np.uint32);v=u.copy();u[:a]=x;v[:b]=y
                fw=compile_ntt(M,p,False,schedule);iv=compile_ntt(M,p,True,schedule)
                w=np.fromiter((int(i)*int(j)%p for i,j in zip(emulate(fw,u),emulate(fw,v))),dtype=np.uint32,count=M)
                out=emulate(iv,w)
                if cyc and M!=a:
                    out[:a-1]=(out[:a-1].astype(np.uint64)+out[a:2*a-1])%p
                np.testing.assert_array_equal(out[:len(want)],want);count+=len(want)
                run(q,pack_product(x,y,p),want)
        for n in (4,8,16,27,81):
            if (p-1)%n:continue
            # Construct nontrivial zero-divisor kernel via its exact spectrum.
            s=rng.integers(1,p,n,dtype=np.uint32);s[::3]=0
            b=emulate(compile_ntt(n,p,True,schedule),s)
            x=rng.integers(0,p,n,dtype=np.uint32)
            q,active=compile_image(s,p,schedule)
            y=emulate_image(s,p,x,schedule);full=direct_product(x,b,p,True)
            restore=compile_image_restore(s,p,schedule)
            expanded=np.zeros(n,dtype=np.uint32);expanded[active]=y
            np.testing.assert_array_equal(emulate(compile_ntt(n,p,True,schedule),expanded),full)
            count+=len(full);run(q,x,y);run(restore,y,full)
    if args.gpu:h.close()
    print("PASS",count,"product/image coefficient comparisons; GPU requested",args.gpu)
if __name__=="__main__":main()
