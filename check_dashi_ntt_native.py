"""Exact-source CPU and optional actual Vulkan NTT checks."""
import argparse
from random import Random
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_ntt import FIELDS,compile_ntt,emulate

def direct(x,p,inverse):
    n=len(x);z=pow(FIELDS[p],(p-1)//n,p)
    if inverse:z=pow(z,-1,p)
    scale=pow(n,-1,p) if inverse else 1
    return np.array([scale*sum(int(v)*pow(z,j*k,p) for j,v in enumerate(x))%p for k in range(n)],dtype=np.uint32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True)
    ap.add_argument("--gpu",action="store_true")
    ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args()
    schedule=lambda n,i:rust_schedule(args.rust,n,i)
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    rng=Random(369);checks=0
    for p in FIELDS:
        for n in (1,2,4,8,16,32,64,128,256,3,9,27,81,243,6,12,15,45,7,14,56):
            if (p-1)%n:continue
            x=np.array([rng.randrange(p) for _ in range(n)],dtype=np.uint32)
            for inverse in (False,True):
                want=direct(x,p,inverse)
                for fuse in (False,True):
                    plan=compile_ntt(n,p,inverse,schedule,fuse=fuse)
                    assert np.array_equal(emulate(plan,x),want)
                    checks+=1
                    if args.gpu:
                        r=ResidentFourier(h,plan)
                        got,_=r.run_io(x)
                        assert np.array_equal(got,want)
                        r.close();checks+=1
    # Deep ternary scalar lanes: a delta has a known character spectrum.
    # Avoid quadratic dense verification at these sizes.
    for p,n in ((483729409,19683),(1088391169,531441)):
        if n>19683 and not args.gpu:continue
        x=np.zeros(n,dtype=np.uint32);x[7]=p-1
        z=pow(FIELDS[p],(p-1)//n,p)
        want=np.fromiter(((p-1)*pow(z,7*k,p)%p for k in range(n)),dtype=np.uint32,count=n)
        plan=compile_ntt(n,p,False,schedule)
        if n<=19683:
            assert np.array_equal(emulate(plan,x),want);checks+=1
        if args.gpu:
            r=ResidentFourier(h,plan);got,_=r.run_io(x)
            assert np.array_equal(got,want);r.close();checks+=1
            inv=compile_ntt(n,p,True,schedule);r=ResidentFourier(h,inv);got,_=r.run_io(want)
            assert np.array_equal(got,x);r.close();checks+=1
    if args.gpu:h.close()
    print("PASS",checks,"exact NTT comparisons; GPU requested:",args.gpu)
if __name__=="__main__":main()
