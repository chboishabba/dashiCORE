"""Local exact CPU source acceptance and optional actual Vulkan checks."""
import argparse
from itertools import product
from random import Random
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_eisenstein import PAPER9,compile_tensor,pack_pairs,emulate_tensor
from gpu_dashi_binary_cyclic import (compile_kernel_preparation,kernel_input,
                                    compile_cyclic,emulate_cyclic)
from gpu_dashi_ntt import emulate as ntt_emulate
from gpu_dashi_packed_tensor import compile_packed_tensor,pack_trits,unpack_result,emulate_packed

def direct_pair(x,d,p,inv=False):
    digits=list(product(range(3),repeat=d));out=[]
    for k in digits:
        a=b=0
        for j,(u,v) in zip(digits,x):
            u,v=int(u),int(v);e=sum(a*b for a,b in zip(j,k))%3
            if inv:e=-e%3
            c,e2=((u,v),(-v,u-v),(v-u,-u))[e]
            a+=c;b+=e2
        t=pow(len(x),-1,p) if inv else 1;out.append((a*t%p,b*t%p))
    return pack_pairs(out,p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True)
    ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();schedule=lambda n,i:rust_schedule(args.rust,n,i)
    checks=0;rng=Random(369)
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    def run(plan,x,expected,emulate):
        nonlocal checks
        assert np.array_equal(emulate(plan,x),expected);checks+=1
        if args.gpu:
            r=ResidentFourier(h,plan);y,_=r.run_io(x)
            assert np.array_equal(y,expected);r.close();checks+=1
    for p in PAPER9:
        for d in range(7):
            x=[(rng.randrange(p),rng.randrange(p)) for _ in range(3**d)]
            words=pack_pairs(x,p)
            for inv in (False,True):
                expected=direct_pair(x,d,p,inv)
                for fuse in (False,True):
                    plan=compile_tensor(d,p,inv,fuse=fuse)
                    run(plan,words,expected,emulate_tensor)
        for d in (6,9,12):
            n=3**d;x=np.zeros((n,2),dtype=np.int64);x[7]=[p-1,3]
            k=np.arange(n);rot=np.array([[p-1,3],[-3,p-4],[4-p,1-p]],dtype=np.int64)
            expected=pack_pairs(rot[(k%3+2*(k//3%3))%3],p)
            plan=compile_tensor(d,p)
            run(plan,pack_pairs(x,p),expected,emulate_tensor)
            inv=compile_tensor(d,p,True)
            run(inv,expected,pack_pairs(x,p),emulate_tensor)
        for n in (2,3,5,9,17,27,54,81,127,243):
            a=np.array([rng.randrange(p) for _ in range(n)],dtype=np.uint32)
            b=np.array([rng.randrange(p) for _ in range(n)],dtype=np.uint32)
            setup=compile_kernel_preparation(n,p,schedule)
            pad=kernel_input(b,p);spectrum=ntt_emulate(setup,pad)
            if args.gpu:
                r=ResidentFourier(h,setup);v,_=r.run_io(pad)
                assert np.array_equal(v,spectrum);r.close();checks+=1
            plan=compile_cyclic(n,p,spectrum,schedule)
            want=np.array([sum(int(a[j])*int(b[(k-j)%n]) for j in range(n))%p for k in range(n)],dtype=np.uint32)
            run(plan,a,want,lambda _,x:emulate_cyclic(n,p,x,spectrum,schedule))
    for d in (0,1,2,3,4,6,9,12):
        n=3**d;a=np.array([rng.randrange(-1,2) for _ in range(n)],dtype=np.int32)
        ks=tuple(dict.fromkeys((n-1,0,n//2)))
        plan=compile_packed_tensor(d,ks);x=pack_trits(a)
        want=[]
        for k in ks:
            phases=np.zeros(n,dtype=np.int32);j=np.arange(n);q=k
            while q:
                phases=(phases+q%3*(j%3))%3;q//=3;j//=3
            c=[int(a[phases==r].sum()) for r in range(3)]
            want.extend((c[0]-c[2],c[1]-c[2]))
        want=np.array(want,dtype=np.int32).view(np.uint32)
        run(plan,x,want,emulate_packed)
        assert unpack_result(want).shape==(len(ks),2)
    if args.gpu:h.close()
    print("PASS",checks,"binary/ternary checks; GPU requested:",args.gpu)
if __name__=="__main__":main()
