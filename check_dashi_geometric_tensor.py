"""Geometric character constructors, compressed input and antipodal replay."""
import argparse
import numpy as np
from gpu_dashi_geometric_tensor import (compile_geometric,pack_geometric,emulate_geometric,
                                        orbit_schedule,restore_pairs,phase)
from gpu_dashi_packed_tensor import compile_packed_tensor,pack_trits,emulate_packed

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);checks=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for d in (2,3,4,6,9,12):
        n=3**d
        a=rng.integers(-1,2,n,dtype=np.int8)
        ks=tuple(range(n)) if d<=3 else tuple(dict.fromkeys((0,1,2,8,9,n//2,n-1, int(rng.integers(n)))))
        reps,restore=orbit_schedule(d,ks)
        p=compile_geometric(d,reps);x=pack_geometric(a)
        ref=emulate_packed(compile_packed_tensor(d,ks),pack_trits(a)).view(np.int32).reshape(-1,2)
        got=emulate_geometric(p,x)
        assert np.array_equal(restore_pairs(got,restore),ref);checks+=len(ks)
        if args.gpu:
            r=ResidentFourier(h,p);y,_=r.run_io(x)
            assert np.array_equal(restore_pairs(y,restore),ref);r.close();checks+=len(ks)
    if args.gpu:h.close()
    print("PASS",checks,"constructor/antipode coefficient comparisons; GPU requested:",args.gpu)
if __name__=="__main__":main()
