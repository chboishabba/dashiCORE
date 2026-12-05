"""Exact common-kernel and native coarse-fine mask parity."""
import argparse
import numpy as np
from gpu_dashi_fibre_mask import compile_fibre,emulate_fibre,common_fibre
from gpu_dashi_geometric_tensor import compile_geometric,emulate_geometric,pack_geometric

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);count=0;addresses=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for d in (2,3,4,6,9,12):
        n=3**d;blocks=n//9
        high=[0] if d==2 else [0,1,2]
        if d>=4:high.extend([3,4,5,6,7,8])
        # Also non-coordinate subspaces with nontrivial pivot reconstruction.
        h0=(blocks-1)//2
        families=[(0,),tuple(9*j+i for j in high for i in (0,1,4)),tuple(dict.fromkeys((0,9*h0+1,9*(blocks-1)+4)))]
        x=pack_geometric(rng.integers(-1,2,n,dtype=np.int8))
        for ks in families:
            p,f=compile_fibre(d,ks,chunk=64)
            seen=set()
            for y in range(f.q):
                for z in range(f.size):
                    b=f.reopen(y,z);assert f.project(b)==y
                    seen.add(b);addresses+=1
            assert seen==set(range(blocks))
            want=emulate_geometric(compile_geometric(d,ks),x)
            np.testing.assert_array_equal(emulate_fibre(p,f,x),want);count+=len(want)
            p2,_=compile_fibre(d,ks,chunk=4096)
            np.testing.assert_array_equal(emulate_fibre(p2,f,x),want);count+=len(want)
            if args.gpu:
                r=ResidentFourier(h,p);got,_=r.run_io(x);r.close()
                np.testing.assert_array_equal(got,want);count+=len(want)
    if args.gpu:h.close()
    print("PASS",addresses,"address reopenings",count,"scalar coefficient comparisons; GPU:",args.gpu)
if __name__=="__main__":main()
