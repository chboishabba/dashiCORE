"""Actual native successor trajectory; no CPU receiver fallback."""
import argparse
import numpy as np
from gpu_dashi_geometric_tensor import compile_geometric,pack_geometric,emulate_geometric
from gpu_dashi_spectral_delta import translate_source
from gpu_dashi_resident_successor import ResidentSuccessor
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    checks=0
    for depth in (2,3,6,9,12):
        n=3**depth;k=tuple(dict.fromkeys((0,1,2,n//2,n-1)))
        x=rng.integers(-1,2,n,dtype=np.int8)
        r=ResidentSuccessor(h,x,depth,k,13)
        for gen in range(9):
            shift=int(rng.integers(n));sign=(-1,1)[gen%2]
            x=translate_source(x,depth,shift,sign)
            for j in rng.choice(n,min(n,gen),replace=False):x[j]=-1 if x[j]!=-1 else 1
            try:r.advance(x,shift,sign,gen+1)
            except RuntimeError:pass
            else:raise AssertionError("stale generation accepted")
            r.advance(x,shift,sign,gen)
            # Deliberately do not read at each step.
            if gen%3==2:
                want=emulate_geometric(compile_geometric(depth,k),pack_geometric(x)).view(np.int32).reshape(-1,2)
                np.testing.assert_array_equal(r.read(),want);checks+=len(k)
        r.close()
    h.close();print("PASS",checks,"retained spectrum comparisons")
if __name__=="__main__":main()
