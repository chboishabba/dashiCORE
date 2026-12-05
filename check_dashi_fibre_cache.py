"""Exact edit and refinement trajectories; optional real Vulkan mirror."""
import argparse
import numpy as np
from gpu_dashi_fibre_cache import FibreCache,aggregate,parent_map
from gpu_dashi_geometric_tensor import phase

def direct(x,k):
    c=[0,0,0]
    for j,v in enumerate(x):c[phase(j,k)]+=int(v)
    return (c[0]-c[2],c[1]-c[2])
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);checks=0
    if args.gpu:
        from gpu_dashi_resident_fibre import ResidentFibreCache
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for d in (2,3,5,7):
        n=3**d;x=rng.integers(-1,2,n,dtype=np.int8)
        r=ResidentFibreCache(h,d,x,capacity=32) if args.gpu else None
        c=FibreCache(d,x)
        for stage in range(d-1):
            if stage:
                old=c.fibre;parent=c.coarse();freq=3**(stage-1)
                c.refine([freq],c.generation)
                if r:r.refine([freq],r.cache.generation)
                mapping=parent_map(old,c.fibre)
                back=np.zeros_like(parent);np.add.at(back,mapping,c.coarse());np.testing.assert_array_equal(back,parent);checks+=parent.size
            for _ in range(4):
                edit=[(int(j),int(x[j]),int(-1 if x[j]!=-1 else 1)) for j in rng.choice(n,min(n,13),replace=False)]
                gen=c.generation
                try:(r or c).advance(edit,gen+1)
                except ValueError:pass
                else:raise AssertionError("stale edit admitted")
                c.advance(edit,gen)
                if r:r.advance(edit,gen)
                for j,_,v in edit:x[j]=v
                np.testing.assert_array_equal(c.source(),x)
                np.testing.assert_array_equal(c.coarse(),aggregate(c.fibre,x.reshape(-1,9)));checks+=c.coarse().size
                if r:np.testing.assert_array_equal(r.read(),c.coarse());checks+=c.coarse().size
                ks=[0,1,8]+[9*sum(v*3**i for i,v in enumerate(row))+4 for row in c.fibre.rows]
                np.testing.assert_array_equal(c.selected(ks),[direct(x,k) for k in ks]);checks+=2*len(ks)
                if r:np.testing.assert_array_equal(r.selected(ks),c.selected(ks));checks+=2*len(ks)
        if r:r.close()
    if args.gpu:h.close()
    print("PASS",checks,"cache/refinement comparisons")
if __name__=="__main__":main()
