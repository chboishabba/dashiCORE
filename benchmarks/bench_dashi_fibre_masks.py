"""Same original selected tensor outputs, three native paths; local only."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from statistics import median
import numpy as np
from gpu_dashi_fibre_mask import compile_fibre
from gpu_dashi_swar_pipeline import compile_swar
from gpu_dashi_geometric_tensor import pack_geometric,compile_geometric,emulate_geometric
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig,vk

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--depth",type=int,default=9);ap.add_argument("--ranks",type=int,nargs="+",default=[0,1,2,3,5,7])
    ap.add_argument("--repeats",type=int,default=5)
    args=ap.parse_args();d=args.depth-2
    if not 0<=d<=10 or not 3<=args.repeats<=32:raise ValueError("depth/repeats")
    rng=np.random.default_rng(369)
    x=pack_geometric(rng.integers(-1,2,3**args.depth,dtype=np.int8))
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device));props=vk.vkGetPhysicalDeviceProperties(h.physical_device)
    for rank in args.ranks:
        if not 0<=rank<=d:continue
        # Coordinate-independent span via upper triangular rows.
        rows=[sum((1 if j==i else int(rng.integers(3))) *3**j for j in range(i,d)) for i in range(rank)]
        high=tuple(dict.fromkeys([0]+rows))
        ks=tuple(9*j+f for j in high for f in (0,1,4,8))
        want=emulate_geometric(compile_geometric(args.depth,ks),x)
        for kind,build in [("geometric",lambda:compile_geometric(args.depth,ks)),("swar",lambda:compile_swar(args.depth,ks))]+[(f"fibre-{chunk}",lambda chunk=chunk:compile_fibre(args.depth,ks,chunk=chunk)[0]) for chunk in (64,256,1024,4096)]:
            start=time.perf_counter();p=build();r=ResidentFourier(h,p);setup=(time.perf_counter()-start)*1000
            times=[];wall=[]
            for i in range(args.repeats+1):
                start=time.perf_counter();y,t=r.run_io(x);elapsed=(time.perf_counter()-start)*1000
                np.testing.assert_array_equal(y,want)
                if i:times.append(t);wall.append(elapsed)
            r.close()
            print(json.dumps(dict(kind=kind,depth=args.depth,rank=rank,frequencies=len(ks),setup_ms=setup,submit_io_wall_ms=median(times),total_io_wall_ms=median(wall),dispatches=len(p.ops),metadata_bytes=p.metadata_bytes,capacity_words=p.capacity,vendor=int(props.vendorID),device=int(props.deviceID),driver=int(props.driverVersion))),flush=True)
    h.close()
if __name__=="__main__":main()
