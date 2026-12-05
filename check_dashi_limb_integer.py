"""Optional Vulkan integer product with original carry ABI, compare Python int."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_limb_integer import compile_limb_integer,pack_integer_words,unpack_integer_words,carry_routes

def value(words):return sum(int(v)<<(32*i) for i,v in enumerate(words))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True);ap.add_argument("--device",type=int,default=0);args=ap.parse_args()
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    from gpu_dashi_fourier_resident import ResidentFourier
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device));rng=np.random.default_rng(369);count=0
    schedule=lambda n,i:rust_schedule(args.rust,n,i)
    for a,b in ((1,1),(3,9),(63,65),(128,128),(255,257),(512,729),(2048,2049)):
        for hierarchical in (False,True):
            p=compile_limb_integer(a,b,schedule,hierarchical=hierarchical)
            routes,scratch,final=carry_routes(p);assert len(routes)==len(p.ops)
            r=ResidentFourier(h,p)
            for x,y in ((np.full(a,0xffffffff,dtype=np.uint32),np.full(b,0xffffffff,dtype=np.uint32)),
                        (rng.integers(0,1<<32,a,dtype=np.uint32),rng.integers(0,1<<32,b,dtype=np.uint32))):
                z,_=r.run_io(pack_integer_words(p,x,y));w=unpack_integer_words(p,z)
                assert value(w)==value(x)*value(y);count+=a+b
            r.close()
    h.close();print("PASS",count,"original uint32 output words")
if __name__=="__main__":main()
