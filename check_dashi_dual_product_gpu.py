"""Native dual signed products and original grouped carry ABI acceptance."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_dual_product import compile_dual,pack_dual,unpack_signed,grouped_records
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True);ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();s=lambda n,i:rust_schedule(args.rust,n,i);h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    rng=np.random.default_rng(369);count=0
    for a,b in ((2,2),(6,18),(18,54),(128,256),(256,729)):
        for limb in (False,True):
            if limb and (a%2 or b%2):continue
            x=rng.integers(0 if limb else -65535,65536,a,dtype=np.int64)
            y=rng.integers(0 if limb else -65535,65536,b,dtype=np.int64)
            p=compile_dual(a,b,65535,65535,s,limb=limb)
            want=np.convolve(x,y).tolist();r=ResidentFourier(h,p);got,_=r.run_io(pack_dual(p,x,y));r.close()
            if limb:
                q=grouped_records(p,got);want+= [0]*(2*len(q)-len(want))
                assert [int(l)+(int(u)<<32)+(int(t)<<64) for l,u,t,_ in q]==[want[i]+(want[i+1]<<16) for i in range(0,len(want),2)]
            else:assert unpack_signed(p,got)==want
            count+=a+b-1
    h.close();print("PASS",count,"dual native coefficient comparisons")
if __name__=="__main__":main()
