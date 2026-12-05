"""C9 source acceptance: CPU interpreter and optional actual Vulkan."""
import argparse
import numpy as np
from gpu_dashi_c9 import compile_c9,emulate_c9
from gpu_dashi_eisenstein import PAPER9

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);count=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for p in PAPER9:
        for trial in range(1081):
            if trial<81:
                a=np.zeros(9,dtype=np.uint32);b=a.copy()
                a[trial//9]=1;b[trial%9]=1
            else:
                a=rng.integers(0,p,9,dtype=np.uint32);b=rng.integers(0,p,9,dtype=np.uint32)
            plan=compile_c9(b,p)
            want=np.array([sum(int(a[j])*int(b[(k-j)%9]) for j in range(9))%p for k in range(9)],dtype=np.uint32)
            assert np.array_equal(emulate_c9(plan,a),want);count+=1
            if args.gpu:
                r=ResidentFourier(h,plan);got,_=r.run_io(a)
                assert np.array_equal(got,want);r.close();count+=1
    if args.gpu:h.close()
    print("PASS",count,"C9 CRT checks; actual GPU requested:",args.gpu)
if __name__=="__main__":main()
