"""Local source acceptance for compact selected-frequency native CT plans."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_selected import compile_selected,emulate_selected

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True)
    ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();schedule=lambda n,i:rust_schedule(args.rust,n,i)
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    rng=np.random.default_rng(369);checks=0
    for n in (3,9,25,27,54,81,729,4096):
        x=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(np.complex64)
        for inv in (False,True):
            want=np.fft.ifft(x) if inv else np.fft.fft(x)
            for ks in ((n-1,), (n-1,0,1),tuple(range(n-1,-1,-1))):
                for force in (True,False):
                    p,receipt=compile_selected(n,ks,inv,x.dtype,schedule,force_cut=force)
                    ref=want[list(ks)]
                    got=emulate_selected(p,x)
                    np.testing.assert_allclose(got,ref,rtol=3e-5,atol=3e-5)
                    if receipt.mode=="cut":assert receipt.dependency_edges<=receipt.dense_edges
                    checks+=1
                    if args.gpu:
                        r=ResidentFourier(h,p);got,_=r.run_io(x)
                        np.testing.assert_allclose(got,ref,rtol=3e-5,atol=3e-5);r.close();checks+=1
    if args.gpu:h.close()
    print("PASS",checks,"selected-output checks; GPU requested:",args.gpu)
if __name__=="__main__":main()
