"""Original axes, batched layouts and Good-Thomas cyclic equivalence."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_axes import compile_axes,compile_good_thomas,emulate_axes
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True);ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();schedule=lambda n,i:rust_schedule(args.rust,n,i);rng=np.random.default_rng(369);count=0
    for dtype in (np.complex64,np.complex128):
        if args.gpu:
            from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
            from gpu_dashi_fourier_resident import ResidentFourier
            h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=dtype==np.complex128))
        def run(p,x,want):
            nonlocal count
            tol=3e-5 if dtype==np.complex64 else 3e-12
            def check(y):
                nonlocal count
                assert np.linalg.norm(y-want)/max(np.linalg.norm(want),1e-30)<tol;count+=1
            check(emulate_axes(p,x))
            if args.gpu:
                r=ResidentFourier(h,p);y,_=r.run_io(x);check(y);r.close()
        for inv in (False,True):
            for shape,axes in (((7,27),(1,)),((9,16),(0,1)),((3,5,9),(2,0)),((16,32),(1,0))):
                x=(rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(dtype)
                p=compile_axes(shape,axes,inv,dtype,schedule)
                want=(np.fft.ifftn if inv else np.fft.fftn)(x,axes=axes).reshape(-1)
                run(p,x.reshape(-1),want)
            for m,n in ((2,3),(5,9),(7,16),(13,27),(16,81)):
                x=(rng.normal(size=m*n)+1j*rng.normal(size=m*n)).astype(dtype)
                p=compile_good_thomas(m,n,inv,dtype,schedule)
                run(p,x,(np.fft.ifft if inv else np.fft.fft)(x))
        if args.gpu:h.close()
    print("PASS",count,"axes/CRT comparisons")
if __name__=="__main__":main()
