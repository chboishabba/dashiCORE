"""Independent original-carrier comparisons; optional native Vulkan."""
import argparse
import numpy as np
from gpu_dashi_swar_pipeline import compile_swar,compile_packed_dense,emulate_swar,emulate_packed_dense
from gpu_dashi_geometric_tensor import pack_geometric,compile_geometric,emulate_geometric
from gpu_dashi_c9_rank import compile_c9_bounded,unpack_bounded_result,pack_c9_rank
from gpu_dashi_eisenstein import PAPER9

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);checks=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    def run(p,x,want):
        nonlocal checks
        if args.gpu:
            r=ResidentFourier(h,p);got,_=r.run_io(x);np.testing.assert_array_equal(got,want);r.close();checks+=len(want)
    for d in (2,3,4,6,9,12):
        n=3**d;x=rng.integers(-1,2,n,dtype=np.int8);w=pack_geometric(x)
        ks=tuple(range(n)) if d<=3 else (0,1,2,8,9,n//2,n-1)
        want=emulate_geometric(compile_geometric(d,ks),w)
        for chunk in (64,256,4096):
            p=compile_swar(d,ks,chunk=chunk)
            np.testing.assert_array_equal(emulate_swar(p,w),want);checks+=len(want)
            run(p,w,want)
        for modulus in PAPER9:
            p=compile_packed_dense(d,modulus);want=emulate_packed_dense(p,w)
            run(p,w,want)
    a=rng.integers(-1,2,(1025,9),dtype=np.int32);b=rng.integers(-1,2,9,dtype=np.int32)
    p=compile_c9_bounded(b,len(a));w=pack_c9_rank(a)
    want=np.stack([sum(a[:,j]*b[(k-j)%9] for j in range(9)) for k in range(9)],axis=1)
    enc=np.concatenate([((want[:,:5]+9)*np.array([19**j for j in range(5)])).sum(axis=1),
                        ((want[:,5:]+9)*np.array([19**j for j in range(4)])).sum(axis=1)]).astype(np.uint32)
    np.testing.assert_array_equal(unpack_bounded_result(enc,len(a)),want);checks+=want.size
    run(p,w,enc)
    if args.gpu:h.close()
    print("PASS",checks,"scalar comparisons; GPU requested",args.gpu)
if __name__=="__main__":main()
