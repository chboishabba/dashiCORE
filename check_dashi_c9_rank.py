"""Exhaust original C9 rank carrier against all nine delta kernels."""
import argparse
import numpy as np
from gpu_dashi_c9_rank import pack_c9_rank,compile_c9_rank,emulate_c9_rank,unpack_c9_result,unpack_c9_rank,validate_c9_rank

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369)
    rank=np.arange(19683,dtype=np.uint32)
    a=((rank[:,None]//np.array([3**j for j in range(9)],dtype=np.uint32))%3).astype(np.int32)-1
    packed=pack_c9_rank(a)
    assert np.array_equal(unpack_c9_rank(packed,len(a)),rank)
    for bad in (19683,19683<<15,1<<30,1<<31):
        try:validate_c9_rank(np.array([bad],dtype=np.uint32),2)
        except ValueError:pass
        else:raise AssertionError("bad rank pair accepted")
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    count=0
    for b in [np.eye(9,dtype=np.int32)[j] for j in range(9)]+[rng.integers(-1,2,9,dtype=np.int32) for _ in range(32)]:
        p=compile_c9_rank(b,len(a))
        want=np.stack([sum(a[:,j]*b[(k-j)%9] for j in range(9)) for k in range(9)],axis=1)
        assert np.array_equal(unpack_c9_result(emulate_c9_rank(p,packed),len(a)),want);count+=want.size
        if args.gpu:
            r=ResidentFourier(h,p);y,_=r.run_io(packed)
            assert np.array_equal(unpack_c9_result(y,len(a)),want);r.close();count+=want.size
    if args.gpu:h.close()
    print("PASS",count,"exact cyclic outputs; GPU requested:",args.gpu)
if __name__=="__main__":main()
