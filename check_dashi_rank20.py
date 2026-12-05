"""Exact Pack5 source replay and optional GPU selected tensor acceptance."""
import argparse
import numpy as np
from gpu_dashi_rank20 import (pack_rank20,unpack_rank20,validate_rank20,compile_rank20_tensor,emulate_rank20)
from gpu_dashi_packed_tensor import pack_trits,compile_packed_tensor,emulate_packed

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);checks=0
    for code in range(243):
        t=np.array([(code//(3**i))%3-1 for i in range(5)],dtype=np.int8)
        w=pack_rank20(t)
        assert int(w[0])&255==code
        assert np.array_equal(unpack_rank20(w,5),t);checks+=1
    for invalid in range(243,256):
        for shift in (0,8,16,24):
            try:validate_rank20(np.array([invalid<<shift],dtype=np.uint32))
            except ValueError:checks+=1
            else:raise AssertionError("unused byte admitted")
    for n in (1,4,5,6,19,20,21,39,40,41,19683,531441):
        t=rng.integers(-1,2,n,dtype=np.int8)
        w=pack_rank20(t)
        assert np.array_equal(unpack_rank20(w,n),t)
        assert np.array_equal(unpack_rank20(pack_rank20(-t),n),-t);checks+=2
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for d in (0,1,2,3,4,6,9,12):
        n=3**d;ks=tuple(dict.fromkeys((n-1,0,n//2, min(7,n-1))))
        t=rng.integers(-1,2,n,dtype=np.int8)
        p=compile_rank20_tensor(d,ks);x=pack_rank20(t)
        ref=emulate_packed(compile_packed_tensor(d,ks),pack_trits(t))
        assert np.array_equal(emulate_rank20(p,x),ref);checks+=len(ks)
        if args.gpu:
            r=ResidentFourier(h,p);y,_=r.run_io(x)
            assert np.array_equal(y,ref);r.close();checks+=len(ks)
    if args.gpu:h.close()
    print("PASS",checks,"Pack5/rank20 checks; GPU requested:",args.gpu)
if __name__=="__main__":main()
