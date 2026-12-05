"""Check original successor reconstruction and exact spectral predictor residual."""
import argparse
import numpy as np
from gpu_dashi_spectral_delta import (translate_source,make_receipt,reconstruct,predict_pairs,
                                      compile_delta,pack_delta_words,emulate_delta)
from gpu_dashi_geometric_tensor import compile_geometric,pack_geometric,emulate_geometric

def direct(a,depth,ks):
    return emulate_geometric(compile_geometric(depth,ks),pack_geometric(a)).view(np.int32).reshape(-1,2)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0)
    args=ap.parse_args();rng=np.random.default_rng(369);checks=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for d in (2,3,4,6,9,12):
        n=3**d;ks=tuple(range(n)) if d<=3 else (0,1,8,9,n-1)
        a=rng.integers(-1,2,n,dtype=np.int8);prev=direct(a,d,ks)
        for shift in (0,n//2,n-1):
            for sign in (-1,1):
                for count in (0,1,min(n,13)):
                    x=translate_source(a,d,shift,sign)
                    for i in rng.choice(n,count,replace=False):x[i]=(-1 if x[i]!=-1 else 1)
                    r=make_receipt(a,x,d,shift,sign)
                    assert np.array_equal(reconstruct(a,r),x)
                    pred=predict_pairs(prev,d,ks,shift,sign)
                    p=compile_delta(d,ks,len(r.addresses));w=pack_delta_words(p,pred,r)
                    want=direct(x,d,ks).reshape(-1).view(np.uint32)
                    assert np.array_equal(emulate_delta(p,w),want);checks+=len(ks)
                    if args.gpu:
                        rcv=ResidentFourier(h,p);got,_=rcv.run_io(w)
                        assert np.array_equal(got,want);rcv.close();checks+=len(ks)
    if args.gpu:h.close()
    print("PASS",checks,"spectral delta comparisons; GPU requested:",args.gpu)
if __name__=="__main__":main()
