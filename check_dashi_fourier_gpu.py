"""Actual local Vulkan acceptance, no CPU backend substitution.

CPU reference and local-only/fused controls are separate. Run on target only
after rebuilding Rust and GLSL tooling; optional FP64 explicitly admitted.
"""
import argparse,json
from collections import deque
import numpy as np
from gpu_dashi_fourier_plan import compile_plan,rust_schedule
from gpu_dashi_fourier_resident import ResidentFourier,FourierPipeline
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
from check_dashi_fourier_native import compare

def refuses(fn):
    try:fn()
    except (RuntimeError,ValueError):return
    raise AssertionError("invalid resource or ticket transition accepted")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True)
    ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--fp64",action="store_true")
    ap.add_argument("--sizes",type=int,nargs="+",default=[1,2,3,5,6,9,17,27,54,81,127,243,729,1009,4096,19683,65536])
    args=ap.parse_args()
    dtype=np.complex128 if args.fp64 else np.complex64
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=args.fp64))
    schedule=lambda n,i:rust_schedule(args.rust,n,i)
    rng=np.random.default_rng(369);checks=0;worst=0.;refusals=0
    for n in args.sizes:
        for inverse in (False,True):
            x=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(dtype)
            for fuse,global_fusion in ((False,False),(True,False),(True,True)):
                p=compile_plan(n,inverse,dtype,schedule,fuse=fuse,global_fusion=global_fusion)
                r=ResidentFourier(h,p)
                r.upload(x);r.execute();y,_=r.download()
                worst=max(worst,compare(p,x,y));checks+=1
                r.submit_io(x)
                refuses(lambda:r.upload(x));refusals+=1
                refuses(r.close);refusals+=1
                y,_=r.retire_io()
                worst=max(worst,compare(p,x,y));checks+=1
                r.close()
            # Distinct inputs must survive the two outstanding submissions.
            p=compile_plan(n,inverse,dtype,schedule)
            x2=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(dtype)
            pool=FourierPipeline(h,p,slots=2)
            assert pool.slots[0]._metadata is pool.slots[1]._metadata
            assert pool.slots[0]._borrowers==1
            assert pool.workspace_payload_bytes==6*p.capacity*p.dtype.itemsize+2*p.metadata_bytes
            refuses(pool.slots[0].close);refusals+=1
            t0=pool.submit(x);t1=pool.submit(x2)
            refuses(lambda:pool.submit(x));refusals+=1
            refuses(pool.close);refusals+=1
            refuses(lambda:pool.retire(-1));refusals+=1
            # Retire later ticket first: earlier slot still not reusable until read.
            y2,_=pool.retire(t1);worst=max(worst,compare(p,x2,y2));checks+=1
            refuses(lambda:pool.retire(t1));refusals+=1
            t2=pool.submit(x2)
            y0,_=pool.retire(t0);worst=max(worst,compare(p,x,y0));checks+=1
            y2,_=pool.retire(t2);worst=max(worst,compare(p,x2,y2));checks+=1
            pool.close()
        print(json.dumps({"n":n,"dtype":str(np.dtype(dtype)),"checks_so_far":checks,
                         "refusals_so_far":refusals,"max_relative_l2":worst}),flush=True)
    h.close()
    print(json.dumps({"status":"PASS","checks":checks,"refusals":refusals,"max_relative_l2":worst,
                      "backend":"vulkan","dtype":str(np.dtype(dtype))}),flush=True)
if __name__=="__main__":main()
