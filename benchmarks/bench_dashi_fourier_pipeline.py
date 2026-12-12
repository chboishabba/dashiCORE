"""Local-only bounded resident throughput benchmark, not a VkFFT comparison."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import deque
import numpy as np
from gpu_dashi_fourier_plan import compile_plan,rust_schedule
from gpu_dashi_fourier_resident import FourierPipeline
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
from check_dashi_fourier_native import compare

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True)
    ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--n",type=int,default=19683)
    ap.add_argument("--slots",type=int,nargs="+",default=[1,2,3])
    ap.add_argument("--batches",type=int,default=24)
    ap.add_argument("--fp64",action="store_true")
    ap.add_argument("--inverse",action="store_true")
    ap.add_argument("--workspace-mib",type=int,default=256)
    args=ap.parse_args()
    if args.batches<1 or args.workspace_mib<1:raise ValueError("positive workload required")
    dtype=np.complex128 if args.fp64 else np.complex64
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=args.fp64))
    p=compile_plan(args.n,args.inverse,dtype,lambda n,i:rust_schedule(args.rust,n,i),
                   workspace_limit=args.workspace_mib<<20)
    rng=np.random.default_rng(369)
    # Bounded host inputs: one deterministic fixture per batch generated outside timing.
    # Refuse an oversized fixture campaign rather than silently exhaust host memory.
    if args.batches*args.n*np.dtype(dtype).itemsize>256<<20:raise ValueError("host fixture budget")
    xs=[(rng.normal(size=args.n)+1j*rng.normal(size=args.n)).astype(dtype) for _ in range(args.batches)]
    for slots in args.slots:
        start=time.perf_counter()
        engine=FourierPipeline(h,p,slots,args.workspace_mib<<20)
        setup=(time.perf_counter()-start)*1000
        # Independent correctness before measured campaign.
        for x in xs[:min(slots,len(xs))]:
            t=engine.submit(x);y,_=engine.retire(t);compare(p,x,y)
        pending=deque();last=[]
        # Check every output, but exclude CPU reference computation from timing.
        start=time.perf_counter()
        for i,x in enumerate(xs):
            if len(pending)==slots:
                j,t=pending.popleft();y,_=engine.retire(t);last.append((j,y))
            pending.append((i,engine.submit(x)))
        while pending:
            j,t=pending.popleft();y,_=engine.retire(t);last.append((j,y))
        elapsed=time.perf_counter()-start
        worst=max(compare(p,xs[i],y) for i,y in last)
        print(json.dumps({"n":p.n,"dtype":str(p.dtype),"inverse":p.inverse,"slots":slots,
            "batches":len(xs),"setup_ms":setup,"end_to_end_ms":elapsed*1000,
            "transforms_per_s":len(xs)/elapsed,"workspace_payload_bytes":engine.workspace_payload_bytes,
            "max_relative_l2":worst,"dispatches_per_transform":len(p.ops),
            "submissions_per_transform":1,"backend":"vulkan","timing":"host wall",
            "same_queue":True}),flush=True)
        engine.close()
    h.close()
if __name__=="__main__":main()
