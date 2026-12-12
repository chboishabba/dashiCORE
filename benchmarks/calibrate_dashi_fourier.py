"""Bounded same-device measured selection of joint schedules; local only."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from statistics import median
import numpy as np
from gpu_dashi_joint_plan import candidates,compile_joint,Weights
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig,vk
from check_dashi_fourier_native import compare
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True);ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--n",type=int,nargs="+",default=[729,4096,19683,65536])
    ap.add_argument("--keep",type=int,default=4);ap.add_argument("--repeats",type=int,default=5);ap.add_argument("--fp64",action="store_true")
    args=ap.parse_args()
    if not 3<=args.repeats<=32:raise ValueError("bounded repetitions")
    dtype=np.complex128 if args.fp64 else np.complex64
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=args.fp64))
    props=vk.vkGetPhysicalDeviceProperties(h.physical_device)
    rng=np.random.default_rng(369)
    for n in args.n:
        x=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(dtype)
        for inv in (False,True):
            rows=[]
            for proxy,groups in candidates(n,dtype,keep=args.keep):
                start=time.perf_counter();p=compile_joint(n,inv,dtype,args.rust,groups);r=ResidentFourier(h,p)
                setup=(time.perf_counter()-start)*1000;times=[];errors=[]
                for i in range(args.repeats+1):
                    r.upload(x);t=r.execute();y,_=r.download();e=compare(p,x,y)
                    if i:times.append(t);errors.append(e)
                r.close()
                rows.append(dict(groups=groups,proxy=proxy,setup_ms=setup,compute_wall_ms=median(times),max_relative_l2=max(errors)))
            print(json.dumps(dict(n=n,inverse=inv,dtype=str(np.dtype(dtype)),device_index=args.device,
                vendor=int(props.vendorID),device=int(props.deviceID),driver=int(props.driverVersion),
                api=int(props.apiVersion),winner=min(rows,key=lambda v:v["compute_wall_ms"]),candidates=rows,
                measurement="submit-to-fence wall; not GPU timestamp"),default=str),flush=True)
    h.close()
if __name__=="__main__":main()
