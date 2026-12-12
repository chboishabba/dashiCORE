"""Strict matched conventional FFT benchmark, same shared physical device.

Run local only. Host preparation, GPU submit-to-fence and transfers separately.
FP64 and shared-generation admission require binding v4; no physical acceptance implied.
"""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from statistics import median
import numpy as np
from gpu_dashi_fourier_plan import compile_plan,prepare_native_plan,rust_schedule
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig,vk
from gpu_vkfft_adapter import VkFFTExecutor
from check_dashi_fourier_native import compare

def ms(fn,*a,**kw):
    start=time.perf_counter();out=fn(*a,**kw)
    return out,(time.perf_counter()-start)*1000

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True)
    ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--sizes",type=int,nargs="+",default=[27,729,1009,4096,19683,65536,262144])
    ap.add_argument("--repeats",type=int,default=7)
    ap.add_argument("--unfused",action="store_true",help="disable LDS stage fusion")
    ap.add_argument("--local-fusion",action="store_true",help="use initial contiguous LDS fusion only")
    ap.add_argument("--fp64",action="store_true")
    ap.add_argument("--prime-algorithm",choices=("auto","bluestein","rader"),default="auto")
    ap.add_argument("--host-kernel-setup",action="store_true",help="explicit legacy setup control")
    ap.add_argument("--gpu-timestamps",action="store_true",help="strict same-queue TOP/BOTTOM timestamps")
    args=ap.parse_args()
    if args.repeats<3:raise ValueError("at least three repeats")
    dtype=np.complex128 if args.fp64 else np.complex64
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=args.fp64))
    props=vk.vkGetPhysicalDeviceProperties(h.physical_device)
    rng=np.random.default_rng(369)
    # Intentionally no automatic fallback/cleanup on uncertain GPU retirement:
    # failed process emits no successful benchmark result.
    v=VkFFTExecutor(handles=h,fft_backend="vkfft-vulkan",strict=True,timing_enabled=args.gpu_timestamps)
    for n in args.sizes:
        x=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(dtype)
        for inv in (False,True):
            compiler=compile_plan if args.host_kernel_setup else lambda *a,**kw:prepare_native_plan(h,*a,**kw)
            p,compile_ms=ms(compiler,n,inv,dtype,lambda n,i:rust_schedule(args.rust,n,i),fuse=not args.unfused,global_fusion=not args.local_fusion,prime_algorithm=args.prime_algorithm)
            d=ResidentFourier(h,p,timing=args.gpu_timestamps)
            arr=x # literal 1D VkFFT plan, not a two-axis singleton shape
            vp,v_setup=ms(v._get_plan,arr,"ifft" if inv else "fft")
            if vp is None or vp.backend!="vulkan" or vp.key.dtype!=np.dtype(dtype):
                raise RuntimeError("incorrect comparator backend or precision")
            dt=[];vt=[];du=[];vu=[];dd=[];vd=[];dw=[];vw=[];dg=[];vg=[]
            for rep in range(args.repeats+1):
                _,u=ms(d.upload,x); _,t=ms(d.execute); (got,_),r=ms(d.download)
                # Explicit comparator phases, same input and output on every repetition.
                try:
                    _,u2=ms(v._upload,arr,vp);_,t2=ms(v._run_vkfft,vp,inverse=inv)
                    got2,r2=ms(v._download,vp,arr.shape,arr.dtype)
                except BaseException:
                    v._poison_strict();raise
                e=compare(p,x,got);e2=compare(p,x,got2.ravel())
                if rep:
                    dt.append(t);vt.append(t2);du.append(u);vu.append(u2);dd.append(r);vd.append(r2)
                    dw.append(u+t+r);vw.append(u2+t2+r2)
                    if args.gpu_timestamps:
                        if d.last_gpu_ms is None:raise RuntimeError("DASHI timestamp unavailable")
                        dg.append(d.last_gpu_ms);vg.append(v.get_last_timings()["vkfft_gpu_time_ms"])
            print(json.dumps({"n":n,"inverse":inv,"algorithm":p.algorithm,"dtype":str(np.dtype(dtype)),
                "device":args.device,"vendor_id":int(props.vendorID),"device_id":int(props.deviceID),"driver_version":int(props.driverVersion),"fused_stages":sum(op.kind in ("fused","tiled") for op in p.ops),"global_tiled_groups":sum(op.kind=="tiled" for op in p.ops),"dispatches":len(p.ops),"fusion_enabled":not args.unfused,"dashi_setup_ms":compile_ms+d.setup_ms,"vkfft_setup_ms":v_setup,
                "dashi_compute_submit_wall_ms":median(dt),"vkfft_compute_submit_wall_ms":median(vt),
                "dashi_upload_ms":median(du),"vkfft_upload_ms":median(vu),
                "dashi_download_ms":median(dd),"vkfft_download_ms":median(vd),
                "dashi_total_ms":median(dw),"vkfft_total_ms":median(vw),
                "dashi_relative_l2_last":e,"vkfft_relative_l2_last":e2,
                "repeats":args.repeats,"backend":"vulkan","vkfft_temp":"library-managed", "dashi_gpu_ms":median(dg) if dg else None,"vkfft_gpu_ms":median(vg) if vg else None,"timing":"same-queue TOP/BOTTOM GPU timestamps and host wall" if args.gpu_timestamps else "host wall; no GPU timestamp claim"}),flush=True)
            d.close()
            v.close() # release baseline per case, no cumulative unbounded plan cache
    h.close()
if __name__=="__main__":main()
