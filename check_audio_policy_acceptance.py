"""Matched resident audio policies, using existing admitted owners.
Only the explicitly invoked physical gate creates a device. No GPU fallback.
Reference tolerance is a synthetic benchmark contract, not calibration.
"""
import json,subprocess,tempfile,time
from pathlib import Path
from statistics import median
import numpy as np
from gpu_dashi_audio_bridge import load_dictionary,bounded_frame_bytes,RustBoundedFitProcess
from gpu_dashi_audio_nested import NestedChart,ResidentNestedAudio,adaptive_frame
from gpu_dashi_audio_projection import compile_audio_projection,ResidentAudioProjection
from gpu_dashi_audio_sparse import compile_sparse_audio,ResidentSparseAudioProjection
from gpu_dashi_fourier_plan import rust_schedule

def prepare(binary,n,path):
    start=time.perf_counter()
    with path.open("wb") as f:
        subprocess.run([binary,"prepare","48000",str(n)],stdout=f,check=True,timeout=90)
    return (time.perf_counter()-start)*1000

def reference(rows,x):
    from scipy.optimize import nnls
    from native_reference_mask import exact_masks
    y=np.abs(np.fft.rfft(x));q=float(y@y);fits=[]
    for a in np.split(rows,2):
        v,res=nnls(a.T,y)
        chroma=np.bincount(np.arange(40,85)%12,weights=v,minlength=12)
        fits.append((res**2/2,exact_masks(chroma),not np.any(chroma)))
    best=min(f[0] for f in fits)
    retained=[f for f in fits if f[0]<=best+1e-12*max(1.,q)]
    return y,q,set().union(*(f[1] for f in retained)),any(f[2] for f in retained)

def fixture(n):
    t=np.arange(n)/48000;win=np.hanning(n);rng=np.random.default_rng(369)
    out=[np.zeros(n),.5*np.cos(2*np.pi*220*t)]
    for root in (48,52,57):
        for shape in ((0,4,7),(0,3,7,9)):
            for decay,fund in ((1.2,1.),(.45,.18)):
                x=np.zeros(n)
                for p in (root+d for d in shape):
                    f=440*2**((p-69)/12)
                    for h in range(1,7):
                        x+=.06*(fund if h==1 else h**(-decay))*np.cos(2*np.pi*f*h*t+rng.uniform(0,2*np.pi))
                out.append(x)
    return [x*win for x in out]

def native_host(binary,n=1024):
    """Exercise actual Rust wire protocol without Vulkan."""
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"dictionary.bin";prepare(binary,n,path)
        _,_,rows,_=load_dictionary(path);chart=NestedChart(rows)
        x=fixture(n)[2];y=np.abs(np.fft.rfft(x));q=float(y@y);z=rows@y
        f=RustBoundedFitProcess(binary,path,chart)
        try:
            a=f(bounded_frame_bytes(n,z*.9,np.zeros(90),z*.2,(0.,q*2)))
            b=f(bounded_frame_bytes(n,z,np.zeros(90),np.full(90,1e-10),(q,q)))
            assert a["end_sample"]==b["end_sample"]==n
            assert all(v<=w+1e-12 for v,w in zip(b["projection_widths"],a["projection_widths"]))
            try:f(bounded_frame_bytes(n,z+10,np.zeros(90),np.zeros(90),(q,q)))
            except RuntimeError:pass
            else:raise AssertionError("contradictory same-frame revision accepted")
        finally:f.close()
    print(json.dumps({"native_host_revision":"PASS","gpu":False}),flush=True)

def compare(args):
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    if not args.rust or not args.fit:raise ValueError("native schedule and Rust fit binaries required")
    for n in args.sizes:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"dictionary.bin";prepare_ms=prepare(args.fit,n,path)
            _,_,rows,digest=load_dictionary(path)
            start=time.perf_counter();chart=NestedChart(rows);chart_ms=(time.perf_counter()-start)*1000
            schedule=lambda m,i:rust_schedule(args.rust,m,i)
            frames=fixture(n)[:args.repeats+1]
            refs=[reference(rows,x) for x in frames]
            h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=True))
            # Sequential policies, same device and dictionary. Do not close
            # or reset an uncertain owner on exception; fail out immediately.
            for policy in ("dense","fixed64","uniform","width","costed"):
                start=time.perf_counter()
                if policy=="dense":
                    plan=compile_audio_projection(n,np.complex128,schedule,rows)
                    owner=ResidentAudioProjection(h,plan)
                elif policy=="fixed64":
                    compiled=compile_sparse_audio(n,np.complex128,schedule,rows,min(64,chart.bins))
                    owner=ResidentSparseAudioProjection(h,compiled)
                else:owner=ResidentNestedAudio(h,chart,schedule)
                fit=RustBoundedFitProcess(args.fit,path,chart);setup_ms=(time.perf_counter()-start)*1000
                records=[]
                for rep,(x,(y,qref,masks,silence)) in enumerate(zip(frames,refs)):
                    end=(rep+1)*n
                    # Check the actual sparse head against its literal support.
                    # Precompute all reference heads outside the frame timer.
                    heads=[]
                    for k in chart.levels:
                        ix=chart.rank[:,:k];heads.append((np.take_along_axis(rows,ix,axis=1)*y[ix]).sum(axis=1))
                    heads=np.array(heads)
                    tol=1e-9*max(1.,np.sqrt(qref));qtol=1e-9*max(1.,qref)
                    def band(head,q,levels):
                        want=heads[np.tile(levels,2),np.arange(90)]
                        if np.max(abs(head-want))>tol or abs(q-qref)>qtol:
                            raise RuntimeError("projection reference mismatch")
                        return np.full(90,tol),(max(0.,q-qtol),q+qtol)
                    start=time.perf_counter()
                    if policy=="dense":
                        head,q,_=owner.project(x);e,energy=band(head,q,[len(chart.levels)-1]*45)
                        last=fit(bounded_frame_bytes(end,head,np.zeros(90),e,energy))
                        entries=chart.bins*45;queries=1
                    elif policy=="fixed64":
                        head,q,tail,_=owner.project_head(x)
                        k=compiled.retained_per_row
                        ix=chart.rank[:,:k];want=(np.take_along_axis(rows,ix,axis=1)*y[ix]).sum(axis=1)
                        if np.max(abs(head-want))>tol or abs(q-qref)>qtol:raise RuntimeError("fixed projection mismatch")
                        e=np.full(90,tol);energy=(max(0.,q-qtol),q+qtol)
                        last=fit(bounded_frame_bytes(end,head,tail,e,energy))
                        entries=compiled.plan.ops[-1].params[3];queries=1
                    else:
                        last,_,_,reason=adaptive_frame(owner,x,end,fit,band,policy=policy,batch_pairs=8 if policy=="width" else 45)
                        entries=owner.metrics["paired_entries_acquired"];queries=owner.metrics["query_submissions"]
                    wall=(time.perf_counter()-start)*1000
                    if not masks.issubset(set(last["possible_masks"])) or silence and not last["silence_possible"]:
                        raise RuntimeError("reference winner excluded")
                    row={"wall_ms":wall,"entries":int(entries),"queries":int(queries),
                         "determined":last["model_mask_determined"],"masks":len(last["possible_masks"])}
                    if policy not in ("dense","fixed64"):row.update(owner.metrics);row["stop"]=reason
                    records.append(row)
                fit.close();owner.close()
                # First frame cold; retain it separately. Same order in every policy.
                print(json.dumps({"n":n,"policy":policy,"dictionary_sha256":digest,
                    "prepare_ms":prepare_ms,"chart_ms":chart_ms,"setup_ms":setup_ms,
                    "cold":records[0],"warm_median_wall_ms":median(v["wall_ms"] for v in records[1:]),
                    "frames":records,"status":"PASS","reference":"SciPy NNLS / NumPy rFFT synthetic"}),flush=True)
            h.close()
