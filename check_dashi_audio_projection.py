"""Host-only audio graph admission and optional strict physical acceptance.

No GPU is touched unless --execute-gpu is explicitly supplied on an
operationally admitted target. This flag is NOT a hardware admission receipt.
"""
import argparse,dataclasses,hashlib,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from gpu_dashi_audio_projection import compile_audio_projection,pack_pcm,unpack_statistics,validate_audio_plan
from gpu_dashi_fourier_plan import readonly,dispatch_groups,rust_schedule
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_metadata_admission import check_fp_metadata
from gpu_dashi_audio_bridge import load_dictionary,frame_bytes

def fixture_schedule(n,inverse):
    # Host-only manifest oracle, not runtime or GPU FFT implementation.
    q=n;radices=[]
    for r in (2,3,5,7,11,13):
        while q%r==0:radices.append(r);q//=r
    if q!=1:raise ValueError("fixture unsupported")
    span=1;rem=np.arange(n,dtype=np.uint32);g=np.zeros(n,dtype=np.uint32);stages=[]
    for r in radices:
        span*=r;g=g*r+rem%r;rem//=r;stages.append((n,span,r,int(inverse and span==n)))
    return {"gather":g,"stages":stages}

def host_checks():
    rng=np.random.default_rng(369);checks=refusals=0
    def refuse(fn):
        nonlocal refusals
        try:fn()
        except (ValueError,RuntimeError,TypeError):refusals+=1;return
        raise AssertionError("invalid audio graph accepted")
    for dtype in (np.dtype("complex64"),np.dtype("complex128")):
        real=np.float32 if dtype.itemsize==8 else np.float64
        for n in (2,4,6,18,128,1024,16384):
            for count in (1,2,3,45,90):
                rows=rng.random((count,n//2+1));rows/=np.linalg.norm(rows,axis=1,keepdims=True);rows=rows.astype(real)
                p=compile_audio_projection(n,dtype,fixture_schedule,rows)
                w=dtype.itemsize//4
                routes=tuple((i%2,(i+1)%2,-1) for i in range(len(p.ops)))
                check_flow(p.ops,routes,{0:p.n*w},len(p.ops)%2,p.result_n*w,w,False)
                assert all(check_fp_metadata(o,dtype,set()) for o in p.ops)
                assert dispatch_groups(p.ops[-1])==p.result_n
                x=rng.uniform(-1,1,n).astype(real);packed=pack_pcm(x,p)
                assert np.array_equal(packed.real,x[::2]) and np.array_equal(packed.imag,x[1::2])
                v=np.arange(2*p.result_n,dtype=real);v[count+1:]=0
                out=np.empty(p.result_n,dtype=dtype);out.real=v[::2];out.imag=v[1::2]
                z,q=unpack_statistics(out,p)
                assert np.array_equal(z,v[:count]) and q==v[count]
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,inverse=True)))
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-1])))
                a,b=p.ops[-2:];bad=b.table.copy();bad[0]=-1
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-1]+(dataclasses.replace(b,table=readonly(bad)),))))
                bad=a.table.copy();bad[0]=0
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-2]+(dataclasses.replace(a,table=readonly(bad)),b))))
                refuse(lambda:compile_audio_projection(n,dtype,fixture_schedule,rows,workspace_limit=1))
                if p.n>1:
                    first=p.ops[0];g=first.phase.copy();g[0]^=np.uint32(1)
                    refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=(dataclasses.replace(first,phase=readonly(g)),)+p.ops[1:])))
                checks+=1
    print(json.dumps({"host_plans":checks,"refusals":refusals,"gpu":False}),flush=True)

def sparse_host_checks():
    from gpu_dashi_audio_sparse import compile_sparse_audio
    rng=np.random.default_rng(369);passed=refused=0
    def refuse(fn):
        nonlocal refused
        try:fn()
        except (ValueError,RuntimeError):refused+=1;return
        raise AssertionError("invalid sparse graph admitted")
    for dtype in (np.dtype("complex64"),np.dtype("complex128")):
        real=np.float32 if dtype.itemsize==8 else np.float64
        for n in (4,18,128,1024,16384):
            for keep in (1,min(8,n//2+1),min(64,n//2+1),n//2+1):
                a=rng.random((90,n//2+1));a/=np.linalg.norm(a,axis=1,keepdims=True);a=a.astype(real)
                s=compile_sparse_audio(n,dtype,fixture_schedule,a,keep);p=s.plan;b=p.ops[-1]
                bins,rows,pairs,entries=b.params
                offsets=b.phase[:pairs+1];ix=b.phase[pairs+1:]
                restored=np.zeros_like(a)
                for j in range(rows):
                    lo,hi=map(int,offsets[j//2:j//2+2])
                    restored[s.order[j],ix[lo:hi]]=b.table[lo:hi].imag if j%2 else b.table[lo:hi].real
                assert np.all(restored<=a)
                assert np.all(np.linalg.norm((a-restored).astype(np.float64),axis=1)[list(s.order)]<=np.array(s.tail)+1e-15)
                if keep==bins:assert np.array_equal(a,restored) and not any(s.tail)
                w=dtype.itemsize//4
                check_flow(p.ops,tuple((i%2,(i+1)%2,-1) for i in range(len(p.ops))),{0:p.n*w},len(p.ops)%2,p.result_n*w,w,False)
                bad=b.phase.copy();bad[0]=1
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-1]+(dataclasses.replace(b,phase=readonly(bad)),))))
                bad=b.phase.copy();bad[pairs+1]=bins
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-1]+(dataclasses.replace(b,phase=readonly(bad)),))))
                bad=b.table.copy();bad[0]=-1
                refuse(lambda:validate_audio_plan(dataclasses.replace(p,ops=p.ops[:-1]+(dataclasses.replace(b,table=readonly(bad)),))))
                passed+=1
    print(json.dumps({"sparse_host_plans":passed,"sparse_refusals":refused,"gpu":False}),flush=True)

def nested_host_checks():
    from gpu_dashi_audio_nested import NestedChart,validate_audio_binding
    from gpu_dashi_audio_projection import compile_audio_magnitude
    from types import SimpleNamespace
    rng=np.random.default_rng(369);cases=0
    for dtype in (np.dtype("complex64"),np.dtype("complex128")):
        real=np.float32 if dtype.itemsize==8 else np.float64
        for n in (4,18,128,1024,16384):
            a=rng.random((10,n//2+1));a/=np.linalg.norm(a,axis=1,keepdims=True);a=a.astype(real)
            c=NestedChart(a,(2,4,16,64))
            parent=compile_audio_magnitude(n,dtype,fixture_schedule)
            w=dtype.itemsize//4
            check_flow(parent.ops,tuple((i%2,(i+1)%2,-1) for i in range(len(parent.ops))),{0:parent.n*w},len(parent.ops)%2,parent.result_n*w,w,False)
            owner=SimpleNamespace(p=parent,final=len(parent.ops)%2)
            cumulative=np.zeros_like(a)
            for level in range(len(c.levels)):
                groups=[tuple(range(c.pairs))] if level==0 else [(j,) for j in range(c.pairs)]
                for pairs in groups:
                    p=c.query(level,pairs,initial=level==0);b=p.ops[0]
                    validate_audio_binding(p,{(0,0):(owner,owner.final,p.n*dtype.itemsize)})
                    check_flow(p.ops,((0,1,-1),),{},1,p.result_n*w,w,False,{(0,0):(("parent",owner.final),p.n*w)})
                    offsets=b.phase[:c.pairs+2];idx=b.phase[c.pairs+2:]
                    for j in range(c.rows):
                        lo,hi=map(int,offsets[j//2:j//2+2])
                        v=b.table[lo:hi].imag if j%2 else b.table[lo:hi].real
                        row=c.order[j]
                        assert not np.any((cumulative[row,idx[lo:hi]]!=0)&(v!=0))
                        cumulative[row,idx[lo:hi]]+=v
                    cases+=1
                assert np.all(cumulative<=a)
                assert np.all(np.linalg.norm((a-cumulative).astype(np.float64),axis=1)<=c.tail[level]+1e-12)
            assert np.array_equal(cumulative,a)
    print(json.dumps({"nested_host_queries":cases,"gpu":False}),flush=True)

def packed_readback(z):
    # Explicit comparator postprocessing: same packed transform and output
    # features, not a claim that VkFFT lacks its own real/resident path.
    m=len(z);k=np.arange(m+1);a=z[k%m];b=z[(-k)%m].conj()
    w=np.exp(-1j*np.pi*k/m).astype(z.dtype);w[0]=1;w[-1]=-1
    return np.abs((a+b-1j*w*(a-b))*.5)

def gpu_checks(args):
    from gpu_dashi_audio_projection import ResidentAudioProjection
    from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
    from gpu_vkfft_adapter import VkFFTExecutor
    from statistics import median
    if not args.rust or not args.fit:raise ValueError("native schedule and projected Rust binaries required")
    rng=np.random.default_rng(369)
    for n in args.sizes:
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"dictionary.bin"
            start=time.perf_counter()
            with file.open("wb") as f:subprocess.run([args.fit,"prepare","48000",str(n)],stdout=f,check=True,timeout=90)
            prepare_ms=(time.perf_counter()-start)*1000
            rate,nn,rows,digest=load_dictionary(file);assert rate==48000 and nn==n
            h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device,shader_float64=True))
            start=time.perf_counter()
            plan=compile_audio_projection(n,np.complex128,lambda n,i:rust_schedule(args.rust,n,i),rows)
            owner=ResidentAudioProjection(h,plan);setup_ms=(time.perf_counter()-start)*1000
            baseline=VkFFTExecutor(handles=h,fft_backend="vkfft-vulkan",strict=True,timing_enabled=False)
            window=np.hanning(n);t=np.arange(n)/rate
            def pcm(rep):
                if rep==0:return np.zeros(n)
                if rep==1:return .5*np.cos(2*np.pi*220*t)
                if rep==2:return sum(.2*np.cos(2*np.pi*f*t) for f in (261.6256,329.6276,391.9954))
                return rng.uniform(-1,1,n)
            dms=[];vms=[];maxerr=0.;frames=[];reference=[]
            for rep in range(args.repeats+1):
                x=pcm(rep)*window
                start=time.perf_counter();z,q,_=owner.project(x);dm=(time.perf_counter()-start)*1000
                start=time.perf_counter();arr=pack_pcm(x,plan)
                vp=baseline._get_plan(arr,"fft")
                if vp is None or vp.backend!="vulkan" or vp.key.dtype!=arr.dtype:raise RuntimeError("strict comparator contract")
                try:
                    baseline._upload(arr,vp);baseline._run_vkfft(vp,inverse=False)
                    got=baseline._download(vp,arr.shape,arr.dtype)
                except BaseException:
                    baseline._poison_strict();raise
                y=packed_readback(got);zz=rows@y;qq=float(y@y);vm=(time.perf_counter()-start)*1000
                ref=np.abs(np.fft.rfft(x));want=np.r_[rows@ref,ref@ref]
                for actual in (np.r_[z,q],np.r_[zz,qq]):
                    err=float(np.max(abs(actual-want)/np.maximum(1,abs(want))))
                    if err>1e-9:raise RuntimeError("audio statistics tolerance exceeded")
                    maxerr=max(maxerr,err)
                end=(rep+1)*n;frames.append(frame_bytes(end,z,q));reference.append(frame_bytes(end,want[:-1],float(want[-1])))
                if rep:dms.append(dm);vms.append(vm)
            owner.close();baseline.close();h.close()
            assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
            def fit(raw):
                run=subprocess.run([args.fit,"fit",str(file)],input=b"".join(raw),capture_output=True,check=True,timeout=90)
                return [json.loads(line) for line in run.stdout.splitlines()]
            actual=fit(frames);ref=fit(reference);assert len(actual)==len(ref)==len(frames)
            for a,b in zip(actual,ref):
                assert a["end_sample"]==b["end_sample"]
                # Family/label parity is a separate consumer acceptance, not
                # implied by projection accuracy near a score tie.
                if a["selected_family"]!=b["selected_family"]:raise RuntimeError("family parity failure")
                if [(c["root_pc"],c["quality"]) for c in a["chord_candidates"]]!=[(c["root_pc"],c["quality"]) for c in b["chord_candidates"]]:
                    raise RuntimeError("chord label parity failure")
                if not np.allclose(a["chroma"],b["chroma"],rtol=1e-7,atol=1e-7):raise RuntimeError("chroma parity failure")
            print(json.dumps({"n":n,"dictionary_sha256":digest,"prepare_ms":prepare_ms,
                "dashi_setup_ms":setup_ms,"dashi_stats_wall_ms":median(dms),
                "vkfft_plus_host_stats_wall_ms":median(vms),"max_scaled_stats_error":maxerr,
                "frame_count":len(actual),"output_scalar_slots":2*plan.result_n,
                "backend":"strict Vulkan FP64","status":"PASS"}),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute-gpu",action="store_true")
    ap.add_argument("--compare-adaptive",action="store_true")
    ap.add_argument("--native-host",action="store_true")
    ap.add_argument("--rust");ap.add_argument("--fit");ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--sizes",type=int,nargs="+",default=[4096,8192,16384])
    ap.add_argument("--repeats",type=int,default=8);args=ap.parse_args()
    if not 3<=args.repeats<=32 or any(n<4 or n>65536 or n%2 for n in args.sizes):raise ValueError("fixture budget")
    host_checks();sparse_host_checks();nested_host_checks()
    if args.native_host:
        if not args.fit:raise ValueError("native Rust binary required")
        from check_audio_policy_acceptance import native_host
        native_host(args.fit)
    if args.compare_adaptive and not args.execute_gpu:raise ValueError("physical adaptive comparison requires explicit --execute-gpu and operational admission")
    if args.execute_gpu:
        if args.compare_adaptive:
            from check_audio_policy_acceptance import compare
            compare(args)
        else:gpu_checks(args)
if __name__=="__main__":main()
