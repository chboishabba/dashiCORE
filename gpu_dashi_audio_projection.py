"""Resident audio projection plan, using the original Fourier owner.

No CPU FFT or fit fallback. Caller supplies exact normalized dictionary rows
in the same order and effective precision as the downstream receiver.
Input is already windowed real PCM; no capture permission is acquired.
"""
import hashlib
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,compile_plan,phase_table,smooth,unpack_rank16,validate_schedule

def _need(ok,msg):
    if not ok:raise ValueError(msg)

def compile_audio_projection(n,dtype,schedule,columns,workspace_limit=256<<20):
    dtype=np.dtype(dtype)
    _need(dtype in (np.dtype("complex64"),np.dtype("complex128")),"audio precision")
    _need(type(n) is int and 2<=n<=65536 and n%2==0,"even audio length")
    real=np.dtype("float32" if dtype==np.dtype("complex64") else "float64")
    a=np.asarray(columns)
    bins=n//2+1
    _need(a.ndim==2 and a.dtype==real and 1<=a.shape[0]<=512 and a.shape[1]==bins,
          "explicit dictionary shape/precision")
    rows=a.shape[0];pairs=(rows+2)//2
    _need(rows*bins<=8_388_736,"audio dictionary budget")
    _need(np.all(np.isfinite(a)) and np.all(a>=0),"audio nonnegative finite dictionary")
    _need(np.allclose(np.sum(a.astype(np.float64)**2,axis=1),1.,rtol=2e-6 if real.itemsize==4 else 1e-12,atol=0.),
          "normalized dictionary required")
    # Exact caller row values, no second normalization.
    w=np.zeros((pairs,bins),dtype=dtype)
    for j,row in enumerate(a):
        if j%2:w[j//2].imag=row
        else:w[j//2].real=row
    _need(smooth(n//2),"audio packed plan requires smooth half length")
    base=compile_plan(n//2,False,dtype,schedule,workspace_limit)
    _need(base.algorithm=="mixed-radix","audio packed plan requires smooth half length")
    roots=phase_table(n,-1,dtype)[:bins].copy()
    roots[0]=1;roots[-1]=-1
    ops=base.ops+(Op("audio_magnitude",bins,(n//2,bins,0,0),readonly(roots)),
                  Op("audio_project",pairs,(bins,rows,pairs,0),readonly(w.ravel())))
    p=NativePlan(n//2,dtype,False,ops,"audio-projection",output_n=pairs)
    _need(3*p.capacity*dtype.itemsize+2*p.metadata_bytes<=workspace_limit,"audio workspace budget")
    validate_audio_plan(p)
    return p

def compile_audio_magnitude(n,dtype,schedule,workspace_limit=256<<20):
    dtype=np.dtype(dtype)
    _need(dtype in (np.dtype("complex64"),np.dtype("complex128")) and
          type(n) is int and 2<=n<=65536 and n%2==0 and smooth(n//2),"audio cache geometry")
    base=compile_plan(n//2,False,dtype,schedule,workspace_limit)
    bins=n//2+1;roots=phase_table(n,-1,dtype)[:bins].copy();roots[0]=1;roots[-1]=-1
    p=NativePlan(n//2,dtype,False,base.ops+(Op("audio_magnitude",bins,(n//2,bins,0,0),readonly(roots)),),
                 "audio-magnitude-cache",output_n=bins)
    _need(3*p.capacity*dtype.itemsize+2*p.metadata_bytes<=workspace_limit,"audio cache workspace")
    validate_audio_plan(p)
    return p

def validate_audio_plan(p):
    from gpu_dashi_descriptor_admission import fp_spans
    from gpu_dashi_metadata_admission import check_fp_metadata
    audio=any(op.kind in ("audio_magnitude","audio_project","audio_sparse_project","audio_delta_project") for op in p.ops)
    if p.algorithm=="audio-delta-query":
        _need(not p.inverse and p.modulus is None and len(p.ops)==1 and
              p.dtype in (np.dtype("complex64"),np.dtype("complex128")),"audio query contract")
        b=p.ops[0]
        _need(b.kind in ("audio_sparse_project","audio_delta_project") and
              b.params[0]==p.n and b.n==p.result_n,"audio query extents")
        fp_spans(b.kind,b.params,b.n,b.table,b.phase,p.dtype.itemsize//4)
        _need(check_fp_metadata(b,p.dtype,set()),"unadmitted audio query")
        return
    if not audio and p.algorithm not in ("audio-projection","audio-magnitude-cache"):return
    cache=p.algorithm=="audio-magnitude-cache"
    _need(audio and p.algorithm in ("audio-projection","audio-magnitude-cache") and not p.inverse and p.modulus is None
          and p.dtype in (np.dtype("complex64"),np.dtype("complex128"))
          and 1<=p.n<=32768 and len(p.ops)>=(1 if cache else 2),"audio graph contract")
    prefix=p.ops[:-1] if cache else p.ops[:-2]
    suffix=p.ops[-1:] if cache else p.ops[-2:]
    a=suffix[0]
    _need(a.kind=="audio_magnitude" and a.params==(p.n,p.n+1,0,0) and a.n==p.n+1,"audio magnitude extents")
    if cache:_need(p.result_n==a.n,"audio cache output")
    else:
        b=suffix[1]
        _need(b.kind in ("audio_project","audio_sparse_project") and b.params[0]==a.n and b.n==p.result_n,"audio graph extents")
    # Existing native compiler and metadata owner still validate CT stages.
    _need(all(op.kind in ("first","stage","butterfly","fused","tiled") and op.n==p.n
              for op in prefix),"audio graph Fourier prefix")
    _need(bool(prefix) or p.n==1,"missing packed FFT prefix")
    span=1;stages=[]
    for i,op in enumerate(prefix):
        n,s,r,flags=map(int,op.params)
        _need(n==p.n,"audio stage carrier")
        if op.kind in ("fused","tiled"):
            count=flags&7
            _need(1<=count<=4 and s==span and bool(flags&256)==(i==0),"audio fused prefix order")
            for j in range(count):
                radix=1+((r>>(4*j))&15)
                _need(2<=radix<=16,"audio radix")
                span*=radix;stages.append((n,span,radix,0))
        else:
            _need((op.kind=="first")== (i==0) and s==span*r and 2<=r<=16,"audio stage prefix order")
            span=s;stages.append((n,span,r,0))
        _need(span<=p.n and p.n%span==0,"audio stage span")
        _need(np.array_equal(op.table,phase_table(p.n,-1,p.dtype)),"audio forward root chart")
        flags=op.params[3]
        _need(not(flags & (512|2048|4096|8192)) if op.kind in ("fused","tiled") else not(flags&1),
              "audio forward-only stage")
    _need(span==p.n,"incomplete audio Fourier prefix")
    if stages:
        first=p.ops[0];packed=bool(first.params[3]&(1024 if first.kind in ("fused","tiled") else 2))
        gather=unpack_rank16(first.phase,p.n) if packed else first.phase
        validate_schedule(p.n,False,{"gather":gather,"stages":stages})
    seen=set()
    for op in suffix:
        fp_spans(op.kind,op.params,op.n,op.table,op.phase,p.dtype.itemsize//4)
        _need(check_fp_metadata(op,p.dtype,seen),"unadmitted audio metadata")

def pack_pcm(frame,p):
    x=np.asarray(frame)
    real=np.dtype("float32" if p.dtype==np.dtype("complex64") else "float64")
    _need(p.algorithm in ("audio-projection","audio-magnitude-cache") and x.shape==(2*p.n,) and x.dtype==real and
          np.all(np.isfinite(x)),"explicit windowed PCM shape/precision")
    z=np.empty(p.n,dtype=p.dtype)
    z.real=x[::2];z.imag=x[1::2]
    return z

def unpack_statistics(result,p):
    a=np.asarray(result);rows=p.ops[-1].params[1]
    _need(p.algorithm in ("audio-projection","audio-delta-query") and a.shape==(p.result_n,) and a.dtype==p.dtype,
          "audio projection result ABI")
    v=np.empty(2*len(a),dtype=a.real.dtype);v[::2]=a.real;v[1::2]=a.imag
    _need(np.all(np.isfinite(v)) and np.all(v>=0) and np.all(v[rows+1:]==0),
          "nonfinite/negative or noncanonical audio statistic")
    return v[:rows].copy(),float(v[rows])

def dictionary_receipt(p):
    validate_audio_plan(p)
    op=p.ops[-1]
    return hashlib.sha256(op.table.tobytes()+(op.phase.tobytes() if op.phase is not None else b"")).hexdigest()

class ResidentAudioProjection:
    def __init__(self,handles,plan):
        from gpu_dashi_fourier_resident import ResidentFourier
        validate_audio_plan(plan)
        _need(plan.ops[-1].kind=="audio_project","sparse projections require the explicit interval consumer")
        self.plan=plan;self.dictionary_sha256=dictionary_receipt(plan)
        self.owner=ResidentFourier(handles,plan)
    def project(self,frame):
        y,ms=self.owner.run_io(pack_pcm(frame,self.plan))
        z,energy=unpack_statistics(y,self.plan)
        return z,energy,ms
    def close(self):self.owner.close()
