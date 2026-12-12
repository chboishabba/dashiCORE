"""Nested disjoint harmonic increments on one retired resident magnitude cache.
Single externally synchronized caller; no implicit GPU fallback or physical
calibration. Python only plans/serializes/accumulates observations.
"""
from collections import OrderedDict
import hashlib,time
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_audio_projection import compile_audio_magnitude,validate_audio_plan,pack_pcm,unpack_statistics
from gpu_dashi_audio_sparse import _tail_bound

def need(ok,msg):
    if not ok:raise ValueError(msg)

class NestedChart:
    def __init__(self,columns,levels=(16,32,64,128,256)):
        a=np.asarray(columns)
        need(a.ndim==2 and 2<=len(a)<=512 and len(a)%2==0 and
             2<=a.shape[1]<=32769 and a.size<=8388608 and
             a.dtype in (np.dtype("float32"),np.dtype("float64")),"nested dictionary geometry")
        need(np.all(np.isfinite(a)) and np.all(a>=0),"nested nonnegative dictionary")
        need(np.allclose(np.sum(a.astype(np.float64)**2,axis=1),1.,rtol=2e-6 if a.dtype.itemsize==4 else 1e-12,atol=0.),"nested dictionary normalization")
        need(0<len(levels)<=16 and all(type(k) is int and k>0 for k in levels) and
             all(x<y for x,y in zip(levels,levels[1:])),"strict nested levels")
        self.rows=len(a);self.bins=a.shape[1];self.pairs=self.rows//2
        self.dtype=np.dtype("complex64" if a.dtype.itemsize==4 else "complex128")
        self.levels=tuple(sorted(set(min(k,self.bins) for k in levels)|{self.bins}))
        self.order=tuple(v for j in range(self.pairs) for v in (j,j+self.pairs))
        self.columns=readonly(a);self.rank=readonly(np.argsort(-a,axis=1,kind="stable").astype(np.uint32))
        self.tail=readonly(np.array([[_tail_bound(a[j,self.rank[j,k:]]) for j in range(self.rows)] for k in self.levels]))
        self.digest=hashlib.sha256(self.columns.tobytes()).hexdigest()
        self.delta_cost=readonly(np.array([[len(np.union1d(self.rank[j,l:k],self.rank[j+self.pairs,l:k]))
            for j in range(self.pairs)] for l,k in zip(self.levels,self.levels[1:])],dtype=np.int64).reshape(-1,self.pairs))
    def query(self,level,pairs,initial=False):
        need(type(level) is int and 0<=level<len(self.levels),"nested level")
        pairs=tuple(pairs)
        need(bool(pairs) and all(type(j) is int and 0<=j<self.pairs for j in pairs) and tuple(sorted(set(pairs)))==pairs,"nested pair request")
        need(initial==(level==0) and (not initial or pairs==tuple(range(self.pairs))),"initial observation must cover all pairs")
        prev=0 if initial else self.levels[level-1];end=self.levels[level]
        active=set(pairs);offsets=[0];indices=[];weights=[]
        for pair in range(self.pairs):
            if pair in active:
                j,k=self.order[2*pair:2*pair+2]
                x=self.rank[j,prev:end];y=self.rank[k,prev:end];ix=np.union1d(x,y)
                v=np.zeros(len(ix),dtype=self.dtype)
                v.real=np.where(np.isin(ix,x),self.columns[j,ix],0)
                v.imag=np.where(np.isin(ix,y),self.columns[k,ix],0)
                indices.extend(map(int,ix));weights.extend(v)
            offsets.append(len(indices))
        offsets.append(len(indices))
        op=Op("audio_sparse_project" if initial else "audio_delta_project",self.pairs+1,
              (self.bins,self.rows,self.pairs+1,len(indices)),
              readonly(np.asarray(weights,dtype=self.dtype)),readonly(np.asarray(offsets+indices,dtype=np.uint32)))
        p=NativePlan(self.bins,self.dtype,False,(op,),"audio-delta-query",output_n=self.pairs+1)
        validate_audio_plan(p)
        return p

def validate_audio_binding(plan,bindings):
    validate_audio_plan(plan)
    need(set(bindings)=={(0,0)},"audio query requires exactly one borrowed magnitude")
    o,i,n=bindings[0,0]
    need(o.p.algorithm=="audio-magnitude-cache" and o.p.dtype==plan.dtype and
         o.p.result_n==plan.n and i==o.final and n==plan.n*plan.dtype.itemsize,
         "audio query cache provenance")
    validate_audio_plan(o.p)

class ResidentNestedAudio:
    def __init__(self,handles,chart,schedule,workspace_limit=256<<20,max_queries=8):
        from gpu_dashi_fourier_resident import ResidentFourier
        need(type(max_queries) is int and 1<=max_queries<=16,"query cache budget")
        self.chart=chart;self.handles=handles;self.limit=workspace_limit;self.max_queries=max_queries
        p=compile_audio_magnitude(2*(chart.bins-1),chart.dtype,schedule,workspace_limit)
        self.parent_bytes=3*p.capacity*p.dtype.itemsize+2*p.metadata_bytes
        self.owner=ResidentFourier(handles,p);self.queries=OrderedDict();self.live=False;self.failed=False
        self.token=0;self.last_end=None;self.metrics={}
        self.parent_setup_ms=self.owner.setup_ms
    def _query(self,level,pairs):
        from gpu_dashi_fourier_resident import ResidentFourier
        from gpu_vulkan_dispatcher import _read_buffer
        key=(level,pairs)
        if key not in self.queries:
            setup_start=time.perf_counter()
            p=self.chart.query(level,pairs,initial=level==0)
            size=2*p.result_n*p.dtype.itemsize+2*p.metadata_bytes
            need(self.parent_bytes+size<=self.limit,"nested query workspace")
            while self.queries and (len(self.queries)>=self.max_queries or self.parent_bytes+size+sum(v[1] for v in self.queries.values())>self.limit):
                key_old,(old,_)=next(iter(self.queries.items()));old.close();del self.queries[key_old]
            q=ResidentFourier(self.handles,p,_device_bindings={(0,0):(self.owner,self.owner.final,p.n*p.dtype.itemsize)})
            self.queries[key]=(q,size)
            self.metrics['query_setup_wall_ms']+=(time.perf_counter()-setup_start)*1000
        else:self.metrics['query_cache_hits']+=1
        q,_=self.queries[key];self.queries.move_to_end(key)
        q._enqueue([q.compute,q.download_cmd]);ms=q._retire()
        self.metrics['query_submit_wall_ms']+=ms;self.metrics['query_submissions']+=1
        self.metrics['paired_entries_acquired']+=q.p.ops[0].params[3]
        raw=_read_buffer(q.d,q.io[1],(q.p.result_n,),q.p.dtype)
        v,energy=unpack_statistics(raw,q.p)
        if level!=0 and energy!=0:raise RuntimeError("nonzero delta energy")
        out=np.empty_like(v);out[list(self.chart.order)]=v
        active=set(pairs)
        for j in range(self.chart.pairs):
            if j not in active and (out[j]!=0 or out[j+self.chart.pairs]!=0):
                raise RuntimeError("inactive delta pair wrote a value")
        return out,energy,ms
    def begin(self,frame):
        if self.live or self.failed:raise RuntimeError("finish current frame or unavailable")
        start=time.perf_counter();x=pack_pcm(frame,self.owner.p)
        self.metrics={'query_setup_wall_ms':0.,'query_submit_wall_ms':0.,'query_submissions':0,
                      'query_cache_hits':0,'paired_entries_acquired':0,'parent_upload_wall_ms':0.,
                      'parent_compute_wall_ms':0.,'consumer_wall_ms':0.}
        self._frame_start=start
        try:
            self.metrics['parent_upload_wall_ms']=self.owner.upload(x)
            self.metrics['parent_compute_wall_ms']=self.owner.execute()
            self.head,self.energy,ms=self._query(0,tuple(range(self.chart.pairs)))
            self.head=self.head.astype(np.float64);self.level=[0]*self.chart.pairs
            self.token+=1;self.live=True
            return self.token,self.snapshot(self.token),ms
        except BaseException:self.failed=True;raise
    def snapshot(self,token):
        if not self.live or token!=self.token or self.failed:raise RuntimeError("stale audio frame")
        tail=np.array([self.chart.tail[self.level[j%self.chart.pairs],j] for j in range(self.chart.rows)])
        return self.head.copy(),self.energy,tail,tuple(self.level)
    def advance(self,token,pairs):
        self.snapshot(token)
        pairs=tuple(pairs)
        need(bool(pairs) and tuple(sorted(set(pairs)))==pairs and
             all(type(j) is int and 0<=j<self.chart.pairs and self.level[j]+1<len(self.chart.levels) for j in pairs),"invalid or exhausted pair request")
        groups={}
        for j in pairs:groups.setdefault(self.level[j]+1,[]).append(j)
        ms=0.
        try:
            for level,js in sorted(groups.items()):
                z,_,t=self._query(level,tuple(js));self.head+=z;ms+=t
                if not np.all(np.isfinite(self.head)):raise RuntimeError("nested accumulation overflow")
                for j in js:self.level[j]=level
            return self.snapshot(token),ms
        except BaseException:self.failed=True;raise
    def finish(self,token):
        state=self.snapshot(token);self.live=False
        self.metrics['frame_wall_ms']=(time.perf_counter()-self._frame_start)*1000
        return state
    def close(self):
        # The underlying owner refuses unresolved retirement. Do not discard
        # borrowed allocations on failure.
        for q,_ in reversed(tuple(self.queries.values())):q.close()
        self.queries.clear();self.owner.close();self.live=False

def costed_pairs(chart,levels,width,weight,energy_hi,limit,charge):
    """Greedy same-level prefix search. Cost is paired entries plus
    configurable equivalent-entry submission charge, not measured time.
    Score is weighted possible interval-width reduction, not a promise
    of elimination. No musical semantics implemented in Python.
    """
    width=np.asarray(width,dtype=float);weight=np.asarray(weight,dtype=float)
    need(width.shape==(chart.rows,) and weight.shape==(chart.pairs,) and
         np.all(np.isfinite(width)) and np.all(width>=0) and
         np.all(np.isfinite(weight)) and np.all(weight>0) and
         np.isfinite(energy_hi) and energy_hi>=0 and np.isfinite(charge) and charge>=0,
         "invalid costed acquisition inputs")
    groups={};R=np.sqrt(energy_hi)
    for j,k in enumerate(levels):
        if k+1==len(chart.levels):continue
        gain=sum(max(0.,width[i]-chart.tail[k+1,i]*R) for i in (j,j+chart.pairs))*weight[j]
        groups.setdefault(k,[]).append((gain,int(chart.delta_cost[k,j]),j))
    best=None
    for k,items in groups.items():
        items.sort(key=lambda x:(-x[0]/x[1],x[2]));g=c=0.;js=[]
        for gain,co,j in items[:limit]:
            g+=gain;c+=co;js.append(j)
            key=(g/(charge+c),g,-c,-k)
            if best is None or key>best[0]:best=(key,tuple(sorted(js)))
    return () if best is None else best[1]

def adaptive_frame(owner,frame,end,evaluate,error_band,*,rounds=64,batch_pairs=45,
                   policy="uniform",submission_charge=256.):
    """Drive explicit native fit-bounded callback on one cached frame.
    evaluate(raw) must return the Rust diagnostic JSON for this timestamp.
    error_band(head,q,levels) includes accumulated device and host error.
    No claim of physical certainty, no silent CPU fallback.
    """
    from gpu_dashi_audio_bridge import bounded_frame_bytes
    need(owner.chart.rows==90 and owner.chart.dtype==np.dtype("complex128"),"Rust two-family FP64 ABI")
    need(type(rounds) is int and 1<=rounds<=64 and type(batch_pairs) is int and 1<=batch_pairs<=45,"adaptive budget")
    need(policy in ("uniform","width","costed") and np.isfinite(submission_charge) and submission_charge>=0,"adaptive policy")
    need(type(end) is int and 2*(owner.chart.bins-1)<=end<2**64,"audio frame timestamp")
    need(owner.last_end is None or end>owner.last_end,"new frame must advance timestamp")
    token,state,ms=owner.begin(frame);owner.last_end=end;last=None
    try:
        for i in range(rounds):
            head,q,tail,levels=state;e,energy=error_band(head,q,levels)
            consumer_start=time.perf_counter()
            last=evaluate(bounded_frame_bytes(end,head,tail,e,energy))
            owner.metrics['consumer_wall_ms']+=(time.perf_counter()-consumer_start)*1000
            need(isinstance(last,dict) and last.get("end_sample")==end and type(last.get("model_mask_determined")) is bool,"native consumer receipt")
            if last["model_mask_determined"]:
                return last,owner.finish(token),ms,"model-mask"
            priority=last.get("pair_priority")
            need(isinstance(priority,list) and len(priority)==45 and all(type(j) is int for j in priority) and sorted(priority)==list(range(45)),"native pair priority")
            active=[j for j in priority if levels[j]+1<len(owner.chart.levels)]
            if policy=="costed":
                pending=costed_pairs(owner.chart,levels,last.get("projection_widths"),last.get("pair_weights"),energy[1],batch_pairs,submission_charge)
            elif policy=="uniform" and active:
                k=min(levels[j] for j in active)
                pending=tuple(sorted([j for j in active if levels[j]==k][:batch_pairs]))
            else:pending=tuple(sorted(active[:batch_pairs]))
            if not pending:return last,owner.finish(token),ms,"exhausted-ambiguous"
            if i+1==rounds:return last,owner.finish(token),ms,"budget-ambiguous"
            state,t=owner.advance(token,pending);ms+=t
    except BaseException:
        # No stale-frame continuation; caller must close or inspect failure.
        owner.failed=True;raise
