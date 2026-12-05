"""Device-resident fine/coarse refinement on the original Vulkan owner.
No source or parent amplitude readback/reseed during refinement.
Host retains original source solely to validate explicit old/new edits.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_fourier_resident import ResidentFourier,vk,_write_buffer,_read_buffer
from gpu_dashi_fibre_cache import FibreCache,parent_map
from gpu_dashi_fibre_mask import common_fibre,rank
from gpu_dashi_c9_rank import pack_c9_rank
from gpu_dashi_swar_pipeline import signed_digits,low_masks
from gpu_dashi_rank20 import decode_table
from gpu_dashi_extension_fibre import (ExtensionCache,cyclic_quotient,ramified_quotient,
    quotient_address,relative_address,extension_consumer)

def _table(x):return readonly(np.array(x,dtype=np.uint32))
def _payload(p):return 12*p.capacity+2*p.metadata_bytes

def child_layout(mapping,parents):
    children=[[] for _ in range(parents)]
    for y,p in enumerate(mapping):
        if not 0<=int(p)<parents:raise ValueError("invalid parent chart")
        children[int(p)].append(y)
    if any(not v for v in children) or len({len(v) for v in children})!=1:raise ValueError("nonuniform nested quotient")
    omitted=np.zeros(len(mapping),dtype=np.uint32)
    offsets=[0];siblings=[]
    for ys in children:
        omitted[ys[-1]]=1;siblings.extend(ys);offsets.append(len(siblings))
    # Per-child parent and omission flag, then CSR of quotient children only.
    return omitted, [int(v) for v in mapping]+list(map(int,omitted))+offsets+siblings

def refinement_plan(old,new,p,chunk=256):
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded refinement chunk")
    if new.q<=old.q or new.q%old.q:raise ValueError("strict nested quotient")
    lanes=1 if p else 9
    if p:
        mapping=[quotient_address(old,relative_address(new,y,0)) for y in range(new.q)]
        S=new.s
        layout=[p,chunk,int(new.kind=="cyclic"),S]
        if new.kind!="cyclic":layout.extend(new.lattice)
        # fixed 7 words before omission flags
        layout.extend([0]*(7-len(layout)))
        kind="refine_field_project";lut=None
    else:
        mapping=parent_map(old,new);S=new.size
        layout=[len(new.pivots),len(new.free),0,0,chunk]
        layout.extend(3**i for i in new.free)
        for j,row in zip(new.pivots,new.rows):layout.extend((3**j,*signed_digits(rank(row[i] for i in new.free))))
        kind="refine_tensor_project";lut=decode_table()
    Q=new.q;parts=(S+chunk-1)//chunk
    omitted,finish=child_layout(mapping,old.q)
    layout.extend(map(int,omitted))
    a=Op(kind,Q*parts*lanes,(old.q,Q,S,parts),_table(layout),lut)
    b=Op("refine_finish",Q*lanes,(Q,parts,lanes,p),_table(finish))
    # input descriptor is borrowed; local scratch only stores partial sums.
    return NativePlan(1,np.dtype("uint32"),False,(a,b),"device-refine",output_n=Q*lanes)

class ResidentFibreCache:
    def __init__(self,handles,depth,source,high=(0,),capacity=256,workspace_limit=256<<20):
        self._init(handles,FibreCache(depth,source,high),capacity,workspace_limit,0)
    def _init(self,handles,cache,capacity,workspace_limit,modulus):
        if not isinstance(capacity,int) or not 1<=capacity<=65535:raise ValueError("edit capacity")
        self.cache=cache;self.handles=handles;self.capacity=capacity;self.limit=workspace_limit;self.modulus=modulus
        self.failed=False;self._query=None;self._query_key=None;self._uncertain=[]
        self.words=(cache._source.reshape(-1).astype(np.uint32).copy() if modulus else pack_c9_rank(cache._source))
        fineplan=NativePlan(len(self.words),np.dtype("uint32"),False,(),"fine-source")
        coarse_size=cache.fibre.q*9 if not modulus else cache.q.q
        if _payload(fineplan)+12*(coarse_size+2+4*capacity)+8>self.limit:raise ValueError("initial fine/coarse workspace")
        self.fine=ResidentFourier(handles,fineplan)
        try:
            self.fine.upload(self.words)
            coarse=np.asarray(cache._coarse,dtype=np.uint32 if modulus else np.int32).reshape(-1).view(np.uint32)
            self.r=self._new(coarse.size,coarse)
        except BaseException:
            if not self.fine._pending and not self.fine._borrowers:self.fine.close()
            raise
        # No CPU coarse mirror is required for subsequent production updates.
        self.cache._coarse=None
    @property
    def geometry(self):return self.cache.q if self.modulus else self.cache.fibre
    def _new(self,size,coarse=None):
        cap=self.capacity
        # coarse tail: coarse count, source-word count, two bounded record arrays.
        op=Op("fibre_edit_both",size,(size,cap,self.modulus,len(self.words)),_table([0]))
        p=NativePlan(size+2+4*cap,np.dtype("uint32"),False,(op,),"resident-fibre-edit",output_n=size)
        if _payload(p)+_payload(self.fine.p)>self.limit:raise ValueError("fine/coarse workspace")
        r=ResidentFourier(self.handles,p,_device_bindings={(0,1):(self.fine,0,4*len(self.words))})
        try:
            if coarse is not None:
                x=np.zeros(p.n,dtype=np.uint32);x[:size]=coarse
                _write_buffer(r.d,r.io[1],x);r._submit(r.upload_cmd)
            tr=vk.VK_PIPELINE_STAGE_TRANSFER_BIT;cs=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            tw=vk.VK_ACCESS_TRANSFER_WRITE_BIT;rr=vk.VK_ACCESS_TRANSFER_READ_BIT
            sr=vk.VK_ACCESS_SHADER_READ_BIT;sw=vk.VK_ACCESS_SHADER_WRITE_BIT
            r.edit_cmd=r._command();r._begin(r.edit_cmd)
            r._barrier(r.edit_cmd,tr|cs,tr,rr|tw|sr|sw,tw)
            vk.vkCmdCopyBuffer(r.edit_cmd,r.io[0],r.buffers[0][0],1,[vk.VkBufferCopy(srcOffset=0,dstOffset=4*size,size=4*(2+4*cap))])
            r._barrier(r.edit_cmd,tr,cs,tw,sr|sw);vk.vkEndCommandBuffer(r.edit_cmd)
            r.read_cmd=r._command();r._begin(r.read_cmd)
            r._barrier(r.read_cmd,tr|cs,tr,rr|tw|sw,rr|tw)
            r._copy(r.read_cmd,r.buffers[0][0],r.io[0],4*size)
            r._barrier(r.read_cmd,tr,vk.VK_PIPELINE_STAGE_HOST_BIT,tw,vk.VK_ACCESS_HOST_READ_BIT);vk.vkEndCommandBuffer(r.read_cmd)
        except BaseException:
            if not r._pending:r.close()
            else:self._uncertain.append(r)
            raise
        return r
    def _available(self):
        if self.failed or self.r._closed or self.r._pending or self.r._poisoned:raise RuntimeError("cache unavailable")
    def advance(self,edits,expected_generation):
        self._available();rows,delta=self.cache.prepare(edits,expected_generation)
        changed={}
        if self.modulus:
            for j,v in rows:changed[j]=v
        else:
            for b,l,v in rows:
                j=b//2;shift=15*(b%2)
                changed[j]=changed.get(j,int(self.words[j]))+((v-int(self.cache._source[b,l]))*3**l<<shift)
        cap=self.capacity
        if max(len(delta),len(changed))>cap:raise ValueError("bounded edit capacity")
        w=np.zeros(2+4*cap,dtype=np.uint32);w[:2]=(len(delta),len(changed))
        for i,(s,v) in enumerate(delta):w[2+2*i:4+2*i]=(s,v&0xffffffff)
        for i,(s,v) in enumerate(sorted(changed.items())):w[2+2*cap+2*i:4+2*cap+2*i]=(s,v)
        r=self.r
        if changed:
            try:_write_buffer(r.d,r.io[1],w);r._enqueue([r.edit_cmd,r.compute]);r._retire()
            except BaseException:self.failed=True;raise
        for j,v in changed.items():self.words[j]=v
        if self.modulus:
            for j,v in rows:self.cache._source[j]=v
        else:
            for b,l,v in rows:self.cache._source[b,l]=v
        self.cache.generation+=1
        return {"generation":self.cache.generation,"changed_slots":len(delta),"fine_words":len(changed),"uploaded_bytes":w.nbytes if changed else 0}
    def _drop_query(self):
        if self._query is not None:self._query.close();self._query=None;self._query_key=None
    def _refine(self,new,expected_generation):
        self._available()
        if self.cache.generation!=expected_generation:raise ValueError("stale generation")
        old=self.geometry
        if new==old:return
        self._drop_query()
        if new.q!=old.q:
            p=refinement_plan(old,new,self.modulus)
            size=p.result_n;new_capacity=size+2+4*self.capacity
            if _payload(self.fine.p)+_payload(self.r.p)+12*new_capacity+8+_payload(p)>self.limit:raise ValueError("refinement peak workspace")
            target=self._new(size)
            graph=None
            try:
                graph=ResidentFourier(self.handles,p,_device_bindings={
                    (0,0):(self.fine,0,4*len(self.words)),(1,1):(target,0,4*size),
                    (1,3):(self.r,0,4*self.r.p.result_n)})
                graph._submit(graph.compute);graph.close()
            except BaseException:
                self.failed=True
                if graph is not None:
                    if graph._pending:self._uncertain.extend([graph,target])
                    else:graph.close();target.close()
                elif not target._borrowers:target.close()
                else:self._uncertain.append(target)
                raise
            self.r.close();self.r=target
        if self.modulus:self.cache.q=new
        else:self.cache.fibre=new
        self.cache.generation+=1
    def refine(self,high,expected_generation):
        old=self.cache.fibre
        new=common_fibre(old.depth,[rank(row) for row in old.rows]+list(high))
        self._refine(new,expected_generation)
    def read(self):
        self._available();r=self.r
        try:r._submit(r.read_cmd)
        except BaseException:self.failed=True;raise
        v=_read_buffer(r.d,r.io[1],(r.p.result_n,),np.dtype("uint32"))
        return v if self.modulus else v.view(np.int32).reshape(-1,9)
    def selected(self,indices):
        self._available();ks=tuple(indices);f=self.cache.fibre
        if not ks or len(ks)>65535 or any(not isinstance(k,(int,np.integer)) or not 0<=k<3**self.cache.depth for k in ks):raise ValueError("query")
        def build():
            rows=[v for k in ks for v in (*low_masks(int(k)%9),*signed_digits(f.coefficients(int(k)//9)))]
            op=Op("fibre_cached_consume",2*len(ks),(f.q,len(ks),0,0),_table(rows),decode_table())
            return NativePlan(9*f.q,np.dtype("uint32"),False,(op,),"cached-fibre-query",output_n=2*len(ks))
        return self._query_result((f,ks),build).view(np.int32).reshape(-1,2)
    def _query_result(self,key,build):
        if key!=self._query_key:
            self._drop_query();p=build()
            if _payload(p)+_payload(self.r.p)+_payload(self.fine.p)>self.limit:raise ValueError("query workspace")
            self._query=ResidentFourier(self.handles,p,_device_bindings={(0,0):(self.r,0,4*p.n)})
            self._query_key=key
        q=self._query
        try:q._enqueue([q.compute,q.download_cmd]);q._retire()
        except BaseException:self.failed=True;raise
        return _read_buffer(q.d,q.io[1],(q.p.result_n,),np.dtype("uint32"))
    def close(self):
        if self._uncertain:raise RuntimeError("uncertain refinement; retain resources")
        self._drop_query();self.r.close();self.fine.close()

class ResidentExtensionCache(ResidentFibreCache):
    def __init__(self,handles,quotient,source,p,capacity=256,workspace_limit=256<<20):
        self._init(handles,ExtensionCache(quotient,source,p),capacity,workspace_limit,p)
    def refine(self,ks,expected_generation):
        q=self.cache.q
        if q.kind=="cyclic":new=cyclic_quotient(q.size,tuple(k*(q.size//q.q) for k in q.chars)+tuple(ks))
        else:new=ramified_quotient(q.chars+tuple(ks))
        if (self.modulus-1)%new.order:raise ValueError("refinement lacks root")
        self._refine(new,expected_generation)
    def selected(self):
        self._available();q=self.cache.q
        def build():
            return NativePlan(q.q,np.dtype("uint32"),False,(extension_consumer(q,self.modulus),),"cached-extension-query",self.modulus,len(q.chars))
        return self._query_result(q,build)
