"""Sparse in-place GPU coarse-cache edits using the existing resident owner.

Host verifies original source edits and coalesces unique destination slots.
Only edit records cross the bus after seed. Device and host coarse mirrors
advance after successful fence retirement. No hidden dense transfer per edit.
Explicit refinement allocates/seeds a new owner from the retained source.
"""
import numpy as np
from gpu_dashi_fibre_cache import FibreCache
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_fourier_resident import ResidentFourier,vk,_write_buffer,_read_buffer

class ResidentFibreCache:
    def __init__(self,handles,depth,source,high=(0,),capacity=256,workspace_limit=256<<20):
        if not isinstance(capacity,int) or not 1<=capacity<=65535:raise ValueError("edit capacity")
        self._init(handles,FibreCache(depth,source,high),capacity,workspace_limit,0)
    def _init(self,handles,cache,capacity,workspace_limit,modulus):
        if not isinstance(capacity,int) or not 1<=capacity<=65535:raise ValueError("edit capacity")
        self.cache=cache;self.handles=handles;self.capacity=capacity;self.limit=workspace_limit;self.failed=False;self.modulus=modulus
        self.r=self._seed(self._array(cache._coarse));self._query=None;self._query_key=None
    def _array(self,a):
        return np.asarray(a,dtype=np.uint32 if self.modulus else np.int32)
    def _seed(self,coarse):
        size=coarse.size;cap=self.capacity
        op=Op("fibre_edit",size,(size,cap,self.modulus,0),readonly(np.array([0],dtype=np.uint32)))
        p=NativePlan(size+1+2*cap,np.dtype("uint32"),False,(op,),"resident-fibre-edit",output_n=size)
        if 12*p.capacity+2*p.metadata_bytes>self.limit:raise ValueError("cache budget")
        r=ResidentFourier(self.handles,p)
        try:
            x=np.zeros(p.n,dtype=np.uint32);x[:size]=coarse.reshape(-1).view(np.uint32);r.upload(x)
            tr=vk.VK_PIPELINE_STAGE_TRANSFER_BIT;cs=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            tw=vk.VK_ACCESS_TRANSFER_WRITE_BIT;rr=vk.VK_ACCESS_TRANSFER_READ_BIT
            sr=vk.VK_ACCESS_SHADER_READ_BIT;sw=vk.VK_ACCESS_SHADER_WRITE_BIT
            r.edit_cmd=r._command();r._begin(r.edit_cmd)
            r._barrier(r.edit_cmd,tr|cs,tr,rr|tw|sr|sw,tw)
            vk.vkCmdCopyBuffer(r.edit_cmd,r.io[0],r.buffers[0][0],1,[vk.VkBufferCopy(srcOffset=0,dstOffset=4*size,size=4*(1+2*cap))])
            r._barrier(r.edit_cmd,tr,cs,tw,sr|sw);vk.vkEndCommandBuffer(r.edit_cmd)
            r.read_cmd=r._command();r._begin(r.read_cmd)
            r._barrier(r.read_cmd,tr|cs,tr,rr|tw|sw,rr|tw)
            r._copy(r.read_cmd,r.buffers[0][0],r.io[0],4*size)
            r._barrier(r.read_cmd,tr,vk.VK_PIPELINE_STAGE_HOST_BIT,tw,vk.VK_ACCESS_HOST_READ_BIT);vk.vkEndCommandBuffer(r.read_cmd)
        except BaseException:
            if not r._pending:r.close()
            raise
        return r
    def _available(self):
        if self.failed or self.r._closed or self.r._pending or self.r._poisoned:raise RuntimeError("cache unavailable")
    def advance(self,edits,expected_generation):
        self._available();rows,delta=self.cache.prepare(edits,expected_generation)
        if len(delta)>self.capacity:raise ValueError("coalesced edit capacity")
        w=np.zeros(1+2*self.capacity,dtype=np.uint32);w[0]=len(delta)
        for i,(s,v) in enumerate(delta):w[1+2*i]=s;w[2+2*i]=v&0xffffffff
        r=self.r
        if delta:
            try:
                _write_buffer(r.d,r.io[1],w);r._enqueue([r.edit_cmd,r.compute]);r._retire()
            except BaseException:self.failed=True;raise
        self.cache._publish(rows,delta)
        return {"generation":self.cache.generation,"changed_slots":len(delta),"uploaded_bytes":w.nbytes if delta else 0}
    def refine(self,high,expected_generation):
        self._available()
        if expected_generation!=self.cache.generation:raise ValueError("stale generation")
        f,a=self.cache.refined(high)
        if f==self.cache.fibre:return
        # CPU exact split and explicit seed; not device-only refinement.
        if self._query is not None:self._query.close();self._query=None;self._query_key=None
        new_capacity=a.size+1+2*self.capacity
        if 12*(self.r.p.capacity+new_capacity)+2*(self.r.p.metadata_bytes+4)>self.limit:raise ValueError("refinement peak workspace")
        new=self._seed(a)
        self.r.close();self.r=new;self.cache.fibre=f;self.cache._coarse=a;self.cache.generation+=1
    def read(self):
        self._available();r=self.r
        try:r._submit(r.read_cmd)
        except BaseException:self.failed=True;raise
        return _read_buffer(r.d,r.io[1],(self.cache._coarse.size,),np.dtype("uint32")).view(np.int32).reshape(-1,9)
    def selected(self,indices):
        """Native query from authoritative device cache, no host cache readback.
        Reuse query owner across updates with same ordered consumer family.
        Explicit device-to-device coarse copy is charged, not a dense source upload.
        """
        from gpu_dashi_swar_pipeline import low_masks,signed_digits
        from gpu_dashi_rank20 import decode_table
        ks=tuple(indices);self._available()
        if not ks or len(ks)>65535 or any(not isinstance(k,(int,np.integer)) or not 0<=k<3**self.cache.depth for k in ks):raise ValueError("query")
        key=(self.cache.fibre,ks)
        def build():
            rows=[]
            for k in ks:rows.extend((*low_masks(int(k)%9),*signed_digits(self.cache.fibre.coefficients(int(k)//9))))
            Q=self.cache.fibre.q
            op=Op("fibre_cached_consume",2*len(ks),(Q,len(ks),0,0),readonly(np.array(rows,dtype=np.uint32)),decode_table())
            return NativePlan(9*Q,np.dtype("uint32"),False,(op,),"cached-fibre-query",output_n=2*len(ks))
        return self._query_result(key,build).view(np.int32).reshape(-1,2)
    def _query_result(self,key,build):
        if key!=self._query_key:
            p=build()
            if 12*(p.capacity+self.r.p.capacity)+2*(p.metadata_bytes+self.r.p.metadata_bytes)>self.limit:raise ValueError("combined cache/query budget")
            if self._query is not None:self._query.close();self._query=None;self._query_key=None
            q=ResidentFourier(self.handles,p)
            try:
                tr=vk.VK_PIPELINE_STAGE_TRANSFER_BIT;cs=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                tw=vk.VK_ACCESS_TRANSFER_WRITE_BIT;rr=vk.VK_ACCESS_TRANSFER_READ_BIT;sr=vk.VK_ACCESS_SHADER_READ_BIT;sw=vk.VK_ACCESS_SHADER_WRITE_BIT
                q.seed_cmd=q._command();q._begin(q.seed_cmd)
                q._barrier(q.seed_cmd,tr|cs,tr,tw|rr|sr|sw,tw|rr)
                q._copy(q.seed_cmd,self.r.buffers[0][0],q.buffers[0][0],4*p.n)
                q._barrier(q.seed_cmd,tr,cs,tw,sr);vk.vkEndCommandBuffer(q.seed_cmd)
            except BaseException:
                if not q._pending:q.close()
                raise
            self._query=q;self._query_key=key
        q=self._query
        try:q._enqueue([q.seed_cmd,q.compute,q.download_cmd]);q._retire()
        except BaseException:self.failed=True;raise
        return _read_buffer(q.d,q.io[1],(q.p.result_n,),np.dtype("uint32"))
    def close(self):
        if self._query is not None:self._query.close()
        self.r.close()

class ResidentExtensionCache(ResidentFibreCache):
    """Same sparse state owner for cyclic or ramified canonical field sums."""
    def __init__(self,handles,quotient,source,p,capacity=256,workspace_limit=256<<20):
        from gpu_dashi_extension_fibre import ExtensionCache
        self._init(handles,ExtensionCache(quotient,source,p),capacity,workspace_limit,p)
    def refine(self,ks,expected_generation):
        self._available()
        if expected_generation!=self.cache.generation:raise ValueError("stale generation")
        q,a=self.cache.refined(ks)
        if q==self.cache.q:return
        if self._query is not None:self._query.close();self._query=None;self._query_key=None
        if q.q!=self.cache.q.q:
            a0=self._array(a);cap=a0.size+1+2*self.capacity
            if 12*(self.r.p.capacity+cap)+2*(self.r.p.metadata_bytes+4)>self.limit:raise ValueError("refinement peak workspace")
            new=self._seed(a0);self.r.close();self.r=new
        self.cache.q=q;self.cache._coarse=a;self.cache.generation+=1
    def selected(self):
        from gpu_dashi_extension_fibre import extension_consumer
        self._available();q=self.cache.q
        def build():
            op=extension_consumer(q,self.modulus)
            return NativePlan(q.q,np.dtype("uint32"),False,(op,),"cached-extension-query",self.modulus,len(q.chars))
        return self._query_result(q,build)
    def read(self):
        self._available();r=self.r
        try:r._submit(r.read_cmd)
        except BaseException:self.failed=True;raise
        return _read_buffer(r.d,r.io[1],(self.cache.q.q,),np.dtype("uint32"))
