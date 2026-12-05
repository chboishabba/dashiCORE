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
        self.cache=FibreCache(depth,source,high);self.handles=handles;self.capacity=capacity;self.limit=workspace_limit;self.failed=False
        self.r=self._seed(self.cache._coarse)
    def _seed(self,coarse):
        size=coarse.size;cap=self.capacity
        op=Op("fibre_edit",size,(size,cap,0,0),readonly(np.array([0],dtype=np.uint32)))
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
        new=self._seed(a)
        self.r.close();self.r=new;self.cache.fibre=f;self.cache._coarse=a;self.cache.generation+=1
    def read(self):
        self._available();r=self.r
        try:r._submit(r.read_cmd)
        except BaseException:self.failed=True;raise
        return _read_buffer(r.d,r.io[1],(self.cache._coarse.size,),np.dtype("uint32")).view(np.int32).reshape(-1,9)
    def close(self):self.r.close()
