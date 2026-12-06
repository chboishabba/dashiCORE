"""One retained selected spectrum, bounded exact successor updates.

Uses ResidentFourier resource owner; no competing Vulkan device manager.
Host holds exact original source and prepares verified edits. Device owns
authoritative spectral state after initialization, until successful retirement.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly
from gpu_dashi_geometric_tensor import compile_geometric,pack_geometric
from gpu_dashi_spectral_delta import _trits,_ks,make_receipt,reconstruct
from gpu_dashi_fourier_resident import ResidentFourier,vk,_write_buffer,_read_buffer

def compile_successor(depth,indices,capacity,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 2<=depth<=12:raise ValueError("tensor depth")
    ks=_ks(depth,indices);n=3**depth;k=len(ks)
    if not isinstance(capacity,int) or not 0<=capacity<=n or k>65535:
        raise ValueError("bounded edit or consumer capacity")
    op=Op("spectral_successor",2*k,(n,capacity,k,0),readonly(np.array(ks,dtype=np.uint32)))
    p=NativePlan(2*k+3+capacity,np.dtype("uint32"),False,(op,),"resident-successor",output_n=2*k)
    if 3*p.capacity*4+2*p.metadata_bytes>workspace_limit:raise ValueError("workspace")
    return p

class ResidentSuccessor:
    def __init__(self,handles,source,depth,indices,capacity,workspace_limit=256<<20):
        self.depth=depth;self.indices=_ks(depth,indices);self.k=len(self.indices)
        self.source=_trits(source,depth).copy();self.source.setflags(write=False)
        self.capacity=capacity;self.generation=0;self._failed=False
        p=compile_successor(depth,self.indices,capacity,workspace_limit)
        initial=compile_geometric(depth,self.indices,workspace_limit)
        # Actual native initial transform, not a CPU substitute. Setup readback
        # and upload are charged once; subsequent advance calls need neither.
        seed=ResidentFourier(handles,initial)
        pairs,_=seed.run_io(pack_geometric(self.source));seed.close()
        self.r=ResidentFourier(handles,p)
        r=self.r
        try:
            words=np.zeros(p.n,dtype=np.uint32);words[:2*self.k]=pairs
            r.upload(words)
            self._record()
        except BaseException:
            if not r._pending:r.close()
            raise

    def _record(self):
        r=self.r;k=self.k
        tr=vk.VK_PIPELINE_STAGE_TRANSFER_BIT;cs=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        tw=vk.VK_ACCESS_TRANSFER_WRITE_BIT;rr=vk.VK_ACCESS_TRANSFER_READ_BIT
        sr=vk.VK_ACCESS_SHADER_READ_BIT;sw=vk.VK_ACCESS_SHADER_WRITE_BIT
        # Fixed-capacity staging slice. Only header and edit words uploaded.
        self.edit_cmd=r._command();r._begin(self.edit_cmd)
        r._barrier(self.edit_cmd,tr|cs,tr,rr|sr|sw,tw)
        vk.vkCmdCopyBuffer(self.edit_cmd,r.io[0],r.buffers[0][0],1,[
            vk.VkBufferCopy(srcOffset=0,dstOffset=8*k,size=4*(3+self.capacity))])
        r._barrier(self.edit_cmd,tr,cs,tw,sr)
        vk.vkEndCommandBuffer(self.edit_cmd)
        r._record_prefix_effects(self.edit_cmd,((r._prefixes[0],"extend",2*k,2*k+3+self.capacity),))
        self.promote_cmd=r._command();r._begin(self.promote_cmd)
        r._barrier(self.promote_cmd,cs,tr,sr|sw,rr|tw)
        r._copy(self.promote_cmd,r.buffers[1][0],r.buffers[0][0],8*k)
        r._barrier(self.promote_cmd,tr,cs|tr,tw,sr|rr)
        vk.vkEndCommandBuffer(self.promote_cmd)
        r._record_prefix_effects(self.promote_cmd,((r._prefixes[1],"read",0,2*k),(r._prefixes[0],"extend",0,2*k)))
        self.read_cmd=r._command();r._begin(self.read_cmd)
        r._barrier(self.read_cmd,tr|cs,tr,tw|rr|sw,rr|tw)
        r._copy(self.read_cmd,r.buffers[0][0],r.io[0],8*k)
        r._barrier(self.read_cmd,tr,vk.VK_PIPELINE_STAGE_HOST_BIT,tw,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(self.read_cmd)
        r._record_prefix_effects(self.read_cmd,((r._prefixes[0],"read",0,2*k),))

    def _available(self):
        self.r.h.resident_generation.validate(self.r._generation_receipt)
        if self._failed or self.r._closed or self.r._pending or self.r._poisoned:
            raise RuntimeError("successor state unavailable")

    def advance(self,current,shift,sign,expected_generation):
        self._available()
        if expected_generation!=self.generation:raise RuntimeError("stale predecessor")
        rec=make_receipt(self.source,current,self.depth,shift,sign)
        if len(rec.addresses)>self.capacity:raise ValueError("edit capacity; use full transform")
        next_source=reconstruct(self.source,rec).copy();next_source.setflags(write=False)
        words=np.zeros(3+self.capacity,dtype=np.uint32)
        words[:3]=(len(rec.addresses),rec.shift,int(rec.sign==-1))
        words[3:3+len(rec.addresses)]=rec.addresses|((rec.differences.astype(np.int32)+2).astype(np.uint32)<<20)
        r=self.r;_write_buffer(r.d,r.io[1],words)
        try:
            r._enqueue([self.edit_cmd,r.compute,self.promote_cmd])
            elapsed=r._retire()
        except BaseException:
            self._failed=True;raise
        self.source=next_source;self.generation+=1
        return {"generation":self.generation,"edits":len(rec.addresses),
                "uploaded_bytes":words.nbytes,"submit_wall_ms":elapsed}

    def read(self):
        self._available()
        r=self.r
        try:r._submit(self.read_cmd)
        except BaseException:self._failed=True;raise
        return _read_buffer(r.d,r.io[1],(2*self.k,),np.dtype("uint32")).view(np.int32).reshape(-1,2)

    def close(self):
        self.r.close()
