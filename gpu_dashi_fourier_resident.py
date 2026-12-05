"""Resident native FFT receiver on the existing shared VulkanHandles.

No CPU fallback. Single externally synchronized queue owner; no concurrent
use of handles while this object executes. Fence success precedes reuse.
"""
from pathlib import Path
from gpu_dashi_fourier_plan import fused_span, FUSED_TILE
import ctypes
import time
import numpy as np
from gpu_vulkan_dispatcher import vk, HOST_VISIBLE_COHERENT, _write_buffer, _read_buffer
from gpu_common_methods import compile_shader,resolve_shader,resolve_spv

class ResidentFourier:
    def __init__(self,handles,plan):
        if vk is None: raise RuntimeError("Vulkan unavailable")
        if plan.dtype==np.dtype("complex128") and not handles.shader_float64_enabled:
            raise RuntimeError("shaderFloat64 not enabled on shared device")
        self.h=handles;self.p=plan;self.d=handles.device
        self._cleanup=[];self._pending=False;self._poisoned=False;self._closed=False
        self._loaded=False;self._ran=False
        start=time.perf_counter()
        try:
            self._build()
        except BaseException:
            if not self._pending: self.close()
            raise
        self.setup_ms=(time.perf_counter()-start)*1000

    def _own(self,obj,release):
        self._cleanup.append(lambda:release(self.d,obj,None))
        return obj

    def _buffer(self,size,host=False):
        usage=(vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT|
               vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        b,m=self.h.create_buffer(size,usage,HOST_VISIBLE_COHERENT if host else vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        self._cleanup.append(lambda:self.h.destroy_buffer(b,m))
        return b,m

    def _command(self):
        return vk.vkAllocateCommandBuffers(self.d,vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,commandPool=self.pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,commandBufferCount=1))[0]

    def _begin(self,cmd):
        vk.vkBeginCommandBuffer(cmd,vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))

    def _barrier(self,cmd,src_stage,dst_stage,src_access,dst_access):
        b=vk.VkMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                             srcAccessMask=src_access,dstAccessMask=dst_access)
        vk.vkCmdPipelineBarrier(cmd,src_stage,dst_stage,0,1,[b],0,None,0,None)

    def _copy(self,cmd,src,dst,n):
        vk.vkCmdCopyBuffer(cmd,src,dst,1,[vk.VkBufferCopy(srcOffset=0,dstOffset=0,size=n)])

    def _submit(self,cmd):
        if self._pending or self._poisoned or self._closed:
            raise RuntimeError("resident plan cannot submit")
        vk.vkResetFences(self.d,1,[self.fence])
        self._pending=True
        start=time.perf_counter()
        try:
            vk.vkQueueSubmit(self.h.queue,1,[vk.VkSubmitInfo(
                sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,commandBufferCount=1,pCommandBuffers=[cmd])],self.fence)
            vk.vkWaitForFences(self.d,1,[self.fence],vk.VK_TRUE,90_000_000_000)
        except BaseException:
            self._poisoned=True
            # Cannot assume memory is retired. Leave resources owned until explicit
            # successful device-idle recovery, rather than destroying live buffers.
            raise
        self._pending=False
        return (time.perf_counter()-start)*1000

    def _build(self):
        p=self.p;d=self.d
        props=vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        if (p.capacity*p.dtype.itemsize>props.maxStorageBufferRange or
            (p.capacity+63)//64>props.maxComputeWorkGroupCount[0] or
            props.maxComputeWorkGroupInvocations<64 or props.maxComputeWorkGroupSize[0]<64):
            raise ValueError("physical device limits exceeded")
        for op in p.ops:
            count=op.n//op.params[2] if op.kind=="butterfly" else op.n
            groups=op.n//fused_span(op) if op.kind=="fused" else (count+63)//64
            if groups>props.maxComputeWorkGroupCount[0]:
                raise ValueError("plan dispatch count exceeds device limit")
        if any(op.kind=="fused" for op in p.ops):
            if 2*FUSED_TILE*p.dtype.itemsize>props.maxComputeSharedMemorySize:
                raise ValueError("fused LDS resource limit exceeded")
        self.pool=self._own(vk.vkCreateCommandPool(d,vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,queueFamilyIndex=self.h.queue_family_index),None),vk.vkDestroyCommandPool)
        self.fence=self._own(vk.vkCreateFence(d,vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO),None),vk.vkDestroyFence)
        size=p.capacity*p.dtype.itemsize
        self.buffers=[self._buffer(size),self._buffer(size)]
        self.io=self._buffer(size,True)
        if not p.ops:
            self.final=0; self.compute=None
            self._record_io()
            return
        bindings=[vk.VkDescriptorSetLayoutBinding(binding=i,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptorCount=1,stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
        sl=self._own(vk.vkCreateDescriptorSetLayout(d,vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,bindingCount=4,pBindings=bindings),None),vk.vkDestroyDescriptorSetLayout)
        layout=self._own(vk.vkCreatePipelineLayout(d,vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,setLayoutCount=1,pSetLayouts=[sl],
            pushConstantRangeCount=1,pPushConstantRanges=[vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,offset=0,size=16)]),None),vk.vkDestroyPipelineLayout)
        pool=self._own(vk.vkCreateDescriptorPool(d,vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,maxSets=len(p.ops),poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=4*len(p.ops))]),None),vk.vkDestroyDescriptorPool)
        sets=vk.vkAllocateDescriptorSets(d,vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,descriptorPool=pool,
            descriptorSetCount=len(p.ops),pSetLayouts=[sl]*len(p.ops)))
        pipelines={}
        for kind in sorted({op.kind for op in p.ops}):
            name="dashi_fft_"+kind
            fp64=p.dtype==np.dtype("complex128")
            spv=resolve_spv(name+("_f64" if fp64 else "_f32"))
            compile_shader(resolve_shader(name),spv,defines=["DASHI_FP64"] if fp64 else [])
            code=spv.read_bytes()
            module=self._own(vk.vkCreateShaderModule(d,vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(code),pCode=code),None),vk.vkDestroyShaderModule)
            pipelines[kind]=self._own(vk.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[
                vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                stage=vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=module,pName="main"),layout=layout)],None)[0],vk.vkDestroyPipeline)
        upload=self._command();self._begin(upload)
        metadata={}
        def table(a):
            key=id(a)
            if key not in metadata:
                if a.nbytes>props.maxStorageBufferRange: raise ValueError("metadata exceeds device limit")
                dst=self._buffer(a.nbytes);src=self._buffer(a.nbytes,True)
                _write_buffer(d,src[1],a);self._copy(upload,src[0],dst[0],a.nbytes)
                metadata[key]=(dst[0],a.nbytes)
            return metadata[key]
        for i,(op,ds) in enumerate(zip(p.ops,sets)):
            a=table(op.table);b=table(op.phase) if op.phase is not None else a
            infos=[(self.buffers[i%2][0],size),(self.buffers[(i+1)%2][0],size),a,b]
            writes=[vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds,dstBinding=j,descriptorCount=1,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=buf,offset=0,range=n)]) for j,(buf,n) in enumerate(infos)]
            vk.vkUpdateDescriptorSets(d,len(writes),writes,0,None)
        self._barrier(upload,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkEndCommandBuffer(upload);self._submit(upload)
        self.compute=self._command();self._begin(self.compute)
        for op,ds in zip(p.ops,sets):
            vk.vkCmdBindPipeline(self.compute,vk.VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[op.kind])
            vk.vkCmdBindDescriptorSets(self.compute,vk.VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,[ds],0,None)
            data=(ctypes.c_uint32*len(op.params))(*op.params)
            vk.vkCmdPushConstants(self.compute,layout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,ctypes.sizeof(data),data)
            count=op.n//op.params[2] if op.kind=="butterfly" else op.n
            groups=op.n//fused_span(op) if op.kind=="fused" else (count+63)//64
            vk.vkCmdDispatch(self.compute,groups,1,1)
            self._barrier(self.compute,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT,
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        vk.vkEndCommandBuffer(self.compute)
        self.final=len(p.ops)%2
        self._record_io()

    def _record_io(self):
        n=self.p.n*self.p.dtype.itemsize
        self.upload_cmd=self._command();self._begin(self.upload_cmd)
        self._copy(self.upload_cmd,self.io[0],self.buffers[0][0],n)
        self._barrier(self.upload_cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT)
        vk.vkEndCommandBuffer(self.upload_cmd)
        self.download_cmd=self._command();self._begin(self.download_cmd)
        self._copy(self.download_cmd,self.buffers[self.final][0],self.io[0],n)
        self._barrier(self.download_cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(self.download_cmd)

    def upload(self,x):
        if self._closed or self._poisoned: raise RuntimeError("plan unavailable")
        if x.shape!=(self.p.n,) or x.dtype!=self.p.dtype or not x.flags.c_contiguous:
            raise ValueError("explicit input shape, dtype and layout required")
        _write_buffer(self.d,self.io[1],x)
        t=self._submit(self.upload_cmd);self._loaded=True;self._ran=False
        return t

    def execute(self):
        if not self._loaded or self._ran: raise RuntimeError("upload fresh input before execute")
        if self._closed or self._poisoned: raise RuntimeError("plan unavailable")
        t=0 if self.compute is None else self._submit(self.compute)
        self._ran=True
        return t

    def download(self):
        if not self._ran or self._closed or self._poisoned: raise RuntimeError("no completed result")
        t=self._submit(self.download_cmd)
        return _read_buffer(self.d,self.io[1],(self.p.n,),self.p.dtype),t

    def close(self):
        if self._closed:return
        if self._pending:
            raise RuntimeError("uncertain submission retirement; retain resources")
        for release in reversed(self._cleanup):release()
        self._cleanup.clear();self._closed=True
