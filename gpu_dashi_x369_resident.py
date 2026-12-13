"""Thin Vulkan host glue for the Rust X369 dispatch packet.

Reuse ResidentFourier's original queue, generation, command, prefix and
retirement owner. No new native arithmetic, device creation, CPU fallback,
reset, or host admission bypass. Caller MUST already hold the admitted
externally synchronized device lease. Never invoke this on a held gfx803.
"""
import ctypes
import time
import numpy as np
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_dashi_prefix_receipts import Prefix
from gpu_dashi_shader_build import build
from gpu_vulkan_dispatcher import vk,_write_buffer,_read_buffer

def _ints(row,n,lo=0,hi=0xffffffff):
    if not isinstance(row,list) or len(row)!=n or any(type(v) is not int or not lo<=v<=hi for v in row):
        raise ValueError("X369 packet integer extent")
    return row

def _pairs(rows,n,width):
    if not isinstance(rows,list) or len(rows)!=n:raise ValueError("X369 packed extent")
    w=(width+31)//32
    for i,p in enumerate(rows):
        s,q=_ints(p,2);mask=(1<<min(32,width-32*(i%w)))-1
        if q&~s or s&~mask:raise ValueError("X369 packed support/tail")
    return np.asarray(rows,dtype=np.uint32)

def validate_packet(p):
    """Return fresh typed arrays; validate every actual shader read/write.
    No device open; no floating model execution or expected-result oracle.
    """
    if not isinstance(p,dict) or p.get("schema")!="x369.dispatch.v1":raise ValueError("X369 packet schema")
    steps=p["steps"]
    if not isinstance(steps,list) or not 1<=len(steps)<=64:raise ValueError("bounded resident batch (1..64)")
    width,w,n,k=_ints(steps[0]["push"],4)
    if not 1<=width<=2048 or w!=(width+31)//32 or not 1<=n<=16:raise ValueError("X369 packet carrier")
    descriptors=p["descriptors"];gates=p["gates"];gather=p["gather"];literals=p["literals"]
    if len(descriptors)!=2*n or not 1<=len(gates)<=2*n*4096 or len(gather)>1<<24 or len(literals)>1<<24:
        raise ValueError("X369 program bank extent")
    for g in gates:_ints(g,6)
    _ints(gather,len(gather),0,width-1)
    literal_array=_pairs(literals,len(literals),width)
    if len(literals)%w:raise ValueError("X369 literal field extent")
    for i,d in enumerate(descriptors):
        start,count,out,chart=_ints(d,4)
        if not 1<=count<=4096 or start+count>len(gates) or out>=32 or chart>1:
            raise ValueError("X369 descriptor")
        defined=set();arity=2+i%2
        for op,a,b,c,e,dst in gates[start:start+count]:
            if dst>=32 or op>7:raise ValueError("X369 device instruction")
            refs=() if op in (0,1,7) else (a,b) if op in (2,3) else (a,b,c,e) if op==5 else (a,)
            if any(r not in defined or r==dst for r in refs):raise ValueError("X369 undefined/alias register")
            if op==0 and a>=arity or op==1 and a>2:
                raise ValueError("X369 device constant/input")
            if op==6 and (b+width>len(gather) or b%width):
                raise ValueError("X369 gather extent")
            if op==7 and (a+w>len(literals) or a%w):raise ValueError("X369 literal extent")
            defined.add(dst)
        if out not in defined:raise ValueError("X369 output register")
    out=[]
    for s in steps:
        a,b,c,k=_ints(s["push"],4)
        if (a,b,c)!=(width,w,n) or not 1<=k<=n:raise ValueError("X369 step shape")
        d=_ints(s["decision"],1+2*k,-1,max(n,1))
        if d[0]!=0 or len(set(d[1:1+k]))!=k or any(not 0<=e<n for e in d[1:1+k]) or any(v not in (-1,1) for v in d[1+k:]):
            raise ValueError("X369 step decision")
        out.append((_pairs(s["input"],w,width),np.asarray(d,dtype=np.int32),(width,w,n,k)))
    bank=(np.asarray(descriptors,dtype=np.uint32),np.asarray(gates,dtype=np.uint32),
        np.asarray(gather or [0],dtype=np.uint32),
        literal_array if len(literals) else np.zeros((1,2),dtype=np.uint32))
    return bank,_pairs(p["history"],n*w,width),out

class ResidentX369(ResidentFourier):
    """One bounded, externally admitted batch; immutable shared programs,
    history retained on device across all steps; optional diagnostic H copies.
    The existing owner performs the ONE submit/retire and poison handling.
    """
    def __init__(self,handles,packet,*,diagnostic=False,workspace_limit=64<<20):
        bank,h,steps=validate_packet(packet)
        if type(diagnostic) is not bool or type(workspace_limit) is not int or not 0<workspace_limit<=256<<20:
            raise ValueError("X369 resident resource policy")
        handles.validate_owner()
        code,self.shader_receipt=build("x369_ternary_selected_ports","u32")
        self.h=handles;self.d=handles.device
        self._cleanup=[];self._pending=False;self._poisoned=False;self._closed=False
        self._batch=False;self._borrowers=0;self._device_user=None;self._device_owners=[]
        self._metadata_owner=None;self._borrowed=False;self._leased_owners=[]
        self._prefix_commands={};self._prefix_transaction=None
        self._generation_receipt=handles.resident_generation.admit()
        self._ran=False;self._output_io=[];self._history_io=[];self.diagnostic=diagnostic
        self._bytes=0;self._allocation_count=0;self._limit=workspace_limit
        try:self._build_x369(code,bank,h,steps)
        except BaseException:
            self.close()
            raise

    def _alloc(self,n,host=False):
        self._bytes+=n;self._allocation_count+=1
        if self._bytes>self._limit or self._allocation_count>self._max_allocations:
            raise ValueError("X369 resident workspace/allocation budget")
        return self._buffer(n,host)

    def _build_x369(self,code,bank,h,steps):
        d=self.d
        props=vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations=min(512,int(props.maxMemoryAllocationCount))
        if (props.maxPerStageDescriptorStorageBuffers<8 or props.maxDescriptorSetStorageBuffers<8 or
            props.maxComputeSharedMemorySize<16384 or props.maxPushConstantsSize<16 or
            props.maxComputeWorkGroupInvocations<64 or props.maxComputeWorkGroupSize[0]<64 or
            any(s[2][3]>props.maxComputeWorkGroupCount[0] for s in steps)):
            raise ValueError("X369 physical shader limits")
        self.pool=self._own(vk.vkCreateCommandPool(d,vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,queueFamilyIndex=self.h.queue_family_index),None),vk.vkDestroyCommandPool)
        self.fence=self._own(vk.vkCreateFence(d,vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO),None),vk.vkDestroyFence)
        bindings=[vk.VkDescriptorSetLayoutBinding(binding=i,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(8)]
        sl=self._own(vk.vkCreateDescriptorSetLayout(d,vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,bindingCount=8,pBindings=bindings),None),vk.vkDestroyDescriptorSetLayout)
        layout=self._own(vk.vkCreatePipelineLayout(d,vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,setLayoutCount=1,pSetLayouts=[sl],
            pushConstantRangeCount=1,pPushConstantRanges=[vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,offset=0,size=16)]),None),vk.vkDestroyPipelineLayout)
        pool=self._own(vk.vkCreateDescriptorPool(d,vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,maxSets=len(steps),poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=8*len(steps))]),None),vk.vkDestroyDescriptorPool)
        sets=vk.vkAllocateDescriptorSets(d,vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,descriptorPool=pool,descriptorSetCount=len(steps),pSetLayouts=[sl]*len(steps)))
        module=self._own(vk.vkCreateShaderModule(d,vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(code),pCode=code),None),vk.vkDestroyShaderModule)
        pipeline=self._own(vk.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[
            vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=module,pName="main"),layout=layout)],None)[0],vk.vkDestroyPipeline)
        cmd=self._command();self._begin(cmd);effects=[]
        def alloc(n):
            if n<=0 or n%4 or n>props.maxStorageBufferRange:raise ValueError("X369 storage range")
            return (self._alloc(n),n,Prefix(self.h.resident_generation,self._generation_receipt,n//4))
        def upload(a):
            a=np.ascontiguousarray(a);buf,n,p=alloc(a.nbytes)
            io=self._alloc(n,True);_write_buffer(d,io[1],a);self._copy(cmd,io[0],buf[0],n)
            effects.append((p,"replace",0,n//4));return buf,n,p
        def snapshot(item,shape,where):
            buf,n,p=item;io=self._alloc(n,True);self._copy(cmd,buf[0],io[0],n)
            effects.append((p,"read",0,n//4));where.append((io,shape))
        H=upload(h);desc,gates,gather,lit=map(upload,bank)
        items=[]
        for x,decision,push in steps:
            _,w,_,k=push
            items.append((upload(x),upload(decision),alloc(8*w*k)))
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkCmdBindPipeline(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,pipeline)
        for i,((x,decision,push),(X,D,Y),ds) in enumerate(zip(steps,items,sets)):
            _,w,_,k=push
            infos=[X,H,D,desc,gates,gather,Y,lit]
            writes=[vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds,dstBinding=j,descriptorCount=1,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=buf[0],offset=0,range=n)]) for j,(buf,n,p) in enumerate(infos)]
            vk.vkUpdateDescriptorSets(d,len(writes),writes,0,None)
            for j,(_,n,p) in enumerate(infos):
                if j!=6:effects.append((p,"read",0,n//4))
            effects.extend(((H[2],"preserve",0,H[1]//4),(Y[2],"replace",0,Y[1]//4)))
            vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,[ds],0,None)
            data=(ctypes.c_uint32*4)(*push)
            vk.vkCmdPushConstants(cmd,layout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,16,data)
            vk.vkCmdDispatch(cmd,k,1,1)
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT,
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT)
            if self.diagnostic:
                snapshot(H,h.shape,self._history_io)
                self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    vk.VK_ACCESS_TRANSFER_READ_BIT,vk.VK_ACCESS_SHADER_WRITE_BIT)
        for (_,_,push),(_,_,Y) in zip(steps,items):
            snapshot(Y,(push[1]*push[3],2),self._output_io)
        if not self.diagnostic:snapshot(H,h.shape,self._history_io)
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd,effects);self._cmd=cmd

    def run(self):
        if self._ran or self._closed or self._poisoned:raise RuntimeError("X369 batch unavailable")
        self._ran=True
        start=time.perf_counter()
        try:
            submit_ms=self._submit(self._cmd)
        except BaseException:
            if self._pending:self._quarantine.append(self)
            raise
        y=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._output_io]
        h=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._history_io]
        return dict(outputs=y,histories=h,submit_to_fence_ms=submit_ms,
            wall_ms=(time.perf_counter()-start)*1000,submissions=1,fence_waits=1,
            allocated_payload_bytes=self._bytes,diagnostic=self.diagnostic,
            physical_retirement_certified=False)
