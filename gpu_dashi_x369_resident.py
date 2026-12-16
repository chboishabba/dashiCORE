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

from gpu_dashi_x369_packet import discovery_workspace_capacity,validate_packet,validate_credit_packet,validate_history_discovery_packet,history_discovery_pages,validate_generation_packet,validate_weld_generation_packet,validate_block_packet,validate_repair_packet

class ResidentX369(ResidentFourier):
    """One bounded, externally admitted batch; immutable shared programs,
    history retained on device across all steps; optional diagnostic H copies.
    The existing owner performs the ONE submit/retire and poison handling.
    """
    def __init__(self,handles,packet,*,diagnostic=False,workspace_limit=64<<20,expected_shader_sha256=None,
                 fence_timeout_ns=90_000_000_000,discovery_capacity=None,terminal_decision_readback=False):
        self.credit=packet.get('schema')=='x369.credit-batch.v2' if isinstance(packet,dict) else False
        self.weld_generation=isinstance(packet,dict) and packet.get('schema')=='x369.weld-generation.v1'
        self.generation=self.weld_generation or (isinstance(packet,dict) and packet.get('schema')=='x369.generation.v1')
        self.block=isinstance(packet,dict) and packet.get('schema')=='x369.block-section.v1'
        self.repair=isinstance(packet,dict) and packet.get('schema')=='x369.block-repair.v1'
        self.discovery=isinstance(packet,dict) and packet.get('schema') in ('x369.history-discovery.v1','x369.history-discovery.v2','x369.history-discovery.v3','x369.history-discovery-pages.v1','x369.history-discovery-program.v1')
        if type(terminal_decision_readback) is not bool:raise ValueError("terminal decision readback policy")
        self._terminal_decision_readback=terminal_decision_readback
        if terminal_decision_readback and not self.discovery:raise ValueError("terminal decisions are discovery-only")
        self.table=self.credit or self.block or self.repair or self.discovery
        if self.discovery:
            self._discovery_chart=None;self._discovery_runs=0;self._discovery_failed=False
            self._page_used=False;self._discovery_capacity=discovery_capacity
            self._load_discovery(packet)
            if self._discovery_capacity is None:self._discovery_capacity=self._discovery_needed
        elif discovery_capacity is not None:raise ValueError("discovery-only workspace capacity")
        else:
            bank,h,steps=(validate_credit_packet if self.credit else validate_repair_packet if self.repair else validate_block_packet if self.block else validate_weld_generation_packet if self.weld_generation else validate_generation_packet if self.generation else validate_packet)(packet)
        if self.table and diagnostic:raise ValueError('credit uses complete table readback, not history snapshots')
        if type(diagnostic) is not bool or type(workspace_limit) is not int or not 0<workspace_limit<=256<<20:
            raise ValueError("X369 resident resource policy")
        if type(fence_timeout_ns) is not int or not 0 < fence_timeout_ns <= 90_000_000_000:
            raise ValueError("bounded X369 fence timeout")
        self._fence_timeout_ns=fence_timeout_ns
        if (self.weld_generation or self.discovery) and expected_shader_sha256 is None:
            raise ValueError('weld generation requires exact preflight shader identity')
        handles.validate_owner()
        code,self.shader_receipt=build("x369_ternary_history_discovery" if self.discovery else "x369_ternary_credit_batch" if self.credit else "x369_ternary_block_repair" if self.repair else "x369_ternary_block_section" if self.block else "x369_ternary_weld_generation" if self.weld_generation else "x369_ternary_generation" if self.generation else "x369_ternary_selected_ports","u32")
        if expected_shader_sha256 is not None and self.shader_receipt.get("binary_sha256")!=expected_shader_sha256:
            raise ValueError("runtime X369 shader differs from host preflight")
        self.h=handles;self.d=handles.device
        self._cleanup=[];self._pending=False;self._poisoned=False;self._closed=False
        self._batch=False;self._borrowers=0;self._device_user=None;self._device_owners=[]
        self._metadata_owner=None;self._borrowed=False;self._leased_owners=[]
        self._prefix_commands={};self._prefix_transaction=None
        self._generation_receipt=handles.resident_generation.admit()
        self._ran=False;self._output_io=[];self._history_io=[];self.diagnostic=diagnostic
        self._bytes=0;self._allocation_count=0;self._limit=workspace_limit
        self._upload_bytes=0;self._readback_bytes=0
        try:
            if self.discovery:self._build_discovery_workspace(code)
            else:self._build_x369(code,bank,h,steps)
        except BaseException:
            self.close()
            raise

    def _load_discovery(self,packet):
        pages,extent=history_discovery_pages(packet)
        chart=(pages[0]["vocab"],pages[0]["digits"])
        if self._discovery_chart is not None and chart!=self._discovery_chart:
            raise ValueError("discovery workspace chart changed")
        steps=tuple(validate_history_discovery_packet(p)[2][0] for p in pages)
        needed=(max(x.nbytes for x,_,_ in steps),max(12*p[0] for _,_,p in steps),
            12*extent["candidate_count"],max(p[3] for _,_,p in steps))
        cap=self._discovery_capacity
        if cap is not None and (type(cap) is not tuple or len(cap)!=4 or
            any(type(v) is not int or v<=0 for v in cap) or any(n>c for n,c in zip(needed,cap))):
            raise ValueError("discovery workspace capacity")
        # No oracle or previous shard's result becomes a new input.
        self._discovery_chart=chart;self._discovery_needed=needed
        self._discovery_steps=steps;self._discovery_extent=extent
        # The complete score carrier stays device-local. Only terminal
        # nonlinear decisions cross D2H when present. Legacy score-only
        # fixtures retain their complete readback for compatibility.
        decisions=extent["decision_rows"];scores=extent["score_rows"]
        compact=self._terminal_decision_readback and decisions>0
        self._discovery_readback_rows=decisions if compact else extent["candidate_count"]
        self._discovery_readback_offset=12*scores if compact else 0
        self._discovery_readback_mode="terminal-decisions" if compact else "full-table"
        self._discovery_prior=tuple(p.get("prior_scores",0) for p in pages)

    def _alloc(self,n,host=False):
        self._bytes+=n;self._allocation_count+=1
        if self._bytes>self._limit or self._allocation_count>self._max_allocations:
            raise ValueError("X369 resident workspace/allocation budget")
        return self._buffer(n,host)

    def _build_pipeline(self,code,steps,set_count):
        d=self.d
        dev_props=vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        self._dev_props=dev_props
        props=dev_props.limits
        self._max_allocations=min(512,int(props.maxMemoryAllocationCount))
        if (props.maxPerStageDescriptorStorageBuffers<8 or props.maxDescriptorSetStorageBuffers<8 or
            props.maxComputeSharedMemorySize<(16400 if self.generation else 16384) or props.maxPushConstantsSize<16 or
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
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,maxSets=set_count,poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=8*set_count)]),None),vk.vkDestroyDescriptorPool)
        sets=vk.vkAllocateDescriptorSets(d,vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,descriptorPool=pool,descriptorSetCount=set_count,pSetLayouts=[sl]*set_count))
        shader_info=vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(code),pCode=code)
        module=self._own(vk.vkCreateShaderModule(d,shader_info,None),vk.vkDestroyShaderModule)
        entry_name=vk.ffi.new("char[]",b"main")
        stage_info=vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=module,pName=entry_name)
        pipeline_info=vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,layout=layout)
        pipeline=self._own(vk.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[pipeline_info],None)[0],vk.vkDestroyPipeline)
        return props,layout,pipeline,sets

    def _build_x369(self,code,bank,h,steps):
        d=self.d
        props,layout,pipeline,sets=self._build_pipeline(code,steps,len(steps))
        cmd=self._command();self._begin(cmd);effects=[]
        def alloc(n):
            if n<=0 or n%4 or n>props.maxStorageBufferRange:raise ValueError("X369 storage range")
            return (self._alloc(n),n,Prefix(self.h.resident_generation,self._generation_receipt,n//4))
        def upload(a):
            a=np.ascontiguousarray(a);buf,n,p=alloc(a.nbytes)
            io=self._alloc(n,True);_write_buffer(d,io[1],a);self._copy(cmd,io[0],buf[0],n)
            self._upload_bytes+=n
            effects.append((p,"replace",0,n//4));return buf,n,p
        def snapshot(item,shape,where):
            buf,n,p=item;io=self._alloc(n,True);self._copy(cmd,buf[0],io[0],n)
            self._readback_bytes+=n
            effects.append((p,"read",0,n//4));where.append((io,shape))
        H=upload(h);desc,gates,gather,lit=map(upload,bank)
        items=[]
        for x,decision,push in steps:
            _,w,_,k=push
            size=4*push[0]*w if self.table else 8*int(decision[5]) if self.generation else 8*w*k
            items.append((upload(x),upload(decision),alloc(size)))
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
                if (j==0 if self.table else j!=6):effects.append((p,"read",0,n//4))
            if not self.table:effects.append((H[2],"preserve",0,H[1]//4))
            effects.append((Y[2],"replace",0,Y[1]//4))
            vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,[ds],0,None)
            data=vk.ffi.new("uint32_t[4]",[int(v) for v in push])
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
        for (_,decision,push),(_,_,Y) in zip(steps,items):
            shape=(push[0],push[1]) if self.table else (int(decision[5]),2) if self.generation else (push[1]*push[3],2)
            snapshot(Y,shape,self._output_io)
        if not self.diagnostic and not self.table:snapshot(H,h.shape,self._history_io)
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd,effects);self._cmd=cmd


    def _build_discovery_workspace(self,code):
        """One device-local source slot, scratch scores and full retained
        score table, shared by every fenced page of this transaction.
        No device buffer survives a different lease or a failed fence.
        """
        steps=self._discovery_steps
        props,self._page_layout,self._page_pipeline,sets=self._build_pipeline(code,steps,1)
        self._page_set=sets[0]
        source_bytes,scratch_bytes,total_bytes,groups=self._discovery_capacity
        if groups>props.maxComputeWorkGroupCount[0]:raise ValueError("discovery workspace dispatch capacity")
        def alloc(n,host=False):
            if n<=0 or n%4 or n>props.maxStorageBufferRange:
                raise ValueError("X369 discovery workspace range")
            return self._alloc(n,host)
        self._page_source=alloc(source_bytes)
        self._page_upload=alloc(source_bytes,True)
        self._page_scratch=alloc(scratch_bytes)
        self._page_scores=alloc(total_bytes)
        self._page_download=alloc(total_bytes,True)
        self._page_dummy=alloc(4)
        generation=self.h.resident_generation
        owner=self._generation_receipt
        self._page_x_prefix=Prefix(generation,owner,source_bytes//4)
        self._page_y_prefix=Prefix(generation,owner,scratch_bytes//4)
        self._page_score_prefix=Prefix(generation,owner,total_bytes//4)
        self._page_cmd=self._command()

    def _record_discovery_page(self,step,offset,final,prior=0):
        # This command buffer and descriptor set are reused only after
        # confirmed retirement, not merely a returned queue submission.
        if self._pending or self._poisoned or self._closed:
            raise RuntimeError("discovery workspace unavailable")
        self.h.validate_owner()
        self.h.resident_generation.validate(self._generation_receipt)
        x,_,push=step
        n=x.nbytes;size=12*push[0];total=12*self._discovery_extent["candidate_count"]
        if offset<0 or offset+size>total or final!=(offset+size==total):
            raise ValueError("discovery score append extent")
        d=self.d;cmd=self._page_cmd
        reused=self._page_used
        if reused:
            result=vk.vkResetCommandPool(d,self.pool,0)
            if result is not None and result!=vk.VK_SUCCESS:
                raise RuntimeError("discovery command pool reset unsuccessful")
        _write_buffer(d,self._page_upload[1],np.ascontiguousarray(x))
        self._upload_bytes+=n
        self._begin(cmd)
        self._page_used=True
        if reused:
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT|vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT|
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT,
                vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd,self._page_upload[0],self._page_source[0],n)
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT)
        # Decision pages additionally consume the original retired score
        # prefix, never their own output. Bind only the declared span.
        infos=[(self._page_dummy,4)]*8
        infos[0]=(self._page_source,n);infos[6]=(self._page_scratch,size)
        if prior:
            if 12*prior>offset:raise ValueError("discovery decision before source prefix")
            infos[1]=(self._page_scores,12*prior)
        writes=[vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=self._page_set,dstBinding=j,descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=buf[0],offset=0,range=extent)])
            for j,(buf,extent) in enumerate(infos)]
        vk.vkUpdateDescriptorSets(d,len(writes),writes,0,None)
        vk.vkCmdBindPipeline(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,self._page_pipeline)
        vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,self._page_layout,0,1,[self._page_set],0,None)
        data=vk.ffi.new("uint32_t[4]",[int(v) for v in push])
        vk.vkCmdPushConstants(cmd,self._page_layout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,16,data)
        vk.vkCmdDispatch(cmd,push[3],1,1)
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_ACCESS_SHADER_WRITE_BIT,vk.VK_ACCESS_TRANSFER_READ_BIT)
        vk.vkCmdCopyBuffer(cmd,self._page_scratch[0],self._page_scores[0],1,
            [vk.VkBufferCopy(srcOffset=0,dstOffset=offset,size=size)])
        effects=[(self._page_x_prefix,"replace",0,n//4),
            (self._page_x_prefix,"read",0,n//4),
            (self._page_y_prefix,"replace",0,size//4),
            (self._page_y_prefix,"read",0,size//4),
            (self._page_score_prefix,"extend" if offset else "replace",offset//4,(offset+size)//4)]
        if prior:effects.insert(-1,(self._page_score_prefix,"read",0,3*prior))
        if final:
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_TRANSFER_READ_BIT)
            read_offset=self._discovery_readback_offset
            read_bytes=12*self._discovery_readback_rows
            if read_offset<0 or read_bytes<=0 or read_offset+read_bytes>total:
                raise ValueError("discovery terminal readback extent")
            vk.vkCmdCopyBuffer(cmd,self._page_scores[0],self._page_download[0],1,
                [vk.VkBufferCopy(srcOffset=read_offset,dstOffset=0,size=read_bytes)])
            effects.append((self._page_score_prefix,"read",read_offset//4,(read_offset+read_bytes)//4))
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
                vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
            self._readback_bytes+=read_bytes
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd,effects)

    def _run_discovery_workspace(self):
        start=time.perf_counter();submit_ms=0;offset=0
        upload_start=self._upload_bytes;readback_start=self._readback_bytes
        steps=self._discovery_steps
        for i,step in enumerate(steps):
            self._record_discovery_page(step,offset,i+1==len(steps),self._discovery_prior[i])
            try:
                submit_ms+=self._submit(self._page_cmd,timeout_ns=self._fence_timeout_ns)
            except BaseException:
                if self._pending:self._quarantine.append(self)
                raise
            self._prefix_commands.pop(self._page_cmd)
            offset+=12*step[2][0]
        count=self._discovery_extent["candidate_count"]
        if offset!=12*count or self._page_score_prefix.words!=3*count:
            raise RuntimeError("incomplete discovery score table")
        rows=self._discovery_readback_rows
        values=_read_buffer(self.d,self._page_download[1],(rows,3),np.dtype("uint32"))
        builds=int(self._discovery_runs==0);self._discovery_runs+=1
        return dict(outputs=[values],histories=[],submit_to_fence_ms=submit_ms,
            wall_ms=(time.perf_counter()-start)*1000,submissions=len(steps),fence_waits=len(steps),
            fence_timeout_ns=self._fence_timeout_ns,allocated_payload_bytes=self._bytes,
            host_upload_copy_bytes=self._upload_bytes-upload_start,host_readback_copy_bytes=self._readback_bytes-readback_start,
            diagnostic=False,physical_retirement_certified=False,
            discovery_workspace_builds=builds,
            discovery_full_table_readbacks=int(self._discovery_readback_mode=="full-table"),
            discovery_terminal_decision_readbacks=int(self._discovery_readback_mode=="terminal-decisions"),
            discovery_readback_mode=self._discovery_readback_mode,
            discovery_score_rows=self._discovery_extent["score_rows"],
            discovery_decision_rows=self._discovery_extent["decision_rows"])

    def run_next_discovery(self,packet):
        # The prior shard must have completely retired and returned its
        # independent readback. Reuse only the same generation and lease.
        if (not self.discovery or not self._ran or not self._discovery_runs or
            self._discovery_failed or self._pending or self._poisoned or self._closed or
            self._prefix_transaction is not None or self._prefix_commands or self._leased_owners):
            raise RuntimeError("discovery workspace not retired")
        self.h.validate_owner()
        self.h.resident_generation.validate(self._generation_receipt)
        try:
            self._load_discovery(packet)
            return self._run_discovery_workspace()
        except BaseException:
            self._discovery_failed=True
            raise

    def run(self):
        if self._ran or self._closed or self._poisoned:raise RuntimeError("X369 batch unavailable")
        self._ran=True
        if self.discovery:
            try:return self._run_discovery_workspace()
            except BaseException:
                self._discovery_failed=True
                raise
        start=time.perf_counter()
        try:
            submit_ms=self._submit(self._cmd,timeout_ns=self._fence_timeout_ns)
        except BaseException:
            if self._pending:self._quarantine.append(self)
            raise
        y=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._output_io]
        h=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._history_io]
        return dict(outputs=y,histories=h,submit_to_fence_ms=submit_ms,
            wall_ms=(time.perf_counter()-start)*1000,submissions=1,fence_waits=1,
            fence_timeout_ns=self._fence_timeout_ns,
            allocated_payload_bytes=self._bytes,host_upload_copy_bytes=self._upload_bytes,
            host_readback_copy_bytes=self._readback_bytes,diagnostic=self.diagnostic,
            physical_retirement_certified=False)
