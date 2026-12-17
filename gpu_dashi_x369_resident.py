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

from gpu_dashi_x369_packet import validate_packet,validate_credit_packet,validate_generation_packet,validate_block_packet,validate_repair_packet

class ResidentX369(ResidentFourier):
    """One bounded, externally admitted batch; immutable shared programs,
    history retained on device across all steps; optional diagnostic H copies.
    The existing owner performs the ONE submit/retire and poison handling.
    """
    def __init__(self,handles,packet,*,diagnostic=False,workspace_limit=64<<20,expected_shader_sha256=None,
                 fence_timeout_ns=90_000_000_000,prior_credit=None,prior_windows=0,token_stream_max_windows=0):
        self.credit=packet.get('schema') in ('x369.credit-batch.v2','x369.credit-future.v1') if isinstance(packet,dict) else False
        self.generation=isinstance(packet,dict) and packet.get('schema')=='x369.generation.v1'
        self.block=isinstance(packet,dict) and packet.get('schema')=='x369.block-section.v1'
        self.repair=isinstance(packet,dict) and packet.get('schema')=='x369.block-repair.v1'
        self.table=self.credit or self.block or self.repair
        bank,h,steps=(validate_credit_packet if self.credit else validate_repair_packet if self.repair else validate_block_packet if self.block else validate_generation_packet if self.generation else validate_packet)(packet)
        self.credit_stream=prior_credit is not None
        self.token_stream_max_windows=int(token_stream_max_windows)
        self.credit_cursor=prior_windows
        self._credit_initialised=False
        self._credit_ranges=0
        max_total_win=1_400_000_000 if self.token_stream_max_windows>0 else 1_000_000
        if self.credit_stream:
            if (not self.credit or packet["schema"]!="x369.credit-future.v1" or
                type(prior_windows) is not int or not 0<=prior_windows<=max_total_win or
                prior_windows+packet["windows"]>max_total_win or
                not isinstance(prior_credit,np.ndarray) or prior_credit.dtype!=np.uint32 or
                prior_credit.shape!=(packet["digits"],423) or
                np.any(prior_credit>3*prior_windows)):
                raise ValueError("bounded future credit predecessor")
            h=np.ascontiguousarray(prior_credit)
            self._credit_carrier=tuple(packet[k] for k in ("schema","vocab","width","digits"))
        elif prior_windows!=0:raise ValueError("unbound credit prefix")
        if self.table and diagnostic:raise ValueError('credit uses complete table readback, not history snapshots')
        if type(diagnostic) is not bool or type(workspace_limit) is not int or not 0<workspace_limit<=256<<20:
            raise ValueError("X369 resident resource policy")
        if type(fence_timeout_ns) is not int or not 0 < fence_timeout_ns <= 90_000_000_000:
            raise ValueError("bounded X369 fence timeout")
        self._fence_timeout_ns=fence_timeout_ns
        handles.validate_owner()
        code,self.shader_receipt=build("x369_ternary_credit_batch" if self.credit else "x369_ternary_block_repair" if self.repair else "x369_ternary_block_section" if self.block else "x369_ternary_generation" if self.generation else "x369_ternary_selected_ports","u32")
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
        dev_props=vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        self._dev_props=dev_props  # cffi limits is a borrowed view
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
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,maxSets=len(steps),poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=8*len(steps))]),None),vk.vkDestroyDescriptorPool)
        sets=vk.vkAllocateDescriptorSets(d,vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,descriptorPool=pool,descriptorSetCount=len(steps),pSetLayouts=[sl]*len(steps)))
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
        cmd=self._command();self._begin(cmd);effects=[]
        def alloc(n):
            if n<=0 or n%4 or n>props.maxStorageBufferRange:raise ValueError("X369 storage range")
            return (self._alloc(n),n,Prefix(self.h.resident_generation,self._generation_receipt,n//4))
        def upload(a):
            a=np.ascontiguousarray(a);buf,n,p=alloc(a.nbytes)
            io=self._alloc(n,True);_write_buffer(d,io[1],a);self._copy(cmd,io[0],buf[0],n)
            self._upload_bytes+=n
            effects.append((p,"replace",0,n//4));
            if self.credit_stream and a.size==36*self._credit_carrier[3] and a.ndim==1:
                self._credit_input_staging=io
            return buf,n,p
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
        if self.credit_stream:
            # Seed the persistent bank once. Reuse the same allocations,
            # descriptor set, command and mapped histogram staging on every
            # retired range; never reupload cumulative credit in this session.
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd,effects)
            self._credit_init_cmd=cmd
            cmd=self._command();self._begin(cmd);effects=[]
            X,_,_=items[0];buf,n,p=X
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd,self._credit_input_staging[0],buf[0],n)
            effects.append((p,"replace",0,n//4))
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT|vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_ACCESS_TRANSFER_WRITE_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT,
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT)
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
            if not self.table or self.credit_stream:effects.append((H[2],"preserve",0,H[1]//4))
            effects.append((Y[2],"replace",0,Y[1]//4))
            vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,[ds],0,None)
            params=[int(v) for v in push]
            if self.credit_stream:params[2]=0  # explicit persistent mode, mass derived on device
            data=vk.ffi.new("uint32_t[4]",params)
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
        if self.credit_stream and self.token_stream_max_windows>0:
            self._setup_token_stream(d,sl,layout,pipeline,sets[0],items[0],H,steps[0],props)

    def _setup_token_stream(self,d,sl,credit_layout,credit_pipeline,credit_ds,item0,H,step0,props):
        max_w=self.token_stream_max_windows
        hcode,_=build("x369_ternary_token_hist","u32")
        hbindings=[vk.VkDescriptorSetLayoutBinding(binding=i,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(2)]
        hsl=self._own(vk.vkCreateDescriptorSetLayout(d,vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,bindingCount=2,pBindings=hbindings),None),vk.vkDestroyDescriptorSetLayout)
        hlayout=self._own(vk.vkCreatePipelineLayout(d,vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,setLayoutCount=1,pSetLayouts=[hsl],
            pushConstantRangeCount=1,pPushConstantRanges=[vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,offset=0,size=16)]),None),vk.vkDestroyPipelineLayout)
        hpool=self._own(vk.vkCreateDescriptorPool(d,vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,maxSets=1,poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=2)]),None),vk.vkDestroyDescriptorPool)
        hds=vk.vkAllocateDescriptorSets(d,vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,descriptorPool=hpool,descriptorSetCount=1,pSetLayouts=[hsl]))[0]
        hmod=self._own(vk.vkCreateShaderModule(d,vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(hcode),pCode=hcode),None),vk.vkDestroyShaderModule)
        hent=vk.ffi.new("char[]",b"main")
        hpipe=self._own(vk.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=hmod,pName=hent),
            layout=hlayout)],None)[0],vk.vkDestroyPipeline)
        tbytes=max_w*12
        if tbytes>props.maxStorageBufferRange:raise ValueError("token stream exceeds maxStorageBufferRange")
        self._token_staging=self._alloc(tbytes,True)
        self._token_dev=self._alloc(tbytes)
        self._token_dev_prefix=Prefix(self.h.resident_generation,self._generation_receipt,tbytes//4)
        X,_,Y=item0
        writes=[
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,dstSet=hds,dstBinding=0,
                descriptorCount=1,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=self._token_dev[0],offset=0,range=tbytes)]),
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,dstSet=hds,dstBinding=1,
                descriptorCount=1,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=X[0][0],offset=0,range=X[1])]),
        ]
        vk.vkUpdateDescriptorSets(d,2,writes,0,None)
        self._token_ctx=(hlayout,hpipe,hds,credit_layout,credit_pipeline,credit_ds,X,H,Y,step0[2])
        self._token_cmds={}

    def _build_token_cmd(self,n_win,readback):
        key=(n_win,bool(readback))
        if key in self._token_cmds:return self._token_cmds[key]
        hlayout,hpipe,hds,clayout,cpipe,cds,X,H,Y,push=self._token_ctx
        cmd=self._command();self._begin(cmd);effects=[]
        tbytes=n_win*12
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd,self._token_staging[0],self._token_dev[0],tbytes)
        vk.vkCmdFillBuffer(cmd,X[0][0],0,X[1],0)
        effects.append((self._token_dev_prefix,"replace",0,tbytes//4))
        effects.append((X[2],"replace",0,X[1]//4))
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkCmdBindPipeline(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,hpipe)
        vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,hlayout,0,1,[hds],0,None)
        digits=int(push[0])
        hdata=vk.ffi.new("uint32_t[4]",[n_win,digits,0,0])
        vk.vkCmdPushConstants(cmd,hlayout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,16,hdata)
        vk.vkCmdDispatch(cmd,(n_win+255)//256,1,1)
        effects.append((self._token_dev_prefix,"read",0,tbytes//4))
        effects.append((X[2],"read",0,X[1]//4))
        self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_ACCESS_SHADER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkCmdBindPipeline(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,cpipe)
        vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,clayout,0,1,[cds],0,None)
        params=[int(v) for v in push];params[2]=0
        cdata=vk.ffi.new("uint32_t[4]",params)
        vk.vkCmdPushConstants(cmd,clayout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,16,cdata)
        vk.vkCmdDispatch(cmd,int(push[3]),1,1)
        effects.append((X[2],"read",0,X[1]//4))
        effects.append((H[2],"preserve",0,H[1]//4))
        effects.append((Y[2],"replace",0,Y[1]//4))
        if readback:
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT,vk.VK_ACCESS_TRANSFER_READ_BIT)
            io,shape=self._output_io[0]
            self._copy(cmd,Y[0][0],io[0],Y[1])
            effects.append((Y[2],"read",0,Y[1]//4))
            self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
                vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd,effects)
        self._token_cmds[key]=cmd
        return cmd

    def run_token_range(self,tokens_u32,start,readback=False):
        if not self.credit_stream or self.token_stream_max_windows<=0 or self._closed or self._poisoned or self._pending:
            raise RuntimeError("token stream unavailable")
        self.h.validate_owner()
        self.h.resident_generation.validate(self._generation_receipt)
        if type(start) is not int or start!=self.credit_cursor:
            raise ValueError("noncontiguous token credit range")
        if (not isinstance(tokens_u32,np.ndarray) or tokens_u32.dtype!=np.uint32 or
            tokens_u32.ndim!=2 or tokens_u32.shape[1]!=3 or
            not 1<=tokens_u32.shape[0]<=self.token_stream_max_windows or
            start+tokens_u32.shape[0]>1_400_000_000):
            raise ValueError("token stream batch extent")
        n_win=int(tokens_u32.shape[0])
        began=time.perf_counter();init_ms=0.
        try:
            if not self._credit_initialised:
                init_ms=self._submit(self._credit_init_cmd,timeout_ns=self._fence_timeout_ns)
                self._credit_initialised=True
            arr=np.ascontiguousarray(tokens_u32)
            _write_buffer(self.d,self._token_staging[1],arr)
            cmd=self._build_token_cmd(n_win,readback)
            submit_ms=self._submit(cmd,timeout_ns=self._fence_timeout_ns)
            y=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._output_io] if readback else []
        except BaseException:
            if self._pending:self._quarantine.append(self)
            self._poisoned=True
            raise
        self.credit_cursor+=n_win;self._credit_ranges+=1
        return dict(outputs=y,histories=[],submit_to_fence_ms=submit_ms+init_ms,
            wall_ms=(time.perf_counter()-began)*1000,
            submissions=2 if self._credit_ranges==1 else 1,
            fence_waits=2 if self._credit_ranges==1 else 1,
            resident_ranges=self._credit_ranges,allocated_payload_bytes=self._bytes,
            cumulative_device_owned=True,physical_retirement_certified=False)

    def run_range(self,packet,start):
        if not self.credit_stream or self._closed or self._poisoned or self._pending:
            raise RuntimeError("future credit stream unavailable")
        self.h.validate_owner()
        self.h.resident_generation.validate(self._generation_receipt)
        if type(start) is not int or start!=self.credit_cursor:
            raise ValueError("noncontiguous future credit range")
        _,_,steps=validate_credit_packet(packet)
        if (tuple(packet[k] for k in ("schema","vocab","width","digits"))!=self._credit_carrier or
            start+packet["windows"]>1_000_000):
            raise ValueError("future credit stream carrier or prefix bound")
        # The same device allocation is retained across fences. Host sees
        # snapshots for independent verification, not to update the bank.
        began=time.perf_counter();init_ms=0.
        try:
            if not self._credit_initialised:
                init_ms=self._submit(self._credit_init_cmd,timeout_ns=self._fence_timeout_ns)
                self._credit_initialised=True
            _write_buffer(self.d,self._credit_input_staging[1],steps[0][0])
            submit_ms=self._submit(self._cmd,timeout_ns=self._fence_timeout_ns)
            y=[_read_buffer(self.d,io[1],shape,np.dtype("uint32")) for io,shape in self._output_io]
        except BaseException:
            if self._pending:self._quarantine.append(self)
            # Never retry an ambiguous advanced bank.
            self._poisoned=True
            raise
        self.credit_cursor+=packet["windows"];self._credit_ranges+=1
        return dict(outputs=y,histories=[],submit_to_fence_ms=submit_ms+init_ms,
            wall_ms=(time.perf_counter()-began)*1000,
            submissions=2 if self._credit_ranges==1 else 1,
            fence_waits=2 if self._credit_ranges==1 else 1,
            resident_ranges=self._credit_ranges,allocated_payload_bytes=self._bytes,
            cumulative_device_owned=True,physical_retirement_certified=False)

    def run(self):
        if self.credit_stream:raise RuntimeError("use explicit range admission for persistent credit")
        if self._ran or self._closed or self._poisoned:raise RuntimeError("X369 batch unavailable")
        self._ran=True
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
