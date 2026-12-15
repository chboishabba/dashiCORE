"""Resident native FFT receiver on the existing shared VulkanHandles.

No CPU fallback. Single externally synchronized queue owner; no concurrent
use of handles while this object executes. Fence success precedes reuse.
"""
from pathlib import Path
from gpu_dashi_fourier_plan import dispatch_groups, FUSED_TILE
from gpu_dashi_descriptor_admission import spans as descriptor_spans, fp_spans, admit as admit_descriptors
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_prefix_receipts import Prefix,PrefixTransaction,shader_effects
from gpu_dashi_metadata_admission import check_metadata,check_fp_metadata,check_tensor_request
import ctypes
import time
import numpy as np
from gpu_vulkan_dispatcher import vk, HOST_VISIBLE_COHERENT, _write_buffer, _read_buffer
from gpu_dashi_shader_build import build as build_shader

class ResidentFourier:
    # Constructor failure after uncertain submission must retain all borrowed owners.
    _quarantine=[]
    def __init__(self,handles,plan,*,_metadata_owner=None,_device_bindings=None,timing=False):
        if vk is None: raise RuntimeError("Vulkan unavailable")
        if plan.dtype==np.dtype("complex128") and not handles.shader_float64_enabled:
            raise RuntimeError("shaderFloat64 not enabled on shared device")
        from gpu_dashi_audio_projection import validate_audio_plan
        validate_audio_plan(plan)
        if plan.algorithm in ("audio-projection","audio-magnitude-cache") and _device_bindings:
            raise ValueError("audio graph requires its own original input allocation")
        check_tensor_request(plan)
        from gpu_dashi_heisenberg import validate_plan as validate_heisenberg_plan
        validate_heisenberg_plan(plan)
        if plan.algorithm=="heisenberg-369" and _device_bindings:
            raise ValueError("Heisenberg plan requires its complete original input")
        handles.validate_owner()
        self.h=handles;self.p=plan;self.d=handles.device
        self.timing=bool(timing);self.query_pool=None;self.last_gpu_ms=None
        self._cleanup=[];self._pending=False;self._poisoned=False;self._closed=False
        self._loaded=False;self._ran=False;self._batch=False
        self._metadata_owner=_metadata_owner;self._borrowers=0;self._borrowed=False
        self._metadata={}
        self._device_user=None;self._leased_owners=[]
        self._prefix_commands={};self._prefix_transaction=None
        # Private trusted graph bindings: (stage,binding) -> (owner,buffer index,byte range).
        # Only explicit internal commands may submit these plans; normal upload/run_io refuses.
        self._device_bindings=dict(_device_bindings or {})
        if plan.algorithm=="audio-delta-query":
            from gpu_dashi_audio_nested import validate_audio_binding
            validate_audio_binding(plan,self._device_bindings)
        if plan.algorithm=="resident-fibre-edit":
            from gpu_dashi_cached_query import validate_cache_owner
            validate_cache_owner(plan,self._device_bindings)
        if plan.algorithm in ("cached-fibre-query","cached-extension-query") or any(op.kind=="fibre_cached_consume" for op in plan.ops):
            from gpu_dashi_cached_query import validate_cached_query
            validate_cached_query(plan,self._device_bindings)
        if plan.algorithm=="device-refine" or any(op.kind in ("refine_tensor_project","refine_field_project","refine_finish") for op in plan.ops):
            from gpu_dashi_refinement_layout import validate_refinement_bindings
            validate_refinement_bindings(plan,self._device_bindings)
            from gpu_dashi_cached_query import validate_refinement_geometry
            validate_refinement_geometry(plan,self._device_bindings)
        self._device_owners=[]
        for (stage,binding),(owner,index,nbytes) in self._device_bindings.items():
            if (not 0<=stage<len(plan.ops) or not 0<=binding<4 or owner.h is not handles or
                owner._closed or owner._pending or owner._poisoned or owner._batch or owner._device_user is not None or index not in (0,1) or
                not 0<nbytes<=owner._buffer_sizes[index]):
                raise ValueError("invalid resident graph binding")
            if owner not in self._device_owners:self._device_owners.append(owner)
        if _metadata_owner is not None and self._device_bindings:raise ValueError("combined metadata/device borrowing unsupported")
        if _metadata_owner is not None:
            if (_metadata_owner.h is not handles or _metadata_owner.p is not plan or
                _metadata_owner._closed or _metadata_owner._pending or _metadata_owner._poisoned or
                _metadata_owner._metadata_owner is not None):
                raise ValueError("incompatible immutable metadata owner")
            self._metadata=_metadata_owner._metadata
        # Compile and validate the exact original source before any resident
        # allocation or generation lease. The same builder is used by host gates.
        start=time.perf_counter()
        precision="u32" if plan.dtype==np.dtype("uint32") else ("f64" if plan.dtype==np.dtype("complex128") else "f32")
        self._shader_artifacts={kind:build_shader(kind,precision)
                                for kind in sorted({op.kind for op in plan.ops})}
        self.shader_build_receipts={kind:receipt for kind,(_,receipt) in self._shader_artifacts.items()}
        self._generation_receipt=handles.resident_generation.admit()
        for owner in self._device_owners:owner._borrowers+=1
        try:
            self._build()
        except BaseException:
            if not self._pending:self.close()
            else:self._quarantine.append(self)
            raise
        if self._metadata_owner is not None:
            self._metadata_owner._borrowers+=1;self._borrowed=True
        self._shader_artifacts.clear()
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

    def _mutable_owner_closure(self):
        # A graph owner can itself alias another graph's device buffers.
        # Retain the complete transitive owner closure for each submission.
        seen={id(self)};owners=[];todo=list(self._device_owners)
        while todo:
            o=todo.pop()
            if id(o) in seen:continue
            seen.add(id(o));owners.append(o);todo.extend(o._device_owners)
        return owners

    def _record_prefix_effects(self,cmd,effects):
        if cmd in self._prefix_commands:raise RuntimeError("duplicate command receipt")
        self._prefix_commands[cmd]=tuple(effects)

    def _enqueue(self,commands):
        # Queue access and this lease transition use the original externally
        # synchronized single-owner contract. No thread-safety claim.
        self.h.validate_owner()
        self.h.resident_generation.validate(self._generation_receipt)
        if self._pending or self._poisoned or self._closed or self._device_user is not None:
            raise RuntimeError("resident plan cannot submit")
        owners=self._mutable_owner_closure()
        if any(o._closed or o._pending or o._poisoned or o._batch or o._device_user is not None for o in owners):
            raise RuntimeError("borrowed device owner unavailable")
        if not commands: raise ValueError("empty submission")
        if self._leased_owners or self._prefix_transaction is not None:raise RuntimeError("stale submission lease")
        if any(cmd not in self._prefix_commands for cmd in commands):raise RuntimeError("unrecorded command effects")
        transaction=PrefixTransaction(self.h.resident_generation,
            (effect for cmd in commands for effect in self._prefix_commands[cmd]))
        self._prefix_transaction=transaction
        for o in owners:o._device_user=self
        self._leased_owners=owners
        self._pending=True
        self._submit_start=time.perf_counter()
        try:
            # Fail closed even if the binding returns a non-success VkResult
            # rather than raising. Do not reopen uncertain device resources.
            result=vk.vkResetFences(self.d,1,[self.fence])
            if result is not None and result!=vk.VK_SUCCESS:raise RuntimeError("fence reset unsuccessful")
            result=vk.vkQueueSubmit(self.h.queue,1,[vk.VkSubmitInfo(
                sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,commandBufferCount=len(commands),pCommandBuffers=commands)],self.fence)
            if result is not None and result!=vk.VK_SUCCESS:raise RuntimeError("queue submit unsuccessful")
        except BaseException:
            self._poisoned=True
            self.h.resident_generation.poison(self._generation_receipt)
            raise

    def _retire(self, *, timeout_ns=90_000_000_000):
        if type(timeout_ns) is not int or not 0 < timeout_ns <= 90_000_000_000:
            raise ValueError("bounded resident fence timeout")
        if not self._pending or self._poisoned or self._closed:
            raise RuntimeError("no admissible in-flight submission")
        try:
            result=vk.vkWaitForFences(self.d,1,[self.fence],vk.VK_TRUE,timeout_ns)
            if result is not None and result!=vk.VK_SUCCESS:raise RuntimeError("fence wait unsuccessful")
            if any(o._device_user is not self for o in self._leased_owners):
                raise RuntimeError("borrowed device lease changed before retirement")
            if self._prefix_transaction is None:raise RuntimeError("missing in-flight prefix transaction")
            self._prefix_transaction.commit()
        except BaseException:
            self._poisoned=True
            # Keep all leases and resource references on uncertain retirement.
            self.h.resident_generation.poison(self._generation_receipt)
            raise
        for o in self._leased_owners:o._device_user=None
        self._leased_owners=[]
        self._prefix_transaction=None
        self._pending=False
        return (time.perf_counter()-self._submit_start)*1000

    def _submit(self,cmd,*,timeout_ns=90_000_000_000):
        if type(timeout_ns) is not int or not 0 < timeout_ns <= 90_000_000_000:
            raise ValueError("bounded resident fence timeout")
        self._enqueue([cmd])
        return self._retire(timeout_ns=timeout_ns)

    def _build(self):
        p=self.p;d=self.d
        dev_props=vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        self._dev_props=dev_props
        props=dev_props.limits
        if (p.capacity*p.dtype.itemsize>props.maxStorageBufferRange or
            (p.capacity+63)//64>props.maxComputeWorkGroupCount[0] or
            props.maxComputeWorkGroupInvocations<64 or props.maxComputeWorkGroupSize[0]<64):
            raise ValueError("physical device limits exceeded")
        for op in p.ops:
            groups=dispatch_groups(op)
            if groups>props.maxComputeWorkGroupCount[0]:
                raise ValueError("plan dispatch count exceeds device limit")
        if any(op.kind in ("fused","tiled","batch_tiled","ntt_tiled","ntt_two_forward","ntt_dual","eisenstein_tiled","crt_shell_ntt") for op in p.ops):
            lds=2*FUSED_TILE*(8 if any(op.kind=="eisenstein_tiled" for op in p.ops) else p.dtype.itemsize)
            if lds>props.maxComputeSharedMemorySize:
                raise ValueError("fused LDS resource limit exceeded")
        if any(op.kind=="heisenberg" for op in p.ops) and props.maxComputeSharedMemorySize<486*p.dtype.itemsize:
            raise ValueError("Heisenberg LDS resource limit exceeded")
        if any(op.kind in ("audio_project","audio_sparse_project","audio_delta_project") for op in p.ops) and props.maxComputeSharedMemorySize<64*p.dtype.itemsize:
            raise ValueError("audio projection LDS limit")
        if any(op.kind in ("packed_eisenstein","rank20_eisenstein","geometric_eisenstein","spectral_delta","spectral_successor") for op in p.ops) and props.maxComputeSharedMemorySize<512:
            raise ValueError("packed reduction LDS limit exceeded")
        if any(op.kind in ("fibre_project","refine_tensor_project") for op in p.ops) and props.maxComputeSharedMemorySize<2304:
            raise ValueError("coarse fibre projection LDS limit")
        if any(op.kind in ("fibre_consume","fibre_cached_consume","extension_project","extension_consume","extension_product_consume","refine_field_project","crt_shell_project") for op in p.ops) and props.maxComputeSharedMemorySize<512:
            raise ValueError("coarse fibre consumer LDS limit")
        if any(op.kind=="swar_phase" for op in p.ops) and props.maxComputeSharedMemorySize<2048:
            raise ValueError("SWAR phase pipeline LDS limit")
        if any(op.kind=="carry_block_status" for op in p.ops) and (props.maxComputeWorkGroupInvocations<256 or props.maxComputeWorkGroupSize[0]<256 or props.maxComputeSharedMemorySize<4096):
            raise ValueError("hierarchical carry block resources")
        self.pool=self._own(vk.vkCreateCommandPool(d,vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,queueFamilyIndex=self.h.queue_family_index),None),vk.vkDestroyCommandPool)
        self.fence=self._own(vk.vkCreateFence(d,vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO),None),vk.vkDestroyFence)
        size=p.capacity*p.dtype.itemsize
        # Specialized private graphs have no need for unused local input/staging.
        self._direct_query=(p.algorithm in ("cached-fibre-query","cached-extension-query","audio-delta-query") and
            len(p.ops)==1 and set(self._device_bindings)=={(0,0)} and p.ops[0].n==p.result_n)
        self._refine_graph=(p.algorithm=="device-refine" and len(p.ops)==2 and
            set(self._device_bindings)=={(0,0),(1,1),(1,3)})
        if self._direct_query:
            owner,index,nbytes=self._device_bindings[0,0]
            result=p.result_n*p.dtype.itemsize
            self.buffers=[owner.buffers[index],self._buffer(result)]
            self._buffer_sizes=[nbytes,result];self.io=self._buffer(result,True)
        elif self._refine_graph:
            owner,index,nbytes=self._device_bindings[0,0]
            partial=p.ops[0].n*p.dtype.itemsize
            self.buffers=[owner.buffers[index],self._buffer(partial)]
            self._buffer_sizes=[nbytes,partial];self.io=None
        else:
            self.buffers=[self._buffer(size),self._buffer(size)]
            self._buffer_sizes=[size,size];self.io=self._buffer(size,True)
        routes=tuple((i%2,(i+1)%2,-1) for i in range(len(p.ops)))
        final=len(p.ops)%2
        if p.algorithm=="dual-limb-integer":
            if self._device_bindings:raise ValueError("carry graph cannot borrow external buffers")
            from gpu_dashi_limb_integer import carry_routes
            routes,scratch,final=carry_routes(p)
            for words in scratch:
                if words*4>props.maxStorageBufferRange:raise ValueError("carry summary resource")
                self.buffers.append(self._buffer(words*4));self._buffer_sizes.append(words*4)
        # The same allocation prefix object follows every physical alias.
        self._prefixes=[Prefix(self.h.resident_generation,self._generation_receipt,n//4) for n in self._buffer_sizes]
        if self._direct_query or self._refine_graph:
            owner,index,_=self._device_bindings[0,0]
            self._prefixes[0]=owner._prefixes[index]
        # Logical initialized extents, independently of allocation sizes.
        # Private graph imports are declared here; their actual initialization
        # and physical retirement are separate runtime obligations.
        imports={(i,j):((id(owner),index),nbytes//4)
                 for (i,j),(owner,index,nbytes) in self._device_bindings.items()}
        if any(nbytes%4 for _,_,nbytes in self._device_bindings.values()):
            raise ValueError("unaligned borrowed descriptor")
        initial={} if self._direct_query or self._refine_graph else {0:p.n*p.dtype.itemsize//4}
        logical_final=None if self._refine_graph else (0 if p.algorithm=="resident-fibre-edit" else final)
        self.producer_span_receipts,_=check_flow(p.ops,routes,initial,logical_final,
            p.result_n*p.dtype.itemsize//4,p.dtype.itemsize//4,p.dtype==np.dtype("uint32"),imports)
        borrowed_prefixes={(i,j):owner._prefixes[index] for (i,j),(owner,index,_) in self._device_bindings.items()}
        compute_effects=shader_effects(p.ops,routes,self.producer_span_receipts,self._prefixes,borrowed_prefixes)
        # Validate original metadata values after extent admission, before
        # recording or submitting metadata transfers. Cache per immutable table.
        seen_metadata=set()
        self.metadata_content_coverage=tuple(
            (op.kind,check_metadata(op,seen_metadata) if p.dtype==np.dtype("uint32") else check_fp_metadata(op,p.dtype,seen_metadata))
            for op in p.ops)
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
            code,_=self._shader_artifacts[kind]
            module=self._own(vk.vkCreateShaderModule(d,vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,codeSize=len(code),pCode=code),None),vk.vkDestroyShaderModule)
            pipelines[kind]=self._own(vk.vkCreateComputePipelines(d,vk.VK_NULL_HANDLE,1,[
                vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                stage=vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=module,pName="main"),layout=layout)],None)[0],vk.vkDestroyPipeline)
        upload=None
        if self._metadata_owner is None:
            upload=self._command();self._begin(upload)
        metadata=self._metadata
        def table(a):
            key=id(a)
            if key not in metadata:
                if self._metadata_owner is not None:
                    raise RuntimeError("shared immutable table absent")
                if a.nbytes>props.maxStorageBufferRange: raise ValueError("metadata exceeds device limit")
                dst=self._buffer(a.nbytes);src=self._buffer(a.nbytes,True)
                _write_buffer(d,src[1],a);self._copy(upload,src[0],dst[0],a.nbytes)
                metadata[key]=(dst[0],a.nbytes)
            return metadata[key]
        self.descriptor_span_coverage=[]
        for i,(op,ds) in enumerate(zip(p.ops,sets)):
            a=table(op.table);b=table(op.phase) if op.phase is not None else a
            src,dst,aux=routes[i]
            infos=[(self.buffers[src][0],self._buffer_sizes[src]),(self.buffers[dst][0],self._buffer_sizes[dst]),a,b]
            if aux>=0:infos[2]=(self.buffers[aux][0],self._buffer_sizes[aux])
            for j in range(4):
                if (i,j) in self._device_bindings:
                    owner,index,nbytes=self._device_bindings[i,j]
                    infos[j]=(owner.buffers[index][0],nbytes)
            if p.dtype==np.dtype("uint32"):
                required=descriptor_spans(op.kind,op.params,op.n,op.table,op.phase)
            elif p.dtype in (np.dtype("complex64"),np.dtype("complex128")):
                required=fp_spans(op.kind,op.params,op.n,op.table,op.phase,p.dtype.itemsize//4)
            else:
                raise ValueError("unsupported descriptor dtype")
            covered=admit_descriptors(op.kind,infos,required,props.maxStorageBufferRange)
            if not covered:
                raise ValueError(f"unadmitted descriptor stage: {op.kind}")
            self.descriptor_span_coverage.append((op.kind,covered))
            writes=[vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds,dstBinding=j,descriptorCount=1,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=buf,offset=0,range=n)]) for j,(buf,n) in enumerate(infos)]
            vk.vkUpdateDescriptorSets(d,len(writes),writes,0,None)
        if upload is not None:
            self._barrier(upload,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT)
            vk.vkEndCommandBuffer(upload);self._record_prefix_effects(upload,());self._submit(upload)
        self.compute=self._command();self._begin(self.compute)
        if self.timing:
            families=vk.vkGetPhysicalDeviceQueueFamilyProperties(self.h.physical_device)
            self.timestamp_bits=int(families[self.h.queue_family_index].timestampValidBits)
            self.timestamp_period=float(props.timestampPeriod)
            if not 1<=self.timestamp_bits<=64 or not np.isfinite(self.timestamp_period) or self.timestamp_period<=0:
                raise ValueError("queue timestamp unsupported")
            self.query_pool=self._own(vk.vkCreateQueryPool(d,vk.VkQueryPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                queryType=vk.VK_QUERY_TYPE_TIMESTAMP,queryCount=2),None),vk.vkDestroyQueryPool)
            vk.vkCmdResetQueryPool(self.compute,self.query_pool,0,2)
            vk.vkCmdWriteTimestamp(self.compute,vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,self.query_pool,0)
        if self._device_bindings:
            self._barrier(self.compute,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT,
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT)
        for op,ds in zip(p.ops,sets):
            vk.vkCmdBindPipeline(self.compute,vk.VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[op.kind])
            vk.vkCmdBindDescriptorSets(self.compute,vk.VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,[ds],0,None)
            data=(ctypes.c_uint32*len(op.params))(*op.params)
            vk.vkCmdPushConstants(self.compute,layout,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,ctypes.sizeof(data),data)
            groups=dispatch_groups(op)
            vk.vkCmdDispatch(self.compute,groups,1,1)
            self._barrier(self.compute,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_SHADER_READ_BIT,
                vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        if self.query_pool is not None:
            vk.vkCmdWriteTimestamp(self.compute,vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,self.query_pool,1)
        vk.vkEndCommandBuffer(self.compute)
        self._record_prefix_effects(self.compute,compute_effects)
        self.final=final
        self._record_io()

    def _record_io(self):
        n=self.p.n*self.p.dtype.itemsize
        result_bytes=self.p.result_n*self.p.dtype.itemsize
        if self._refine_graph:
            self.upload_cmd=None;self.download_cmd=None;return
        self.upload_cmd=None
        if not self._direct_query:
            self.upload_cmd=self._command();self._begin(self.upload_cmd)
            self._copy(self.upload_cmd,self.io[0],self.buffers[0][0],n)
            self._barrier(self.upload_cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_SHADER_READ_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT)
            vk.vkEndCommandBuffer(self.upload_cmd)
            self._record_prefix_effects(self.upload_cmd,((self._prefixes[0],"replace",0,n//4),))
        self.download_cmd=self._command();self._begin(self.download_cmd)
        # The staging buffer was read by upload and is now overwritten by
        # download. Include the transfer read->write dependency even for N=1.
        self._barrier(self.download_cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT|vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_ACCESS_TRANSFER_READ_BIT|vk.VK_ACCESS_SHADER_WRITE_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT|vk.VK_ACCESS_TRANSFER_READ_BIT)
        self._copy(self.download_cmd,self.buffers[self.final][0],self.io[0],result_bytes)
        self._barrier(self.download_cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(self.download_cmd)
        self._record_prefix_effects(self.download_cmd,((self._prefixes[self.final],"read",0,result_bytes//4),))

    def upload(self,x):
        self.h.resident_generation.validate(self._generation_receipt)
        if self._device_bindings:raise RuntimeError("explicit resident graph submission required")
        if self._closed or self._poisoned or self._pending or self._batch or self._device_user is not None: raise RuntimeError("plan unavailable")
        if x.shape!=(self.p.n,) or x.dtype!=self.p.dtype or not x.flags.c_contiguous:
            raise ValueError("explicit input shape, dtype and layout required")
        if self.p.modulus is not None and self.p.algorithm!="packed-dense-tensor" and np.any(x>=self.p.modulus):
            raise ValueError("noncanonical residue input")
        if self.p.algorithm=="rank20-selected-tensor":
            from gpu_dashi_rank20 import validate_rank20
            validate_rank20(x)
        if self.p.algorithm=="c9-rank15-batch":
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[0])
        if self.p.algorithm=="geometric-selected-tensor":
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[1])
        if self.p.algorithm in ("swar-phase-pipeline","packed-dense-tensor","c9-rank-bounded","coarse-fine-mask"):
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[0])
        if self.p.algorithm=="resident-successor":
            from gpu_dashi_resident_successor import validate_successor_words
            validate_successor_words(self.p,x)
        if self.p.algorithm=="spectral-delta":
            from gpu_dashi_spectral_delta import validate_delta_words
            validate_delta_words(self.p,x)
        if self.p.algorithm in ("dual-signed-product","dual-limb-product","dual-limb-integer"):
            from gpu_dashi_dual_product import validate_dual_input
            validate_dual_input(self.p,x)
        _write_buffer(self.d,self.io[1],x)
        t=self._submit(self.upload_cmd);self._loaded=True;self._ran=False
        return t

    def execute(self):
        self.h.resident_generation.validate(self._generation_receipt)
        if self._device_bindings:raise RuntimeError("explicit resident graph submission required")
        if not self._loaded or self._ran: raise RuntimeError("upload fresh input before execute")
        if self._closed or self._poisoned or self._pending or self._batch or self._device_user is not None: raise RuntimeError("plan unavailable")
        t=0 if self.compute is None else self._submit(self.compute)
        self.last_gpu_ms=self._read_gpu_ms(t) if self.query_pool is not None else None
        self._ran=True
        return t

    def _read_gpu_ms(self,wall_ms):
        if wall_ms*1e6>=self.timestamp_period*(1<<self.timestamp_bits):
            raise RuntimeError("ambiguous timestamp wrap")
        ticks=vk.ffi.new("uint64_t[2]")
        vk.vkGetQueryPoolResults(self.d,self.query_pool,0,2,16,ticks,8,vk.VK_QUERY_RESULT_64_BIT)
        delta=(int(ticks[1])-int(ticks[0]))&((1<<self.timestamp_bits)-1)
        return delta*self.timestamp_period/1e6

    def download(self):
        self.h.resident_generation.validate(self._generation_receipt)
        if self._device_bindings:raise RuntimeError("explicit resident graph submission required")
        if not self._ran or self._closed or self._poisoned or self._pending or self._batch or self._device_user is not None: raise RuntimeError("no completed result")
        t=self._submit(self.download_cmd)
        return _read_buffer(self.d,self.io[1],(self.p.result_n,),self.p.dtype),t

    def submit_io(self,x):
        """Enqueue upload, complete compute plan, download in one submission.

        The caller must retire this slot before writing its staging memory,
        recording/submitting its commands again, or releasing any resources.
        Queue access is externally synchronized, as with the original owner.
        """
        self.h.resident_generation.validate(self._generation_receipt)
        if self._device_bindings:raise RuntimeError("explicit resident graph submission required")
        if self._pending or self._batch or self._poisoned or self._closed or self._device_user is not None:
            raise RuntimeError("slot not available")
        if x.shape!=(self.p.n,) or x.dtype!=self.p.dtype or not x.flags.c_contiguous:
            raise ValueError("explicit input shape, dtype and layout required")
        if self.p.modulus is not None and self.p.algorithm!="packed-dense-tensor" and np.any(x>=self.p.modulus):
            raise ValueError("noncanonical residue input")
        if self.p.algorithm=="rank20-selected-tensor":
            from gpu_dashi_rank20 import validate_rank20
            validate_rank20(x)
        if self.p.algorithm=="c9-rank15-batch":
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[0])
        if self.p.algorithm=="geometric-selected-tensor":
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[1])
        if self.p.algorithm in ("swar-phase-pipeline","packed-dense-tensor","c9-rank-bounded","coarse-fine-mask"):
            from gpu_dashi_c9_rank import validate_c9_rank
            validate_c9_rank(x,self.p.ops[0].params[0])
        if self.p.algorithm=="resident-successor":
            from gpu_dashi_resident_successor import validate_successor_words
            validate_successor_words(self.p,x)
        if self.p.algorithm=="spectral-delta":
            from gpu_dashi_spectral_delta import validate_delta_words
            validate_delta_words(self.p,x)
        if self.p.algorithm in ("dual-signed-product","dual-limb-product","dual-limb-integer"):
            from gpu_dashi_dual_product import validate_dual_input
            validate_dual_input(self.p,x)
        _write_buffer(self.d,self.io[1],x)
        self._loaded=False;self._ran=False;self._batch=True
        commands=[self.upload_cmd]
        if self.compute is not None:commands.append(self.compute)
        commands.append(self.download_cmd)
        try:
            self._enqueue(commands)
        except BaseException:
            if not self._pending:self._batch=False
            raise

    def retire_io(self):
        self.h.resident_generation.validate(self._generation_receipt)
        if not self._batch:raise RuntimeError("no outstanding IO submission")
        t=self._retire()
        out=_read_buffer(self.d,self.io[1],(self.p.result_n,),self.p.dtype)
        self._batch=False
        return out,t

    def run_io(self,x):
        self.submit_io(x)
        return self.retire_io()

    def close(self):
        if self._closed:return
        self.h.resident_generation.validate(self._generation_receipt)
        if self._pending or self._batch or self._device_user is not None or self._leased_owners:
            raise RuntimeError("outstanding or uncertain submission retirement; retain resources")
        if self._borrowers:
            raise RuntimeError("immutable metadata still borrowed")
        for release in reversed(self._cleanup):release()
        self._cleanup.clear();self._prefix_commands.clear();self._closed=True
        if self._borrowed:
            self._metadata_owner._borrowers-=1;self._borrowed=False
        for owner in self._device_owners:owner._borrowers-=1
        self._device_owners.clear()
        self.h.resident_generation.release(self._generation_receipt)


class FourierPipeline:
    """Bounded independent slots on the existing queue; one producer thread.

    No claim of simultaneous execution on one queue. Slot zero owns immutable
    GPU tables; later slots borrow them and own separate commands and amplitudes.
    No slot is reusable until its ticket has retired and the host result copied.
    """
    def __init__(self,handles,plan,slots=2,workspace_limit=256<<20):
        if not isinstance(slots,int) or not 1<=slots<=16:
            raise ValueError("bounded slot count required")
        per_slot=3*plan.capacity*plan.dtype.itemsize
        if plan.algorithm=="dual-limb-integer":
            from gpu_dashi_limb_integer import carry_routes
            per_slot+=4*sum(carry_routes(plan)[1])
        total=slots*per_slot+2*plan.metadata_bytes
        if total>workspace_limit:
            raise ValueError("pipeline workspace budget exceeded")
        self.slots=[];self.live={};self.next_ticket=0
        self.workspace_payload_bytes=total
        self.closed=False;self.poisoned=False
        try:
            for _ in range(slots):
                self.slots.append(ResidentFourier(handles,plan,_metadata_owner=self.slots[0] if self.slots else None))
        except BaseException:
            for slot in reversed(self.slots):slot.close()
            raise

    def submit(self,x):
        if self.closed or self.poisoned:raise RuntimeError("pipeline unavailable")
        busy=set(self.live.values())
        index=next((i for i in range(len(self.slots)) if i not in busy),None)
        if index is None:raise RuntimeError("pipeline full; retire a ticket")
        try:self.slots[index].submit_io(x)
        except BaseException:
            if self.slots[index]._pending:self.poisoned=True
            raise
        ticket=self.next_ticket;self.next_ticket+=1
        self.live[ticket]=index
        return ticket

    def retire(self,ticket):
        if self.closed or self.poisoned or ticket not in self.live:
            raise RuntimeError("invalid or unavailable pipeline ticket")
        index=self.live[ticket]
        try:out=self.slots[index].retire_io()
        except BaseException:
            self.poisoned=True
            raise
        del self.live[ticket]
        return out

    def close(self):
        if self.closed:return
        if self.live or self.poisoned:
            raise RuntimeError("outstanding or uncertain pipeline retirement")
        for slot in reversed(self.slots):slot.close()
        self.closed=True
