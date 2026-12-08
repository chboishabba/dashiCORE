"""Persistent Vulkan/SPIR-V command streams over explicit storage ports.

Shares the original DASHICORE allocator and shader conventions. Unlike
Carrier dispatch_batched, each stage has explicit bindings and a memory
dependency. No Python per-site readback. The owner is synchronous at
submission boundaries, reusable between them, and exclusively owns its
queue. No model, Torch, HIP, or particular recurrent algebra dependency.

The shader ABI is trusted source: declared write ports must be completely
initialized by the shader. A partial write must use rw and a prior value.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, math, os, struct, time, tempfile, threading, warnings
from types import SimpleNamespace
import numpy as np
from gpu_common_methods import compile_shader, resolve_shader, resolve_spv
import gpu_pipeline_cache as pipeline_bytes
from gpu_vulkan_dispatcher import (
    HOST_VISIBLE_COHERENT, VulkanDispatchConfig, create_vulkan_handles,
    _create_buffer, _read_buffer, _write_buffer, _require_vk, vk, setup_call, setup_span,
)

@dataclass(frozen=True)
class Port:
    name: str
    access: str  # r / w (complete overwrite) / rw (partial or read-modify-write)

@dataclass(frozen=True)
class Stage:
    shader: str
    ports: tuple[Port, ...]
    groups: tuple[int, int, int]
    push: bytes = b""

def uints(*values):
    return struct.pack("<" + "I"*len(values), *values)

def validate_plan(sizes, stages, uploads, downloads):
    """Return required preexisting buffers and buffers initialized by program."""
    if (not (stages or uploads or downloads) or len(uploads)!=len(set(uploads)) or len(downloads)!=len(set(downloads))):
        raise ValueError("nonempty explicit stream program and unique boundary ports")
    if not set(uploads+downloads)<=set(sizes):
        raise ValueError("unknown boundary port")
    initialized=set(uploads); required=set()
    for s in stages:
        if not isinstance(s,Stage) or not s.shader or Path(s.shader).name!=s.shader:
            raise ValueError("named source shader stage")
        if (len(s.groups)!=3 or any(type(n) is not int or n<1 for n in s.groups)
                or not isinstance(s.push,bytes) or len(s.push)%4 or not s.ports):
            raise ValueError("explicit compute dispatch layout")
        if any(not isinstance(p,Port) for p in s.ports):raise ValueError("explicit storage ports")
        names=[p.name for p in s.ports]
        if len(names)!=len(set(names)) or not set(names)<=set(sizes):
            raise ValueError("use one binding per buffer; declare rw instead of alias")
        for p in s.ports:
            if p.access not in ("r","w","rw"):raise ValueError("explicit storage access")
            if p.access in ("r","rw") and p.name not in initialized:required.add(p.name)
        initialized.update(p.name for p in s.ports if p.access in ("w","rw"))
    for n in downloads:
        if n not in initialized:required.add(n)
    return frozenset(required),frozenset(initialized)

def admitted_spirv(source, shader, source_bytes, *, manifest_path, manifest_sha256):
    """Consume CPU-validated bytes, never silently compile on an explicit cache miss."""
    manifest_path=Path(manifest_path)
    raw=manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest_sha256:raise ValueError("admitted shader manifest identity")
    manifest=json.loads(raw)
    if manifest.get("schema")!="x369.shader-admission.v1" or manifest.get("passed") is not True or manifest.get("gpu_executed") is not False:
        raise ValueError("CPU shader admission required")
    matches=[v for v in manifest["shaders"] if v["path"]=="spv/comp/"+shader+".comp"]
    if len(matches)!=1:raise ValueError("unique admitted shader entry")
    row=matches[0]
    if Path(source).name!=shader+".comp" or hashlib.sha256(source_bytes).hexdigest()!=row["sha256"]:
        raise ValueError("admitted shader source identity")
    # These kernels have no external include inputs. Refuse rather than
    # accepting an incomplete source identity for a different shader.
    if b"#include" in source_bytes or b"GL_GOOGLE_include_directive" in source_bytes:
        raise ValueError("admitted shader must be self-contained")
    digest=row["spv_sha256"]
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("exact SPIR-V digest")
    blob=manifest_path.parent/"shader-binaries"/(digest+".spv")
    if blob.is_symlink():raise ValueError("admitted shader blob symlink")
    code=blob.read_bytes()
    if len(code)<20 or len(code)%4 or code[:4]!=b"\x03\x02\x23\x07" or hashlib.sha256(code).hexdigest()!=digest:
        raise ValueError("admitted SPIR-V bytes")
    return code

def setup_object(cache, key, create):
    """Intern an immutable object within one exclusive resident stream."""
    if key not in cache:
        cache[key]=create()
    return cache[key]

def descriptor_key(layout, ports, slots):
    # Exact layout object and actual immutable buffer slot, in binding order.
    # Access mode affects the dispatch plan, not the descriptor contents.
    return (id(layout),tuple((p.name,id(slots[p.name]),slots[p.name][-1]) for p in ports))

class ResidentStream:
    def __init__(self, *, device_index=0, max_allocation_bytes, vendor_id=None, shader_dir=None,
                 queue_policy="auto", queue_family_index=None, fence_timeout_ns=None, setup_only=False):
        _require_vk()
        if type(max_allocation_bytes) is not int or max_allocation_bytes<=0:
            raise ValueError("explicit stream allocation budget")
        directory=None if shader_dir is None else Path(shader_dir).resolve(strict=True)
        if directory is not None and not directory.is_dir():raise ValueError("shader directory")
        if fence_timeout_ns is not None and (type(fence_timeout_ns) is not int or not 0<fence_timeout_ns<2**64-1):
            raise ValueError("explicit finite fence deadline")
        if type(setup_only) is not bool:raise ValueError('explicit setup-only policy')
        self.setup_only=setup_only
        self.fence_timeout_ns=fence_timeout_ns
        self.submission_state="idle"
        self.handles=create_vulkan_handles(VulkanDispatchConfig(device_index=device_index,memory_mode="device_local",
            queue_policy=queue_policy,queue_family_index=queue_family_index))
        self.device=self.handles.device;self.queue=self.handles.queue
        self.cap=max_allocation_bytes;self.allocated=0;self.slots={};self.staging={}
        self.initialized=set();self.destroy=[];self.programs=[];self.closed=False;self.poisoned=False
        self.submissions=0;self.uploaded=0;self.downloaded=0;self.dispatches=0
        self.pipeline_cache={};self.thread=threading.get_ident()
        self.reuse_setup=bool(os.environ.get("X369_ADMITTED_SPIRV_MANIFEST") and
                              os.environ.get("X369_ADMITTED_SPIRV_SHA256"))
        self.layout_objects={};self.descriptor_objects={};self.command_pools={}
        self.setup_counts=dict(descriptor_requests=0,descriptor_creates=0,layout_requests=0,layout_creates=0,
                               command_pool_requests=0,command_pool_creates=0)
        self.shader_dir=directory
        self.driver_cache=vk.VK_NULL_HANDLE;self.cache_identity=None;self.cache_export=None
        self.cache_seed_sha=None;self.pipeline_cache_receipt=None
        self.compiled=None
        try:
            self.compiled=tempfile.TemporaryDirectory(prefix="dashi-spv-stream-")
            props=setup_call('vkGetPhysicalDeviceProperties',vk.vkGetPhysicalDeviceProperties,self.handles.physical_device)
            if props.deviceType not in (vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU):
                raise ValueError("physical GPU required; no software fallback")
            if vendor_id is not None and props.vendorID!=vendor_id:raise ValueError("registered GPU vendor mismatch")
            # Python Vulkan returns CFFI interior views. Copy all used
            # fields while the owning VkPhysicalDeviceProperties is live.
            self.limits=SimpleNamespace(**{n:int(getattr(props.limits,n)) for n in (
                "maxStorageBufferRange","maxPerStageDescriptorStorageBuffers",
                "maxDescriptorSetStorageBuffers","maxPushConstantsSize","maxComputeSharedMemorySize",
                "maxComputeWorkGroupInvocations")},
                maxComputeWorkGroupSize=tuple(int(props.limits.maxComputeWorkGroupSize[i]) for i in range(3)),
                maxComputeWorkGroupCount=tuple(int(props.limits.maxComputeWorkGroupCount[i]) for i in range(3)))
            self.device_info=dict(vendor_id=int(props.vendorID),device_id=int(props.deviceID),
                device_name=str(props.deviceName),device_type=int(props.deviceType))
            families=setup_call('queue_inventory',vk.vkGetPhysicalDeviceQueueFamilyProperties,self.handles.physical_device)
            self.device_info.update(queue_policy=queue_policy,queue_family_index=self.handles.queue_family_index,
                queue_index=0,queue_flags=int(families[self.handles.queue_family_index].queueFlags),
                queue_families=[dict(index=i,flags=int(f.queueFlags),count=int(f.queueCount)) for i,f in enumerate(families)])
            if os.environ.get("X369_DRIVER_PIPELINE_CACHE")=="1":
                if not self.reuse_setup or setup_only:raise ValueError("pipeline cache requires admitted compute owner")
                self.cache_identity=pipeline_bytes.context(props)
                seed=os.environ.get("X369_PIPELINE_CACHE_SEED")
                self.cache_seed_sha=os.environ.get("X369_PIPELINE_CACHE_SEED_SHA")
                if bool(seed)!=bool(self.cache_seed_sha):raise ValueError("paired pipeline cache predecessor")
                code=pipeline_bytes.load_seed(seed,self.cache_seed_sha,self.cache_identity) if seed else b""
                raw=vk.ffi.new("char[]",code) if code else None
                info=vk.VkPipelineCacheCreateInfo(initialDataSize=len(code),pInitialData=raw)
                self.driver_cache=self._own(vk.vkCreatePipelineCache,vk.vkDestroyPipelineCache,info)
        except BaseException:
            for destroy in reversed(self.destroy):destroy()
            if self.compiled is not None:self.compiled.cleanup()
            self.handles.close();self.closed=True;raise

    def __enter__(self):return self
    def __exit__(self,*exc):
        try:self.close()
        except Exception as e:
            if exc[0] is None:raise
            warnings.warn("resident cleanup after original failure: "+repr(e),RuntimeWarning)
    def _active(self):
        if self.closed or self.poisoned:raise RuntimeError("closed or failed resident stream")
        if threading.get_ident()!=self.thread:raise RuntimeError("resident queue is single-owner/thread")

    def _allocate(self,n,flags,usage):
        # Reuse original memory selector and allocator, charge actual Vulkan
        # allocation size incl alignment rather than only logical payload.
        if self.allocated+n>self.cap:raise ValueError("resident allocation cap")
        b,m=_create_buffer(self.device,self.handles.mem_props,n,usage,flags)
        actual=int(vk.vkGetBufferMemoryRequirements(self.device,b).size)
        if self.allocated+actual>self.cap:
            self.handles.destroy_buffer(b,m);raise ValueError("resident aligned allocation cap")
        self.allocated+=actual
        self.destroy.append(lambda b=b,m=m:self.handles.destroy_buffer(b,m))
        return b,m

    def buffer(self,name,shape,dtype):
        self._active()
        shape=tuple(shape);dtype=np.dtype(dtype)
        if (not isinstance(name,str) or not name or name in self.slots or not shape
                or any(type(n) is not int or n<=0 for n in shape)
                or dtype not in (np.dtype("float32"),np.dtype("uint32"),np.dtype("int32"))):
            raise ValueError("explicit named native 32-bit buffer")
        n=math.prod(shape)*dtype.itemsize
        if n>self.limits.maxStorageBufferRange:raise ValueError("storage buffer range")
        usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT|vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT
        with setup_span('resident.buffer',name=name,bytes=n):
            b,m=self._allocate(n,vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,usage)
        self.slots[name]=(b,m,shape,dtype,n)

    def _stage(self,name):
        if name not in self.staging:
            n=self.slots[name][-1]
            self.staging[name]=self._allocate(n,HOST_VISIBLE_COHERENT,
                vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT|vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        return self.staging[name]

    def _own(self,create,destroy,info):
        v=setup_call(getattr(create,'__name__','vkCreateObject'),create,self.device,info,None)
        self.destroy.append(lambda v=v:destroy(self.device,v,None))
        return v

    def _pipeline(self,stage):
        key=(stage.shader,len(stage.ports),len(stage.push))
        if key in self.pipeline_cache:return self.pipeline_cache[key]
        if (len(stage.ports)>min(self.limits.maxPerStageDescriptorStorageBuffers,
                self.limits.maxDescriptorSetStorageBuffers)
                or len(stage.push)>self.limits.maxPushConstantsSize):
            raise ValueError("native descriptor or push limit")
        source=resolve_shader(stage.shader) if self.shader_dir is None else self.shader_dir/(stage.shader+".comp")
        # Compile source bytes into a fresh private cache (no stale .spv
        # selected by mtime, no generated binary in a source checkout).
        source_bytes=source.read_bytes()
        source_hash=hashlib.sha256(source_bytes).hexdigest()
        manifest=os.environ.get("X369_ADMITTED_SPIRV_MANIFEST")
        expected=os.environ.get("X369_ADMITTED_SPIRV_SHA256")
        if bool(manifest)!=bool(expected):raise ValueError("explicit admitted SPIR-V manifest pair")
        if manifest:
            with setup_span('shader.admitted_cache',shader=stage.shader,source_sha256=source_hash):
                code=admitted_spirv(source,stage.shader,source_bytes,
                    manifest_path=manifest,manifest_sha256=expected)
        else:
            private=Path(self.compiled.name)/(source_hash+".comp")
            spv=private.with_suffix(".spv")
            private.write_bytes(source_bytes)
            setup_call('shader.compile',compile_shader,private,spv,shader=stage.shader,source_sha256=source_hash)
            code=spv.read_bytes()
        bindings=[vk.VkDescriptorSetLayoutBinding(binding=i,descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(len(stage.ports))]
        def create_layout():
            self.setup_counts["layout_creates"]+=1
            layout=self._own(vk.vkCreateDescriptorSetLayout,vk.vkDestroyDescriptorSetLayout,
                vk.VkDescriptorSetLayoutCreateInfo(bindingCount=len(bindings),pBindings=bindings))
            ranges=[vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,offset=0,size=len(stage.push))] if stage.push else []
            pl=self._own(vk.vkCreatePipelineLayout,vk.vkDestroyPipelineLayout,
                vk.VkPipelineLayoutCreateInfo(setLayoutCount=1,pSetLayouts=[layout],
                    pushConstantRangeCount=len(ranges),pPushConstantRanges=ranges or None))
            return layout,pl
        # Every binding has the same original storage-buffer type, count
        # and compute-stage flags. Only arity and push extent vary.
        self.setup_counts["layout_requests"]+=1
        layout,pl=(setup_object(self.layout_objects,(len(bindings),len(stage.push)),create_layout)
                   if self.reuse_setup else create_layout())
        sm=self._own(vk.vkCreateShaderModule,vk.vkDestroyShaderModule,
            vk.VkShaderModuleCreateInfo(codeSize=len(code),pCode=code))
        si=vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,module=sm,pName="main")
        pipe=setup_call('vkCreateComputePipelines',vk.vkCreateComputePipelines,self.device,self.driver_cache,1,
            [vk.VkComputePipelineCreateInfo(stage=si,layout=pl)],None,shader=stage.shader,source_sha256=source_hash)[0]
        self.destroy.append(lambda:vk.vkDestroyPipeline(self.device,pipe,None))
        result=(layout,pl,pipe,source_hash,hashlib.sha256(code).hexdigest())
        self.pipeline_cache[key]=result;return result

    def _descriptor(self,layout,ports):
        self.setup_counts["descriptor_requests"]+=1
        if self.reuse_setup:
            return setup_object(self.descriptor_objects,descriptor_key(layout,ports,self.slots),
                                lambda:self._new_descriptor(layout,ports))
        return self._new_descriptor(layout,ports)

    def _new_descriptor(self,layout,ports):
        self.setup_counts["descriptor_creates"]+=1
        pool=self._own(vk.vkCreateDescriptorPool,vk.vkDestroyDescriptorPool,
            vk.VkDescriptorPoolCreateInfo(maxSets=1,poolSizeCount=1,pPoolSizes=[
                vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,descriptorCount=len(ports))]))
        ds=setup_call('vkAllocateDescriptorSets',vk.vkAllocateDescriptorSets,self.device,vk.VkDescriptorSetAllocateInfo(
            descriptorPool=pool,descriptorSetCount=1,pSetLayouts=[layout]))[0]
        infos=[vk.VkDescriptorBufferInfo(buffer=self.slots[p.name][0],offset=0,range=self.slots[p.name][-1]) for p in ports]
        writes=[vk.VkWriteDescriptorSet(dstSet=ds,dstBinding=i,dstArrayElement=0,descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,pBufferInfo=[info]) for i,info in enumerate(infos)]
        setup_call('vkUpdateDescriptorSets',vk.vkUpdateDescriptorSets,self.device,len(writes),writes,0,None);return ds

    def _barrier(self,cmd,src_stage,dst_stage,src_access,dst_access):
        # Conservative full-memory dependency, including RAW/WAR/WAW.
        b=vk.VkMemoryBarrier(srcAccessMask=src_access,dstAccessMask=dst_access)
        vk.vkCmdPipelineBarrier(cmd,src_stage,dst_stage,0,1,[b],0,None,0,None)

    def record(self,stages,*,uploads=(),downloads=()):
        stages=tuple(stages);uploads=tuple(uploads);downloads=tuple(downloads)
        with setup_span('resident.record',program=len(self.programs),shaders=[s.shader for s in stages],uploads=list(uploads),downloads=list(downloads)):
            return self._record(stages,uploads=uploads,downloads=downloads)

    def _record(self,stages,*,uploads=(),downloads=()):
        self._active();stages=tuple(stages);uploads=tuple(uploads);downloads=tuple(downloads)
        required,produced=validate_plan(self.slots,stages,uploads,downloads)
        for n in uploads+downloads:self._stage(n)
        def create_pool():
            self.setup_counts["command_pool_creates"]+=1
            return self._own(vk.vkCreateCommandPool,vk.vkDestroyCommandPool,
                vk.VkCommandPoolCreateInfo(queueFamilyIndex=self.handles.queue_family_index))
        self.setup_counts["command_pool_requests"]+=1
        # No reset or free of any individual command buffer until whole
        # stream retirement. Each program still has its own command and fence.
        pool=(setup_object(self.command_pools,self.handles.queue_family_index,create_pool)
              if self.reuse_setup else create_pool())
        cmd=vk.vkAllocateCommandBuffers(self.device,vk.VkCommandBufferAllocateInfo(
            commandPool=pool,level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,commandBufferCount=1))[0]
        fence=self._own(vk.vkCreateFence,vk.vkDestroyFence,vk.VkFenceCreateInfo())
        hashes=[]
        setup_call('vkBeginCommandBuffer',vk.vkBeginCommandBuffer,cmd,vk.VkCommandBufferBeginInfo(flags=0))
        all_dev=vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
        rw=vk.VK_ACCESS_MEMORY_READ_BIT|vk.VK_ACCESS_MEMORY_WRITE_BIT
        # Dependencies across earlier submissions on this same exclusive
        # queue as well as between stages. The fence is not the shader
        # memory dependency. Host write visibility is provided by submit.
        self._barrier(cmd,all_dev,all_dev,rw,rw)
        for n in uploads:
            vk.vkCmdCopyBuffer(cmd,self.staging[n][0],self.slots[n][0],1,
                [vk.VkBufferCopy(srcOffset=0,dstOffset=0,size=self.slots[n][-1])])
        if uploads:self._barrier(cmd,all_dev,all_dev,rw,rw)
        for s in stages:
            if any(v>self.limits.maxComputeWorkGroupCount[i] for i,v in enumerate(s.groups)):
                raise ValueError("native dispatch group limit")
            layout,pl,pipe,source_hash,spv_hash=self._pipeline(s)
            ds=self._descriptor(layout,s.ports)
            vk.vkCmdBindPipeline(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,pipe)
            vk.vkCmdBindDescriptorSets(cmd,vk.VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,[ds],0,None)
            if s.push:
                raw=vk.ffi.new("char[]",s.push) if hasattr(vk,"ffi") else s.push
                vk.vkCmdPushConstants(cmd,pl,vk.VK_SHADER_STAGE_COMPUTE_BIT,0,len(s.push),raw)
            vk.vkCmdDispatch(cmd,*s.groups)
            self._barrier(cmd,all_dev,all_dev,rw,rw)
            hashes.append(dict(shader=s.shader,source_sha256=source_hash,spv_sha256=spv_hash,
                groups=list(s.groups),push_hex=s.push.hex(),ports=[dict(binding=i,name=p.name,access=p.access,
                    bytes=self.slots[p.name][-1],shape=list(self.slots[p.name][2]),dtype=str(self.slots[p.name][3]))
                    for i,p in enumerate(s.ports)]))
        for n in downloads:
            vk.vkCmdCopyBuffer(cmd,self.slots[n][0],self.staging[n][0],1,
                [vk.VkBufferCopy(srcOffset=0,dstOffset=0,size=self.slots[n][-1])])
        if downloads:self._barrier(cmd,vk.VK_PIPELINE_STAGE_TRANSFER_BIT,vk.VK_PIPELINE_STAGE_HOST_BIT,
            vk.VK_ACCESS_TRANSFER_WRITE_BIT,vk.VK_ACCESS_HOST_READ_BIT)
        setup_call('vkEndCommandBuffer',vk.vkEndCommandBuffer,cmd)
        p=Program(self,cmd,fence,uploads,downloads,required,produced,tuple(hashes),len(stages))
        self.programs.append(p);return p

    def seal_pipeline_cache(self):
        self._active()
        if self.cache_identity is None or self.submission_state!="retired" or self.cache_export is not None:
            raise ValueError("settled pipeline cache export")
        with setup_span("pipeline_cache.read"):
            data=pipeline_bytes.read_driver_cache(vk,self.device,self.driver_cache)
            pipeline_bytes.header(data,self.cache_identity)
        self.cache_export=data

    def close(self):
        if self.closed:return
        if threading.get_ident()!=self.thread:raise RuntimeError("resident queue is single-owner/thread")
        # An ambiguous submit/wait is not retirement. Never issue another driver
        # call or destroy the closure; the independently supervised child exits.
        if self.submission_state=="unretired":
            raise RuntimeError("unretired Vulkan submission: quarantine until process teardown")
        # Do not free potentially in-flight resources on a failed wait.
        lost=getattr(vk,"VkErrorDeviceLost",())
        try:setup_call('vkDeviceWaitIdle',vk.vkDeviceWaitIdle,self.device)
        except lost:self.poisoned=True
        # Device loss permits destruction; other failed waits do not.
        errors=[]
        for destroy in reversed(self.destroy):
            try:destroy()
            except Exception as e:errors.append(e)
        try:setup_call('handles.close',self.handles.close)
        except Exception as e:errors.append(e)
        finally:self.compiled.cleanup();self.closed=True
        if errors:raise RuntimeError("resident cleanup failed") from errors[0]
        if self.cache_export is not None and not self.poisoned:
            self.pipeline_cache_receipt=pipeline_bytes.publish(os.environ["X369_DISPATCH_PLAN_DIR"],
                self.cache_export,self.cache_identity,self.cache_seed_sha)
            self.cache_export=None

@dataclass(frozen=True)
class Program:
    owner: ResidentStream
    cmd: object
    fence: object
    uploads: tuple
    downloads: tuple
    required: frozenset
    produced: frozenset
    shaders: tuple
    stages: int

    def run(self,inputs=None):
        o=self.owner
        if getattr(o,'setup_only',False):raise RuntimeError('setup-only stream forbids every submission')
        o._active();inputs={} if inputs is None else inputs
        if set(inputs)!=set(self.uploads) or not self.required<=o.initialized:
            raise ValueError("uninitialized or missing resident source port")
        for n in self.uploads:
            _,_,shape,dtype,_=o.slots[n];a=inputs[n]
            if not isinstance(a,np.ndarray) or a.shape!=shape or a.dtype!=dtype:
                raise ValueError("exact registered upload layout: "+n)
        tic=time.perf_counter()
        for n in self.uploads:_write_buffer(o.device,o.staging[n][1],np.ascontiguousarray(inputs[n]))
        vk.vkResetFences(o.device,1,[self.fence])
        try:
            begin=time.perf_counter()
            o.submission_state="unretired"
            result=vk.vkQueueSubmit(o.queue,1,[vk.VkSubmitInfo(commandBufferCount=1,pCommandBuffers=[self.cmd])],self.fence)
            if result not in (None,vk.VK_SUCCESS):raise RuntimeError("Vulkan submit did not succeed: "+str(result))
            result=vk.vkWaitForFences(o.device,1,[self.fence],vk.VK_TRUE,
                o.fence_timeout_ns if o.fence_timeout_ns is not None else 0xFFFFFFFFFFFFFFFF)
            if result not in (None,vk.VK_SUCCESS):raise RuntimeError("Vulkan fence did not retire: "+str(result))
            o.submission_state="retired"
            wait=time.perf_counter()-begin
        except BaseException:
            o.poisoned=True;raise
        o.initialized.update(self.produced)
        out={n:_read_buffer(o.device,o.staging[n][1],o.slots[n][2],o.slots[n][3]) for n in self.downloads}
        o.submissions+=1;o.dispatches+=self.stages
        u=sum(o.slots[n][-1] for n in self.uploads);d=sum(o.slots[n][-1] for n in self.downloads)
        o.uploaded+=u;o.downloaded+=d
        return out,dict(device=o.device_info,shader_identities=self.shaders,
            dispatches=self.stages,queue_submits=1,fence_waits=1,
            upload_bytes=u,download_bytes=d,allocated_bytes=o.allocated,
            submit_to_fence_seconds=wait,wall_seconds=time.perf_counter()-tic,
            cumulative_submits=o.submissions,cumulative_dispatches=o.dispatches,
            cumulative_uploaded_bytes=o.uploaded,cumulative_downloaded_bytes=o.downloaded)


class FiniteMapStream:
    """Exact reusable ordered finite-index consumer; no host history loop.

    The complete table is validated at the explicit upload boundary.
    The next tile consumes resident endpoint state. Intermediate trace
    readback is optional, and endpoint can be downloaded independently.
    """
    def __init__(self,stream,batch,tile,states,*,name="finite"):
        if any(type(v) is not int or v<1 for v in (batch,tile,states)):
            raise ValueError("positive finite map dimensions")
        if batch*tile*states>=2**32:raise ValueError("uint32 shader index extent")
        self.stream=stream;self.B=batch;self.T=tile;self.K=states
        self.map=name+"_maps";self.state=name+"_state";self.trace=name+"_trace"
        stream.buffer(self.map,(batch,tile,states),np.uint32)
        stream.buffer(self.state,(batch,),np.uint32)
        stream.buffer(self.trace,(batch,tile),np.uint32)
        self.load_program=stream.record((),uploads=(self.state,))
        stage=Stage("stream_finite_maps",(Port(self.map,"r"),Port(self.state,"rw"),Port(self.trace,"w")),
            ((batch+63)//64,1,1),uints(batch,tile,states))
        self.full=stream.record((stage,),uploads=(self.map,),downloads=(self.trace,))
        self.endpoint_only=stream.record((stage,),uploads=(self.map,))
        self.read_program=stream.record((),downloads=(self.state,))

    def load(self,start):
        if not isinstance(start,np.ndarray) or start.shape!=(self.B,) or start.dtype!=np.uint32 or np.any(start>=self.K):
            raise ValueError("actual finite map initial state")
        return self.load_program.run({self.state:start})[1]

    def push(self,maps,*,trace=True):
        if (not isinstance(maps,np.ndarray) or maps.shape!=(self.B,self.T,self.K)
            or maps.dtype!=np.uint32 or np.any(maps>=self.K)):
            raise ValueError("actual complete finite map tile")
        out,q=(self.full if trace else self.endpoint_only).run({self.map:maps})
        return out.get(self.trace),q

    def endpoint(self):
        out,q=self.read_program.run()
        return out[self.state],q
