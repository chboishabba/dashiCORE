"""GPU-resident H4 joint whole-token, cross-digit nonlinear, and multi-step
recurrent learner. Reuses ResidentFourier's queue, fence, prefix and buffer owner.
"""
import time
import numpy as np
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_dashi_prefix_receipts import Prefix
from gpu_dashi_shader_build import build
from gpu_vulkan_dispatcher import vk, _write_buffer, _read_buffer

H4_CANDIDATES = 2187


class ResidentH4(ResidentFourier):
    """Persistent VRAM cumulative_h4[2187, 3] + GPU-owned argmin selection."""

    def __init__(self, handles, *, digits=7, win_len=64, max_batch_windows=4096,
                 workspace_limit=64 << 20, fence_timeout_ns=90_000_000_000):
        self.digits = int(digits)
        self.win_len = int(win_len)
        self.max_batch_windows = int(max_batch_windows)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._batches = 0
        self._cursor = 0
        self._initialised = False
        self._cmds = {}
        try:
            self._build_h4()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("H4 resident workspace/allocation budget")
        return self._buffer(n, host)

    def _build_h4(self):
        d = self.d
        dev_props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        props = dev_props.limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        if (props.maxPerStageDescriptorStorageBuffers < 2 or
                props.maxComputeWorkGroupCount[0] < H4_CANDIDATES or
                props.maxComputeWorkGroupInvocations < 256):
            raise ValueError("H4 physical shader limits")
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        jcode, self.joint_receipt = build("x369_ternary_h4_joint", "u32")
        scode, self.select_receipt = build("x369_ternary_h4_select", "u32")

        bindings = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(2)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=2, pBindings=bindings), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=2, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None),
            vk.vkDestroyDescriptorPool)
        sets = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=2, pSetLayouts=[sl, sl]))

        jent = vk.ffi.new("char[]", b"main")
        sent = vk.ffi.new("char[]", b"main")
        jmod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(jcode), pCode=jcode), None), vk.vkDestroyShaderModule)
        smod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(scode), pCode=scode), None), vk.vkDestroyShaderModule)
        jpipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=jmod, pName=jent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        spipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=smod, pName=sent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)

        wbytes = self.max_batch_windows * self.win_len * 4
        cbytes = H4_CANDIDATES * 3 * 4
        obytes = 16
        self._win_stage = self._alloc(wbytes, True)
        self._win_dev = self._alloc(wbytes)
        self._cum_dev = self._alloc(cbytes)
        self._out_dev = self._alloc(obytes)
        self._out_stage = self._alloc(obytes, True)

        self._p_win = Prefix(self.h.resident_generation, self._generation_receipt, wbytes // 4)
        self._p_cum = Prefix(self.h.resident_generation, self._generation_receipt, cbytes // 4)
        self._p_out = Prefix(self.h.resident_generation, self._generation_receipt, 4)

        def write_ds(ds, b0, n0, b1, n1):
            vk.vkUpdateDescriptorSets(d, 2, [
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=0, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b0[0], offset=0, range=n0)]),
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=1, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b1[0], offset=0, range=n1)]),
            ], 0, None)

        write_ds(sets[0], self._win_dev, wbytes, self._cum_dev, cbytes)
        write_ds(sets[1], self._cum_dev, cbytes, self._out_dev, obytes)
        self._ctx = (layout, jpipe, spipe, sets[0], sets[1], cbytes)

        # Init command: zero cumulative_h4 buffer once in VRAM
        icmd = self._command(); self._begin(icmd)
        vk.vkCmdFillBuffer(icmd, self._cum_dev[0], 0, cbytes, 0)
        self._barrier(icmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkEndCommandBuffer(icmd)
        self._record_prefix_effects(icmd, [(self._p_cum, "replace", 0, cbytes // 4)])
        self._init_cmd = icmd

    def _get_cmd(self, n_win, select_winner):
        key = (n_win, bool(select_winner))
        if key in self._cmds:
            return self._cmds[key]
        layout, jpipe, spipe, jds, sds, cbytes = self._ctx
        cmd = self._command(); self._begin(cmd); effects = []
        wbytes = n_win * self.win_len * 4
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
        effects.append((self._p_win, "replace", 0, wbytes // 4))
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, jpipe)
        vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [jds], 0, None)
        jdata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, self.digits, H4_CANDIDATES])
        vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, jdata)
        vk.vkCmdDispatch(cmd, H4_CANDIDATES, 1, 1)
        effects.append((self._p_win, "read", 0, wbytes // 4))
        effects.append((self._p_cum, "preserve", 0, cbytes // 4))
        if select_winner:
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, spipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [sds], 0, None)
            sdata = vk.ffi.new("uint32_t[4]", [H4_CANDIDATES, 0, 0, 0])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, sdata)
            vk.vkCmdDispatch(cmd, 1, 1, 1)
            effects.append((self._p_cum, "read", 0, cbytes // 4))
            effects.append((self._p_out, "replace", 0, 4))
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._out_dev[0], self._out_stage[0], 16)
            effects.append((self._p_out, "read", 0, 4))
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, effects)
        self._cmds[key] = cmd
        return cmd

    def run_windows(self, windows_u32, start, select_winner=False):
        if self._closed or self._poisoned or self._pending:
            raise RuntimeError("H4 resident unavailable")
        if start != self._cursor:
            raise ValueError("noncontiguous H4 window range")
        if (not isinstance(windows_u32, np.ndarray) or windows_u32.dtype != np.uint32 or
                windows_u32.ndim != 2 or windows_u32.shape[1] != self.win_len or
                not 1 <= windows_u32.shape[0] <= self.max_batch_windows):
            raise ValueError("H4 window batch shape")
        n_win = int(windows_u32.shape[0])
        began = time.perf_counter(); init_ms = 0.0
        try:
            if not self._initialised:
                init_ms = self._submit(self._init_cmd, timeout_ns=self._fence_timeout_ns)
                self._initialised = True
            _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32))
            cmd = self._get_cmd(n_win, select_winner)
            submit_ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
            winner = _read_buffer(self.d, self._out_stage[1], (4,), np.dtype("uint32")) if select_winner else None
        except BaseException:
            if self._pending:
                self._quarantine.append(self)
            self._poisoned = True
            raise
        self._cursor += n_win; self._batches += 1
        return dict(winner=winner, submit_to_fence_ms=submit_ms + init_ms,
                    wall_ms=(time.perf_counter() - began) * 1000,
                    batches=self._batches, allocated_payload_bytes=self._bytes)


H45_ROUTES = 256


class ResidentH45(ResidentFourier):
    """H4.5 VRAM cumulative[256*digits, 2187] + GPU argmin + H4.5 eval + H4.8 gen."""

    def __init__(self, handles, *, digits=7, win_len=64, max_batch_windows=4096,
                 max_eval_windows=512, max_gen_tokens=4096,
                 workspace_limit=128 << 20, fence_timeout_ns=90_000_000_000):
        self.digits = int(digits)
        self.slots = H45_ROUTES * self.digits
        self.win_len = int(win_len)
        self.max_batch_windows = int(max_batch_windows)
        self.max_eval_windows = int(max_eval_windows)
        self.max_gen_tokens = int(max_gen_tokens)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._batches = 0
        self._cursor = 0
        self._initialised = False
        self._cmds = {}
        try:
            self._build_h45()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("H4.5 resident workspace/allocation budget")
        return self._buffer(n, host)

    def _build_h45(self):
        d = self.d
        dev_props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        props = dev_props.limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        if (props.maxPerStageDescriptorStorageBuffers < 3 or
                props.maxComputeWorkGroupCount[0] < H4_CANDIDATES or
                props.maxComputeWorkGroupInvocations < 256):
            raise ValueError("H4.5 physical shader limits")
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        jcode, _ = build("x369_ternary_h45_joint", "u32")
        scode, _ = build("x369_ternary_h45_select", "u32")
        ecode, _ = build("x369_ternary_h45_eval", "u32")
        gcode, _ = build("x369_ternary_h45_gen", "u32")

        bindings = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=bindings), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=4, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=12)]), None),
            vk.vkDestroyDescriptorPool)
        sets = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=4, pSetLayouts=[sl, sl, sl, sl]))

        def mk_pipe(code):
            ent = vk.ffi.new("char[]", b"main")
            mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
            pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                stage=vk.VkPipelineShaderStageCreateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
                layout=layout)], None)[0], vk.vkDestroyPipeline)
            return ent, pipe

        self._ents = []
        e0, jpipe = mk_pipe(jcode); e1, spipe = mk_pipe(scode)
        e2, epipe = mk_pipe(ecode); e3, gpipe = mk_pipe(gcode)
        self._ents.extend([e0, e1, e2, e3])

        wbytes = self.max_batch_windows * self.win_len * 4
        cbytes = self.slots * H4_CANDIDATES * 4
        obytes = self.slots * 2 * 4
        mbytes = 16
        gbytes = self.max_gen_tokens * 4
        self._win_stage = self._alloc(wbytes, True)
        self._win_dev = self._alloc(wbytes)
        self._cum_dev = self._alloc(cbytes)
        self._out_dev = self._alloc(obytes)
        self._out_stage = self._alloc(obytes, True)
        self._metrics_dev = self._alloc(mbytes)
        self._metrics_stage = self._alloc(mbytes, True)
        self._gen_dev = self._alloc(gbytes)
        self._gen_stage = self._alloc(gbytes, True)
        sbytes = self.max_batch_windows * (self.win_len - 1) * 12 * 8
        self._states_bytes = sbytes
        self._states_dev = self._alloc(sbytes)
        self._states_stage = self._alloc(sbytes, True)

        self._p_win = Prefix(self.h.resident_generation, self._generation_receipt, wbytes // 4)
        self._p_cum = Prefix(self.h.resident_generation, self._generation_receipt, cbytes // 4)
        self._p_out = Prefix(self.h.resident_generation, self._generation_receipt, obytes // 4)
        self._p_met = Prefix(self.h.resident_generation, self._generation_receipt, 4)
        self._p_gen = Prefix(self.h.resident_generation, self._generation_receipt, gbytes // 4)
        self._p_states = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)

        def write_ds3(ds, b0, n0, b1, n1, b2, n2):
            vk.vkUpdateDescriptorSets(d, 3, [
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=0, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b0[0], offset=0, range=n0)]),
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=1, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b1[0], offset=0, range=n1)]),
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=2, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b2[0], offset=0, range=n2)]),
            ], 0, None)

        write_ds3(sets[0], self._win_dev, wbytes, self._cum_dev, cbytes, self._out_dev, obytes)
        write_ds3(sets[1], self._cum_dev, cbytes, self._out_dev, obytes, self._metrics_dev, mbytes)
        write_ds3(sets[2], self._win_dev, wbytes, self._out_dev, obytes, self._metrics_dev, mbytes)
        write_ds3(sets[3], self._win_dev, wbytes, self._out_dev, obytes, self._gen_dev, gbytes)
        self._ctx = (layout, jpipe, spipe, epipe, gpipe, sets[0], sets[1], sets[2], sets[3], cbytes, obytes)

        icmd = self._command(); self._begin(icmd)
        vk.vkCmdFillBuffer(icmd, self._cum_dev[0], 0, cbytes, 0)
        self._barrier(icmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkEndCommandBuffer(icmd)
        self._record_prefix_effects(icmd, [(self._p_cum, "replace", 0, cbytes // 4)])
        self._init_cmd = icmd

    def _get_cmd(self, n_win, select_winner):
        key = ("train", n_win, bool(select_winner))
        if key in self._cmds:
            return self._cmds[key]
        layout, jpipe, spipe, _, _, jds, sds, _, _, cbytes, obytes = self._ctx
        cmd = self._command(); self._begin(cmd); effects = []
        wbytes = n_win * self.win_len * 4
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
        effects.append((self._p_win, "replace", 0, wbytes // 4))
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, jpipe)
        vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [jds], 0, None)
        jdata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, self.digits, H4_CANDIDATES])
        vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, jdata)
        vk.vkCmdDispatch(cmd, H4_CANDIDATES, 1, 1)
        effects.append((self._p_win, "read", 0, wbytes // 4))
        effects.append((self._p_cum, "preserve", 0, cbytes // 4))
        if select_winner:
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, spipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [sds], 0, None)
            sdata = vk.ffi.new("uint32_t[4]", [self.slots, H4_CANDIDATES, 0, 0])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, sdata)
            vk.vkCmdDispatch(cmd, self.slots, 1, 1)
            effects.append((self._p_cum, "read", 0, cbytes // 4))
            effects.append((self._p_out, "replace", 0, obytes // 4))
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._out_dev[0], self._out_stage[0], obytes)
            effects.append((self._p_out, "read", 0, obytes // 4))
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, effects)
        self._cmds[key] = cmd
        return cmd

    def run_windows(self, windows_u32, start, select_winner=False):
        if self._closed or self._poisoned or self._pending:
            raise RuntimeError("H4.5 resident unavailable")
        if start != self._cursor:
            raise ValueError("noncontiguous H4.5 window range")
        n_win = int(windows_u32.shape[0])
        began = time.perf_counter(); init_ms = 0.0
        try:
            if not self._initialised:
                init_ms = self._submit(self._init_cmd, timeout_ns=self._fence_timeout_ns)
                self._initialised = True
            _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32))
            cmd = self._get_cmd(n_win, select_winner)
            submit_ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
            winner = (_read_buffer(self.d, self._out_stage[1], (self.slots, 2), np.dtype("uint32"))
                      if select_winner else None)
        except BaseException:
            if self._pending:
                self._quarantine.append(self)
            self._poisoned = True
            raise
        self._cursor += n_win; self._batches += 1
        return dict(winner=winner, submit_to_fence_ms=submit_ms + init_ms,
                    wall_ms=(time.perf_counter() - began) * 1000,
                    batches=self._batches, allocated_payload_bytes=self._bytes)

    def eval_windows(self, windows_u32, best_q_u32):
        n_win = int(windows_u32.shape[0])
        layout, _, _, epipe, _, _, _, eds, _, _, obytes = self._ctx
        wbytes = n_win * self.win_len * 4
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32))
        _write_buffer(self.d, self._out_stage[1], np.ascontiguousarray(best_q_u32))
        key = ("eval", n_win)
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
            self._copy(cmd, self._out_stage[0], self._out_dev[0], obytes)
            vk.vkCmdFillBuffer(cmd, self._metrics_dev[0], 0, 16, 0)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, epipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [eds], 0, None)
            edata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, self.digits, 0])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, edata)
            vk.vkCmdDispatch(cmd, max(1, (n_win + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._metrics_dev[0], self._metrics_stage[0], 16)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_win, "replace", 0, wbytes // 4),
                (self._p_out, "replace", 0, obytes // 4),
                (self._p_met, "replace", 0, 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        metrics = _read_buffer(self.d, self._metrics_stage[1], (4,), np.dtype("uint32"))
        return dict(tokens=int(metrics[0]), exact_tokens=int(metrics[1]),
                    whole_token_loss=int(metrics[2]), trit_loss=int(metrics[3]),
                    submit_to_fence_ms=submit_ms)

    def generate(self, prompt_u32, best_q_u32, gen_steps, vocab):
        n_p = int(len(prompt_u32))
        gen_steps = int(gen_steps)
        layout, _, _, _, gpipe, _, _, _, gds, _, obytes = self._ctx
        pbytes = n_p * 4
        gbytes = gen_steps * 4
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(prompt_u32, dtype=np.uint32))
        _write_buffer(self.d, self._out_stage[1], np.ascontiguousarray(best_q_u32))
        key = ("gen", n_p, gen_steps, int(vocab))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], pbytes)
            self._copy(cmd, self._out_stage[0], self._out_dev[0], obytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, gpipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [gds], 0, None)
            gdata = vk.ffi.new("uint32_t[4]", [n_p, gen_steps, self.digits, int(vocab)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, gdata)
            vk.vkCmdDispatch(cmd, 1, 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._gen_dev[0], self._gen_stage[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_win, "replace", 0, max(1, pbytes // 4)),
                (self._p_out, "replace", 0, obytes // 4),
                (self._p_gen, "replace", 0, max(1, gbytes // 4)),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        out = _read_buffer(self.d, self._gen_stage[1], (gen_steps,), np.dtype("uint32"))
        return dict(tokens=out, submit_to_fence_ms=submit_ms,
                    gen_tok_per_s=gen_steps / (submit_ms / 1000.0) if submit_ms > 0 else 0.0)


class ResidentStructuredStates(ResidentFourier):
    """P0.9 Shared-forward GPU SWAR state exporter for structured_task (384 = 12 uvec2)."""

    def __init__(self, handles, *, win_len=64, max_batch_windows=512,
                 workspace_limit=128 << 20, fence_timeout_ns=90_000_000_000):
        self.win_len = int(win_len)
        self.max_batch_windows = int(max_batch_windows)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("StructuredStates workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_structured_states", "u32")
        b3 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=b3), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=3)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        wbytes = self.max_batch_windows * self.win_len * 4
        mbytes = TASK_MODEL_STRIDE * 4
        sbytes = self.max_batch_windows * (self.win_len - 1) * 12 * 8
        self._win_stage = self._alloc(wbytes, True)
        self._win_dev = self._alloc(wbytes)
        self._mod_stage = self._alloc(mbytes, True)
        self._mod_dev = self._alloc(mbytes)
        self._st_dev = self._alloc(sbytes)
        self._st_stage = self._alloc(sbytes, True)

        self._p_win = Prefix(self.h.resident_generation, self._generation_receipt, wbytes // 4)
        self._p_mod = Prefix(self.h.resident_generation, self._generation_receipt, mbytes // 4)
        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)

        vk.vkUpdateDescriptorSets(d, 3, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._win_dev, wbytes), (self._mod_dev, mbytes), (self._st_dev, sbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def export_states(self, windows_u32, model_u32):
        n_win = int(windows_u32.shape[0])
        layout, pipe, ds = self._ctx
        wbytes = n_win * self.win_len * 4
        mbytes = TASK_MODEL_STRIDE * 4
        sbytes = n_win * (self.win_len - 1) * 12 * 8
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32, dtype=np.uint32))
        _write_buffer(self.d, self._mod_stage[1], np.ascontiguousarray(model_u32, dtype=np.uint32))
        key = ("st", n_win)
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
            self._copy(cmd, self._mod_stage[0], self._mod_dev[0], mbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, 0, 0])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, (n_win + 63) // 64, 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._st_dev[0], self._st_stage[0], sbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_win, "replace", 0, wbytes // 4),
                (self._p_mod, "replace", 0, mbytes // 4),
                (self._p_st, "replace", 0, sbytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        states = _read_buffer(self.d, self._st_stage[1], (n_win * (self.win_len - 1), 12, 2), np.dtype("uint32"))
        return states, submit_ms


class ResidentFibreReadout(ResidentFourier):
    """GPU-resident FibreSplitReadout + CorrectionSubsystem hash evaluator."""

    def __init__(self, handles, *, max_rows=32768, table_u32_len=1 << 23,
                 workspace_limit=256 << 20, fence_timeout_ns=90_000_000_000):
        self.max_rows = int(max_rows)
        self.table_u32_len = int(table_u32_len)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("FibreReadout workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_fibre_readout", "u32")
        b4 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=4, pBindings=b4), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        ybytes = self.max_rows * 4
        tbytes = self.table_u32_len * 4
        mbytes = 8
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._y_stage = self._alloc(ybytes, True)
        self._y_dev = self._alloc(ybytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._m_dev = self._alloc(mbytes)
        self._m_stage = self._alloc(mbytes, True)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_y = Prefix(self.h.resident_generation, self._generation_receipt, ybytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_m = Prefix(self.h.resident_generation, self._generation_receipt, 2)

        vk.vkUpdateDescriptorSets(d, 4, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._y_dev, ybytes),
                                         (self._t_dev, tbytes), (self._m_dev, mbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def eval_table(self, states_u32, targets_u32, table_u32, mask, fallback_tok, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("fibre table exceeds GPU allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        tbytes = tlen * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        key = ("fr", n_rows, tlen, int(mask), int(fallback_tok), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
            vk.vkCmdFillBuffer(cmd, self._m_dev[0], 0, 8, 0)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(fallback_tok), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._m_dev[0], self._m_stage[0], 8)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
                (self._p_t, "replace", 0, tbytes // 4),
                (self._p_m, "replace", 0, 2),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        met = _read_buffer(self.d, self._m_stage[1], (2,), np.dtype("uint32"))
        return dict(tokens=int(met[0]), exact_tokens=int(met[1]), submit_to_fence_ms=submit_ms)


class ResidentFibrePredict(ResidentFibreReadout):
    """GPU-resident FibreSplitReadout prediction kernel with persistent VRAM hash table."""

    def __init__(self, handles, max_rows=4096, table_u32_len=1 << 23, workspace_limit=256 << 20):
        self._table_uploaded = False
        self._mask = 0
        self._fb = 0
        super().__init__(handles, max_rows=max_rows, table_u32_len=table_u32_len, workspace_limit=workspace_limit)

    def _alloc(self, n, host=False):
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("FibrePredict workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_fibre_predict", "u32")
        b3 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=b3), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=3)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        tbytes = self.table_u32_len * 4
        obytes = self.max_rows * 4
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._o_dev = self._alloc(obytes)
        self._o_stage = self._alloc(obytes, True)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_o = Prefix(self.h.resident_generation, self._generation_receipt, obytes // 4)

        vk.vkUpdateDescriptorSets(d, 3, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._t_dev, tbytes), (self._o_dev, obytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def upload_table(self, table_u32, mask, fallback_tok):
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("fibre table exceeds GPU allocation")
        tbytes = tlen * 4
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        cmd = self._command(); self._begin(cmd)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        self._table_uploaded = True
        self._mask = int(mask)
        self._fb = int(fallback_tok)
        return ms

    def predict_rows(self, states_u32, n_rows, domain_id=0):
        if not self._table_uploaded:
            raise RuntimeError("call upload_table() first")
        if n_rows > self.max_rows:
            raise ValueError("n_rows exceeds max_rows")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        obytes = n_rows * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        key = ("fp", n_rows, self._mask, self._fb, int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, self._mask, self._fb, int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._o_dev[0], self._o_stage[0], obytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_o, "replace", 0, obytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        preds = _read_buffer(self.d, self._o_stage[1], (n_rows,), np.dtype("uint32"))
        return preds, submit_ms


class ResidentQuotientTrain(ResidentFourier):
    """GPU-resident streaming ternary perceptron trainer (x369_ternary_quotient_train.comp)."""

    def __init__(self, handles, *, max_rows=32768, table_u32_len=1 << 23,
                 max_mats=32768, workspace_limit=384 << 20, fence_timeout_ns=90_000_000_000):
        self.max_rows = int(max_rows)
        self.table_u32_len = int(table_u32_len)
        self.max_mats = int(max_mats)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        self._table_uploaded = False
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("QuotientTrain workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_quotient_train", "u32")
        b4 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=4, pBindings=b4), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_INFO if hasattr(vk, "VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_INFO") else vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        ybytes = self.max_rows * 4
        tbytes = self.table_u32_len * 4
        gbytes = self.max_mats * 512 * 4
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._y_stage = self._alloc(ybytes, True)
        self._y_dev = self._alloc(ybytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._g_stage = self._alloc(gbytes, True)
        self._g_dev = self._alloc(gbytes)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_y = Prefix(self.h.resident_generation, self._generation_receipt, ybytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_g = Prefix(self.h.resident_generation, self._generation_receipt, gbytes // 4)

        vk.vkUpdateDescriptorSets(d, 4, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._y_dev, ybytes),
                                         (self._t_dev, tbytes), (self._g_dev, gbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

        # Build resident apply pipeline (table + grad_buf in VRAM)
        code_ap, _ = build("x369_ternary_quotient_apply", "u32")
        b2 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(2)]
        sl_ap = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=2, pBindings=b2), None), vk.vkDestroyDescriptorSetLayout)
        layout_ap = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl_ap], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool_ap = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=2)]), None),
            vk.vkDestroyDescriptorPool)
        ds_ap = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool_ap, descriptorSetCount=1, pSetLayouts=[sl_ap]))[0]
        mod_ap = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code_ap), pCode=code_ap), None), vk.vkDestroyShaderModule)
        pipe_ap = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod_ap, pName=ent),
            layout=layout_ap)], None)[0], vk.vkDestroyPipeline)
        vk.vkUpdateDescriptorSets(d, 2, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds_ap, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._t_dev, tbytes), (self._g_dev, gbytes)])
        ], 0, None)
        self._ctx_ap = (layout_ap, pipe_ap, ds_ap)

    def zero_grads(self, num_mats):
        self.upload_grads(np.zeros((max(1, int(num_mats)) * 512,), dtype=np.int32))

    def upload_grads(self, grads_i32):
        arr = np.ascontiguousarray(grads_i32, dtype=np.int32).reshape(-1)
        gbytes = arr.size * 4
        _write_buffer(self.d, self._g_stage[1], arr)
        cmd = self._command(); self._begin(cmd)
        self._copy(cmd, self._g_stage[0], self._g_dev[0], gbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_g, "replace", 0, gbytes // 4)])
        self._submit(cmd, timeout_ns=self._fence_timeout_ns)

    def train_batch_resident(self, states_u32, targets_u32, mask, table_cap_u32, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        if n_rows > self.max_rows:
            raise ValueError("batch exceeds QuotientTrain allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        key = ("qtr", n_rows, int(mask), int(table_cap_u32), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(table_cap_u32), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
            ])
            self._cmds[key] = cmd
        return self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)

    def apply_epoch(self, num_mats, table_cap_u32, thresh=4):
        layout_ap, pipe_ap, ds_ap = self._ctx_ap
        total_words = int(num_mats) * 32
        key = ("qta", int(num_mats), int(table_cap_u32), int(thresh))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ap)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout_ap, 0, 1, [ds_ap], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [int(num_mats), int(table_cap_u32), int(thresh) & 0xffffffff, 0])
            vk.vkCmdPushConstants(cmd, layout_ap, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (total_words + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, 1)])
            self._cmds[key] = cmd
        return self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)

    def download_table(self, tlen):
        tbytes = int(tlen) * 4
        cmd = self._command(); self._begin(cmd)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
        self._copy(cmd, self._t_dev[0], self._t_stage[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        tbl = _read_buffer(self.d, self._t_stage[1], (int(tlen),), np.dtype("uint32")).copy()
        return tbl, ms

    def upload_table(self, table_u32):
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("table exceeds GPU QuotientTrain allocation")
        tbytes = tlen * 4
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        cmd = self._command(); self._begin(cmd)
        self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        self._table_uploaded = True

    def train_batch(self, states_u32, targets_u32, mask, table_cap_u32, num_mats, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        if n_rows > self.max_rows or num_mats > self.max_mats:
            raise ValueError("batch or mats exceeds QuotientTrain allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        gbytes = max(1, int(num_mats)) * 512 * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        _write_buffer(self.d, self._g_stage[1], np.zeros((max(1, int(num_mats)) * 512,), dtype=np.int32))
        key = ("qt", n_rows, int(mask), int(table_cap_u32), int(num_mats), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._copy(cmd, self._g_stage[0], self._g_dev[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(table_cap_u32), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._g_dev[0], self._g_stage[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
                (self._p_g, "replace", 0, gbytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        grads = _read_buffer(self.d, self._g_stage[1], (max(1, int(num_mats)), 512), np.dtype("int32"))
        return grads, submit_ms





TASK_MODEL_STRIDE = 64


class ResidentTask(ResidentFourier):
    """Formalism-aligned TaskArchitecture GPU owner (width=384 decoupled from vocab)."""

    def __init__(self, handles, *, win_len=64, max_batch_windows=4096, max_models=256,
                 max_gen_tokens=4096, eval_shader="x369_ternary_task_eval",
                 workspace_limit=128 << 20, fence_timeout_ns=90_000_000_000):
        self.eval_shader = str(eval_shader)
        self.win_len = int(win_len)
        self.max_batch_windows = int(max_batch_windows)
        self.max_models = int(max_models)
        self.max_gen_tokens = int(max_gen_tokens)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        try:
            self._build_task()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("Task resident workspace/allocation budget")
        return self._buffer(n, host)

    def _build_task(self):
        d = self.d
        dev_props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device)
        props = dev_props.limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        ecode, _ = build(self.eval_shader, "u32")
        scode, _ = build("x369_ternary_h4_select", "u32")
        gcode, _ = build("x369_ternary_task_gen", "u32")

        b3 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        b2 = b3[:2]
        sl3 = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=b3), None), vk.vkDestroyDescriptorSetLayout)
        sl2 = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=2, pBindings=b2), None), vk.vkDestroyDescriptorSetLayout)
        l3 = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl3], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        l2 = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl2], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=3, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=8)]), None),
            vk.vkDestroyDescriptorPool)
        sets = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=3, pSetLayouts=[sl3, sl2, sl3]))

        def mk_pipe(code, layout):
            ent = vk.ffi.new("char[]", b"main")
            mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
            pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                stage=vk.VkPipelineShaderStageCreateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
                layout=layout)], None)[0], vk.vkDestroyPipeline)
            return ent, pipe

        e0, epipe = mk_pipe(ecode, l3)
        e1, spipe = mk_pipe(scode, l2)
        e2, gpipe = mk_pipe(gcode, l3)
        self._ents = [e0, e1, e2]

        wbytes = self.max_batch_windows * self.win_len * 4
        mbytes = self.max_models * TASK_MODEL_STRIDE * 4
        cbytes = self.max_models * 3 * 4
        obytes = 16
        gbytes = self.max_gen_tokens * 4

        self._win_stage = self._alloc(wbytes, True)
        self._win_dev = self._alloc(wbytes)
        self._mod_stage = self._alloc(mbytes, True)
        self._mod_dev = self._alloc(mbytes)
        self._cum_dev = self._alloc(cbytes)
        self._cum_stage = self._alloc(cbytes, True)
        self._out_dev = self._alloc(obytes)
        self._out_stage = self._alloc(obytes, True)
        self._gen_dev = self._alloc(gbytes)
        self._gen_stage = self._alloc(gbytes, True)
        sbytes = self.max_batch_windows * (self.win_len - 1) * 12 * 8
        self._states_bytes = sbytes
        self._states_dev = self._alloc(sbytes)
        self._states_stage = self._alloc(sbytes, True)

        self._p_win = Prefix(self.h.resident_generation, self._generation_receipt, wbytes // 4)
        self._p_mod = Prefix(self.h.resident_generation, self._generation_receipt, mbytes // 4)
        self._p_cum = Prefix(self.h.resident_generation, self._generation_receipt, cbytes // 4)
        self._p_out = Prefix(self.h.resident_generation, self._generation_receipt, 4)
        self._p_gen = Prefix(self.h.resident_generation, self._generation_receipt, gbytes // 4)
        self._p_states = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)

        def write_ds(ds, bufs):
            vk.vkUpdateDescriptorSets(d, len(bufs), [
                vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=ds, dstBinding=i, descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
                for i, (b, sz) in enumerate(bufs)], 0, None)

        write_ds(sets[0], [(self._win_dev, wbytes), (self._mod_dev, mbytes), (self._cum_dev, cbytes)])
        write_ds(sets[1], [(self._cum_dev, cbytes), (self._out_dev, obytes)])
        write_ds(sets[2], [(self._win_dev, wbytes), (self._mod_dev, mbytes), (self._gen_dev, gbytes)])
        self._ctx = (l3, l2, epipe, spipe, gpipe, sets[0], sets[1], sets[2], cbytes)

    def eval_models(self, windows_u32, models_u32, reset_cum=True, select_winner=True):
        n_win = int(windows_u32.shape[0])
        n_mod = int(models_u32.shape[0])
        l3, l2, epipe, spipe, _, eds, sds, _, cbytes = self._ctx
        wbytes = n_win * self.win_len * 4
        mbytes = n_mod * TASK_MODEL_STRIDE * 4
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32, dtype=np.uint32))
        _write_buffer(self.d, self._mod_stage[1], np.ascontiguousarray(models_u32, dtype=np.uint32))

        key = ("eval_m", n_win, n_mod, bool(reset_cum), bool(select_winner))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd); effects = []
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
            self._copy(cmd, self._mod_stage[0], self._mod_dev[0], mbytes)
            effects.append((self._p_win, "replace", 0, wbytes // 4))
            effects.append((self._p_mod, "replace", 0, mbytes // 4))
            if reset_cum:
                vk.vkCmdFillBuffer(cmd, self._cum_dev[0], 0, cbytes, 0)
                effects.append((self._p_cum, "replace", 0, cbytes // 4))
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, epipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, l3, 0, 1, [eds], 0, None)
            edata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, n_mod, 0])
            vk.vkCmdPushConstants(cmd, l3, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, edata)
            vk.vkCmdDispatch(cmd, n_mod, 1, 1)
            effects.append((self._p_cum, "preserve", 0, cbytes // 4))
            if select_winner:
                self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
                vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, spipe)
                vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0, 1, [sds], 0, None)
                sdata = vk.ffi.new("uint32_t[4]", [n_mod, 0, 0, 0])
                vk.vkCmdPushConstants(cmd, l2, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, sdata)
                vk.vkCmdDispatch(cmd, 1, 1, 1)
                effects.append((self._p_out, "replace", 0, 4))
                self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                              vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
                self._copy(cmd, self._out_dev[0], self._out_stage[0], 16)
                self._copy(cmd, self._cum_dev[0], self._cum_stage[0], n_mod * 12)
                self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                              vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, effects)
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        winner = _read_buffer(self.d, self._out_stage[1], (4,), np.dtype("uint32")) if select_winner else None
        cum = _read_buffer(self.d, self._cum_stage[1], (n_mod, 3), np.dtype("uint32")) if select_winner else None
        return dict(winner=winner, cum=cum, submit_to_fence_ms=submit_ms)

    def generate(self, prompt_u32, model_u32, gen_steps):
        n_p = int(len(prompt_u32))
        gen_steps = int(gen_steps)
        l3, _, _, _, gpipe, _, _, gds, _ = self._ctx
        pbytes = n_p * 4
        mbytes = TASK_MODEL_STRIDE * 4
        gbytes = gen_steps * 4
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(prompt_u32, dtype=np.uint32))
        _write_buffer(self.d, self._mod_stage[1], np.ascontiguousarray(model_u32, dtype=np.uint32))
        key = ("gen_m", n_p, gen_steps)
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], pbytes)
            self._copy(cmd, self._mod_stage[0], self._mod_dev[0], mbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, gpipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, l3, 0, 1, [gds], 0, None)
            gdata = vk.ffi.new("uint32_t[4]", [n_p, gen_steps, 0, 0])
            vk.vkCmdPushConstants(cmd, l3, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, gdata)
            vk.vkCmdDispatch(cmd, 1, 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._gen_dev[0], self._gen_stage[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_win, "replace", 0, max(1, pbytes // 4)),
                (self._p_mod, "replace", 0, mbytes // 4),
                (self._p_gen, "replace", 0, max(1, gbytes // 4)),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        out = _read_buffer(self.d, self._gen_stage[1], (gen_steps,), np.dtype("uint32"))
        return dict(tokens=out, submit_to_fence_ms=submit_ms,
                    gen_tok_per_s=gen_steps / (submit_ms / 1000.0) if submit_ms > 0 else 0.0)


class ResidentStructuredStates(ResidentFourier):
    """P0.9 Shared-forward GPU SWAR state exporter for structured_task (384 = 12 uvec2)."""

    def __init__(self, handles, *, win_len=64, max_batch_windows=512,
                 workspace_limit=128 << 20, fence_timeout_ns=90_000_000_000):
        self.win_len = int(win_len)
        self.max_batch_windows = int(max_batch_windows)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("StructuredStates workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_structured_states", "u32")
        b3 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=b3), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=3)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        wbytes = self.max_batch_windows * self.win_len * 4
        mbytes = TASK_MODEL_STRIDE * 4
        sbytes = self.max_batch_windows * (self.win_len - 1) * 12 * 8
        self._win_stage = self._alloc(wbytes, True)
        self._win_dev = self._alloc(wbytes)
        self._mod_stage = self._alloc(mbytes, True)
        self._mod_dev = self._alloc(mbytes)
        self._st_dev = self._alloc(sbytes)
        self._st_stage = self._alloc(sbytes, True)

        self._p_win = Prefix(self.h.resident_generation, self._generation_receipt, wbytes // 4)
        self._p_mod = Prefix(self.h.resident_generation, self._generation_receipt, mbytes // 4)
        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)

        vk.vkUpdateDescriptorSets(d, 3, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._win_dev, wbytes), (self._mod_dev, mbytes), (self._st_dev, sbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def export_states(self, windows_u32, model_u32):
        n_win = int(windows_u32.shape[0])
        layout, pipe, ds = self._ctx
        wbytes = n_win * self.win_len * 4
        mbytes = TASK_MODEL_STRIDE * 4
        sbytes = n_win * (self.win_len - 1) * 12 * 8
        _write_buffer(self.d, self._win_stage[1], np.ascontiguousarray(windows_u32, dtype=np.uint32))
        _write_buffer(self.d, self._mod_stage[1], np.ascontiguousarray(model_u32, dtype=np.uint32))
        key = ("st", n_win)
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._win_stage[0], self._win_dev[0], wbytes)
            self._copy(cmd, self._mod_stage[0], self._mod_dev[0], mbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_win, self.win_len, 0, 0])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, (n_win + 63) // 64, 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._st_dev[0], self._st_stage[0], sbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_win, "replace", 0, wbytes // 4),
                (self._p_mod, "replace", 0, mbytes // 4),
                (self._p_st, "replace", 0, sbytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        states = _read_buffer(self.d, self._st_stage[1], (n_win * (self.win_len - 1), 12, 2), np.dtype("uint32"))
        return states, submit_ms


class ResidentFibreReadout(ResidentFourier):
    """GPU-resident FibreSplitReadout + CorrectionSubsystem hash evaluator."""

    def __init__(self, handles, *, max_rows=32768, table_u32_len=1 << 23,
                 workspace_limit=256 << 20, fence_timeout_ns=90_000_000_000):
        self.max_rows = int(max_rows)
        self.table_u32_len = int(table_u32_len)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("FibreReadout workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_fibre_readout", "u32")
        b4 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=4, pBindings=b4), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        ybytes = self.max_rows * 4
        tbytes = self.table_u32_len * 4
        mbytes = 8
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._y_stage = self._alloc(ybytes, True)
        self._y_dev = self._alloc(ybytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._m_dev = self._alloc(mbytes)
        self._m_stage = self._alloc(mbytes, True)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_y = Prefix(self.h.resident_generation, self._generation_receipt, ybytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_m = Prefix(self.h.resident_generation, self._generation_receipt, 2)

        vk.vkUpdateDescriptorSets(d, 4, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._y_dev, ybytes),
                                         (self._t_dev, tbytes), (self._m_dev, mbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def eval_table(self, states_u32, targets_u32, table_u32, mask, fallback_tok, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("fibre table exceeds GPU allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        tbytes = tlen * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        key = ("fr", n_rows, tlen, int(mask), int(fallback_tok), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
            vk.vkCmdFillBuffer(cmd, self._m_dev[0], 0, 8, 0)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(fallback_tok), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._m_dev[0], self._m_stage[0], 8)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
                (self._p_t, "replace", 0, tbytes // 4),
                (self._p_m, "replace", 0, 2),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        met = _read_buffer(self.d, self._m_stage[1], (2,), np.dtype("uint32"))
        return dict(tokens=int(met[0]), exact_tokens=int(met[1]), submit_to_fence_ms=submit_ms)


class ResidentFibrePredict(ResidentFibreReadout):
    """GPU-resident FibreSplitReadout prediction kernel with persistent VRAM hash table."""

    def __init__(self, handles, max_rows=4096, table_u32_len=1 << 23, workspace_limit=256 << 20):
        self._table_uploaded = False
        self._mask = 0
        self._fb = 0
        super().__init__(handles, max_rows=max_rows, table_u32_len=table_u32_len, workspace_limit=workspace_limit)

    def _alloc(self, n, host=False):
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("FibrePredict workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_fibre_predict", "u32")
        b3 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(3)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=3, pBindings=b3), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=3)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        tbytes = self.table_u32_len * 4
        obytes = self.max_rows * 4
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._o_dev = self._alloc(obytes)
        self._o_stage = self._alloc(obytes, True)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_o = Prefix(self.h.resident_generation, self._generation_receipt, obytes // 4)

        vk.vkUpdateDescriptorSets(d, 3, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._t_dev, tbytes), (self._o_dev, obytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

    def upload_table(self, table_u32, mask, fallback_tok):
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("fibre table exceeds GPU allocation")
        tbytes = tlen * 4
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        cmd = self._command(); self._begin(cmd)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT)
        self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        self._table_uploaded = True
        self._mask = int(mask)
        self._fb = int(fallback_tok)
        return ms

    def predict_rows(self, states_u32, n_rows, domain_id=0):
        if not self._table_uploaded:
            raise RuntimeError("call upload_table() first")
        if n_rows > self.max_rows:
            raise ValueError("n_rows exceeds max_rows")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        obytes = n_rows * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        key = ("fp", n_rows, self._mask, self._fb, int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, self._mask, self._fb, int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._o_dev[0], self._o_stage[0], obytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_o, "replace", 0, obytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        preds = _read_buffer(self.d, self._o_stage[1], (n_rows,), np.dtype("uint32"))
        return preds, submit_ms


class ResidentQuotientTrain(ResidentFourier):
    """GPU-resident streaming ternary perceptron trainer (x369_ternary_quotient_train.comp)."""

    def __init__(self, handles, *, max_rows=32768, table_u32_len=1 << 23,
                 max_mats=32768, workspace_limit=384 << 20, fence_timeout_ns=90_000_000_000):
        self.max_rows = int(max_rows)
        self.table_u32_len = int(table_u32_len)
        self.max_mats = int(max_mats)
        self._fence_timeout_ns = fence_timeout_ns
        handles.validate_owner()
        self.h = handles
        self.d = handles.device
        self._cleanup = []
        self._pending = False
        self._poisoned = False
        self._closed = False
        self._batch = False
        self._borrowers = 0
        self._device_user = None
        self._device_owners = []
        self._metadata_owner = None
        self._borrowed = False
        self._leased_owners = []
        self._prefix_commands = {}
        self._prefix_transaction = None
        self._generation_receipt = handles.resident_generation.admit()
        self._bytes = 0
        self._allocation_count = 0
        self._limit = workspace_limit
        self._cmds = {}
        self._table_uploaded = False
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _alloc(self, n, host=False):
        self._bytes += n
        self._allocation_count += 1
        if self._bytes > self._limit or self._allocation_count > self._max_allocations:
            raise ValueError("QuotientTrain workspace budget")
        return self._buffer(n, host)

    def _build(self):
        d = self.d
        props = vk.vkGetPhysicalDeviceProperties(self.h.physical_device).limits
        self._max_allocations = min(512, int(props.maxMemoryAllocationCount))
        self.pool = self._own(vk.vkCreateCommandPool(d, vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.h.queue_family_index), None), vk.vkDestroyCommandPool)
        self.fence = self._own(vk.vkCreateFence(d, vk.VkFenceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None), vk.vkDestroyFence)

        code, _ = build("x369_ternary_quotient_train", "u32")
        b4 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(4)]
        sl = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=4, pBindings=b4), None), vk.vkDestroyDescriptorSetLayout)
        layout = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None),
            vk.vkDestroyDescriptorPool)
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool, descriptorSetCount=1, pSetLayouts=[sl]))[0]
        ent = vk.ffi.new("char[]", b"main")
        mod = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code), pCode=code), None), vk.vkDestroyShaderModule)
        pipe = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_INFO if hasattr(vk, "VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_INFO") else vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName=ent),
            layout=layout)], None)[0], vk.vkDestroyPipeline)
        self._ent = ent

        sbytes = self.max_rows * 12 * 8
        ybytes = self.max_rows * 4
        tbytes = self.table_u32_len * 4
        gbytes = self.max_mats * 512 * 4
        self._st_stage = self._alloc(sbytes, True)
        self._st_dev = self._alloc(sbytes)
        self._y_stage = self._alloc(ybytes, True)
        self._y_dev = self._alloc(ybytes)
        self._t_stage = self._alloc(tbytes, True)
        self._t_dev = self._alloc(tbytes)
        self._g_stage = self._alloc(gbytes, True)
        self._g_dev = self._alloc(gbytes)

        self._p_st = Prefix(self.h.resident_generation, self._generation_receipt, sbytes // 4)
        self._p_y = Prefix(self.h.resident_generation, self._generation_receipt, ybytes // 4)
        self._p_t = Prefix(self.h.resident_generation, self._generation_receipt, tbytes // 4)
        self._p_g = Prefix(self.h.resident_generation, self._generation_receipt, gbytes // 4)

        vk.vkUpdateDescriptorSets(d, 4, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._st_dev, sbytes), (self._y_dev, ybytes),
                                         (self._t_dev, tbytes), (self._g_dev, gbytes)])
        ], 0, None)
        self._ctx = (layout, pipe, ds)

        # Build resident apply pipeline (table + grad_buf in VRAM)
        code_ap, _ = build("x369_ternary_quotient_apply", "u32")
        b2 = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(2)]
        sl_ap = self._own(vk.vkCreateDescriptorSetLayout(d, vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=2, pBindings=b2), None), vk.vkDestroyDescriptorSetLayout)
        layout_ap = self._own(vk.vkCreatePipelineLayout(d, vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1, pSetLayouts=[sl_ap], pushConstantRangeCount=1,
            pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)]), None),
            vk.vkDestroyPipelineLayout)
        dpool_ap = self._own(vk.vkCreateDescriptorPool(d, vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
            pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=2)]), None),
            vk.vkDestroyDescriptorPool)
        ds_ap = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=dpool_ap, descriptorSetCount=1, pSetLayouts=[sl_ap]))[0]
        mod_ap = self._own(vk.vkCreateShaderModule(d, vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code_ap), pCode=code_ap), None), vk.vkDestroyShaderModule)
        pipe_ap = self._own(vk.vkCreateComputePipelines(d, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=vk.VkPipelineShaderStageCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod_ap, pName=ent),
            layout=layout_ap)], None)[0], vk.vkDestroyPipeline)
        vk.vkUpdateDescriptorSets(d, 2, [
            vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet=ds_ap, dstBinding=i, descriptorCount=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b[0], offset=0, range=sz)])
            for i, (b, sz) in enumerate([(self._t_dev, tbytes), (self._g_dev, gbytes)])
        ], 0, None)
        self._ctx_ap = (layout_ap, pipe_ap, ds_ap)

    def zero_grads(self, num_mats):
        self.upload_grads(np.zeros((max(1, int(num_mats)) * 512,), dtype=np.int32))

    def upload_grads(self, grads_i32):
        arr = np.ascontiguousarray(grads_i32, dtype=np.int32).reshape(-1)
        gbytes = arr.size * 4
        _write_buffer(self.d, self._g_stage[1], arr)
        cmd = self._command(); self._begin(cmd)
        self._copy(cmd, self._g_stage[0], self._g_dev[0], gbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_g, "replace", 0, gbytes // 4)])
        self._submit(cmd, timeout_ns=self._fence_timeout_ns)

    def train_batch_resident(self, states_u32, targets_u32, mask, table_cap_u32, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        if n_rows > self.max_rows:
            raise ValueError("batch exceeds QuotientTrain allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        key = ("qtr", n_rows, int(mask), int(table_cap_u32), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(table_cap_u32), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
            ])
            self._cmds[key] = cmd
        return self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)

    def apply_epoch(self, num_mats, table_cap_u32, thresh=4):
        layout_ap, pipe_ap, ds_ap = self._ctx_ap
        total_words = int(num_mats) * 32
        key = ("qta", int(num_mats), int(table_cap_u32), int(thresh))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe_ap)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout_ap, 0, 1, [ds_ap], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [int(num_mats), int(table_cap_u32), int(thresh) & 0xffffffff, 0])
            vk.vkCmdPushConstants(cmd, layout_ap, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (total_words + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, 1)])
            self._cmds[key] = cmd
        return self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)

    def download_table(self, tlen):
        tbytes = int(tlen) * 4
        cmd = self._command(); self._begin(cmd)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                      vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
        self._copy(cmd, self._t_dev[0], self._t_stage[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        ms = self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        tbl = _read_buffer(self.d, self._t_stage[1], (int(tlen),), np.dtype("uint32")).copy()
        return tbl, ms

    def upload_table(self, table_u32):
        tlen = int(table_u32.shape[0])
        if tlen > self.table_u32_len:
            raise ValueError("table exceeds GPU QuotientTrain allocation")
        tbytes = tlen * 4
        _write_buffer(self.d, self._t_stage[1], np.ascontiguousarray(table_u32, dtype=np.uint32))
        cmd = self._command(); self._begin(cmd)
        self._copy(cmd, self._t_stage[0], self._t_dev[0], tbytes)
        self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT)
        vk.vkEndCommandBuffer(cmd)
        self._record_prefix_effects(cmd, [(self._p_t, "replace", 0, tbytes // 4)])
        self._submit(cmd, timeout_ns=self._fence_timeout_ns)
        self._table_uploaded = True

    def train_batch(self, states_u32, targets_u32, mask, table_cap_u32, num_mats, domain_id=0):
        n_rows = int(targets_u32.shape[0])
        if n_rows > self.max_rows or num_mats > self.max_mats:
            raise ValueError("batch or mats exceeds QuotientTrain allocation")
        layout, pipe, ds = self._ctx
        sbytes = n_rows * 12 * 8
        ybytes = n_rows * 4
        gbytes = max(1, int(num_mats)) * 512 * 4
        _write_buffer(self.d, self._st_stage[1], np.ascontiguousarray(states_u32, dtype=np.uint32))
        _write_buffer(self.d, self._y_stage[1], np.ascontiguousarray(targets_u32, dtype=np.uint32))
        _write_buffer(self.d, self._g_stage[1], np.zeros((max(1, int(num_mats)) * 512,), dtype=np.int32))
        key = ("qt", n_rows, int(mask), int(table_cap_u32), int(num_mats), int(domain_id))
        if key not in self._cmds:
            cmd = self._command(); self._begin(cmd)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT)
            self._copy(cmd, self._st_stage[0], self._st_dev[0], sbytes)
            self._copy(cmd, self._y_stage[0], self._y_dev[0], ybytes)
            self._copy(cmd, self._g_stage[0], self._g_dev[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [ds], 0, None)
            pdata = vk.ffi.new("uint32_t[4]", [n_rows, int(mask), int(table_cap_u32), int(domain_id)])
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pdata)
            vk.vkCmdDispatch(cmd, max(1, (n_rows + 63) // 64), 1, 1)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                          vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT)
            self._copy(cmd, self._g_dev[0], self._g_stage[0], gbytes)
            self._barrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT,
                          vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkEndCommandBuffer(cmd)
            self._record_prefix_effects(cmd, [
                (self._p_st, "replace", 0, sbytes // 4),
                (self._p_y, "replace", 0, ybytes // 4),
                (self._p_g, "replace", 0, gbytes // 4),
            ])
            self._cmds[key] = cmd
        submit_ms = self._submit(self._cmds[key], timeout_ns=self._fence_timeout_ns)
        grads = _read_buffer(self.d, self._g_stage[1], (max(1, int(num_mats)), 512), np.dtype("int32"))
        return grads, submit_ms



