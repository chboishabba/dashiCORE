from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, field
from gpu_dashi_resident_generation import ResidentGeneration
from gpu_dashi_raw_device_owner import RAW_DEVICES,raw_device_address
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from dashi_core.carrier import Carrier
from gpu_common_methods import compile_shader, find_memory_type, resolve_shader, resolve_spv
from gpu_vulkan_adapter import DispatchFn, VulkanKernelConfig

try:
    import vulkan as vk
except ImportError:  # pragma: no cover - exercised only when Vulkan is missing
    vk = None  # type: ignore[assignment]


HOST_VISIBLE_COHERENT = (
    (1 << 1)  # VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
    | (1 << 2)  # VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
)


def _now_ms() -> float:
    return time.perf_counter_ns() / 1e6


@dataclass(frozen=True)
class VulkanDispatchConfig:
    """Device/queue selection for Vulkan carrier dispatch."""

    device_index: int = 0
    queue_family_index: Optional[int] = None
    memory_mode: str = "host_visible"  # "host_visible" (zero-copy) or "device_local" (staged, VRAM-resident)
    shader_float64: bool = False
    expected_pci_bdf: Optional[str] = None  # existing external lease identity
    # None preserves the existing dispatcher default. Explicit policies
    # reuse the independently exercised graphics/compute selector.
    queue_policy: Optional[str] = None


@dataclass(frozen=True)
class DispatchTiming:
    """Capture timing for a single submit→fence + host wall."""

    submit_to_fence_ms: float
    wall_ms: float
    fence_waits: int = 1


def _require_vk() -> None:
    if vk is None:
        raise RuntimeError("vulkan python package not installed; install via `pip install vulkan`")


@dataclass
class VulkanHandles:
    """Bundle of Vulkan objects that can be shared across dispatchers/backends."""

    instance: object
    physical_device: object
    device: object
    queue: object
    queue_family_index: int
    mem_props: object
    allocator: Optional[object] = None
    owns_device: bool = True
    owns_instance: bool = True
    shader_float64_enabled: bool = False
    resident_generation: ResidentGeneration = field(default_factory=ResidentGeneration, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.owns_device and self.owns_instance:
            raise ValueError("borrowed device cannot own its instance")
        self._raw_address=raw_device_address(vk,self.device)
        self._ownership=(self.owns_device,self.owns_instance)
        self._raw_owner=object()
        RAW_DEVICES.claim(self._raw_address,self._raw_owner)

    def __copy__(self):
        raise TypeError("VulkanHandles is a unique raw-device owner")

    def __deepcopy__(self,memo):
        raise TypeError("VulkanHandles is a unique raw-device owner")

    def __reduce_ex__(self,protocol):
        raise TypeError("VulkanHandles cannot be serialized")

    def validate_owner(self):
        if (self.owns_device,self.owns_instance)!=self._ownership:
            raise RuntimeError("raw device ownership flags changed")
        if raw_device_address(vk,self.device)!=self._raw_address:
            raise RuntimeError("raw device changed under wrapper")
        RAW_DEVICES.validate(self._raw_address,self._raw_owner)
        self.resident_generation.available()

    def create_buffer(self, size: int, usage: int, required_flags: int):
        self.validate_owner()
        return _create_buffer(self.device, self.mem_props, size, usage, required_flags)

    def destroy_buffer(self, buffer, memory) -> None:
        self.validate_owner()
        vk.vkDestroyBuffer(self.device, buffer, None)
        vk.vkFreeMemory(self.device, memory, None)

    def close(self) -> None:
        self.validate_owner()
        self.resident_generation.seal()
        if self.device and self.owns_device:
            vk.vkDestroyDevice(self.device, None)
            RAW_DEVICES.destroyed(self._raw_address,self._raw_owner)
        if self.instance and self.owns_instance:
            vk.vkDestroyInstance(self.instance, None)


def verify_lease_physical_device(physical_device, expected_pci_bdf: str) -> str:
    """Fail closed before logical-device creation. A Vulkan ordinal or
    device name is not identity with the existing AMD sysfs lease.
    VK_EXT_pci_bus_info and the Python binding must both be available.
    """
    import re
    if not isinstance(expected_pci_bdf,str) or not re.fullmatch(
        r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\\.[0-7]",expected_pci_bdf):
        raise ValueError("canonical PCI lease identity required")
    props=vk.vkGetPhysicalDeviceProperties(physical_device)
    if int(props.vendorID)!=0x1002:
        raise ValueError("leased Vulkan physical device is not AMD")
    extensions=vk.vkEnumerateDeviceExtensionProperties(physical_device,None)
    names=set()
    for ext in extensions:
        name=ext.extensionName
        if isinstance(name,bytes):name=name.decode("ascii")
        names.add(str(name).split("\\x00",1)[0])
    if "VK_EXT_pci_bus_info" not in names:
        raise RuntimeError("Vulkan physical PCI identity unavailable")
    pci=vk.VkPhysicalDevicePCIBusInfoPropertiesEXT(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT)
    query=vk.VkPhysicalDeviceProperties2(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,pNext=pci)
    vk.vkGetPhysicalDeviceProperties2(physical_device,query)
    bdf=f"{int(pci.pciDomain):04x}:{int(pci.pciBus):02x}:{int(pci.pciDevice):02x}.{int(pci.pciFunction):x}"
    if bdf!=expected_pci_bdf:
        raise ValueError("Vulkan physical PCI device differs from existing lease")
    return bdf


def create_vulkan_handles(dispatch_config: Optional[VulkanDispatchConfig] = None) -> VulkanHandles:
    """Create and return shared Vulkan handles according to dispatch config."""
    _require_vk()
    cfg = dispatch_config or VulkanDispatchConfig()

    app_info = vk.VkApplicationInfo(
        sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pApplicationName="dashiCORE",
        applicationVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        pEngineName="dashiCORE",
        engineVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        apiVersion=vk.VK_MAKE_VERSION(1, 2, 0),
    )
    create_info = vk.VkInstanceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pApplicationInfo=app_info,
    )
    instance = vk.vkCreateInstance(create_info, None)

    # No logical device exists yet; a failed physical identity check must
    # retire the instance and must never open another device as fallback.
    try:
        physical_devices = vk.vkEnumeratePhysicalDevices(instance)
        if not physical_devices:
            raise RuntimeError("No Vulkan physical devices found")
        if type(cfg.device_index) is not int or not 0<=cfg.device_index<len(physical_devices):
            raise ValueError("Vulkan device ordinal outside enumeration")
        physical_device = physical_devices[cfg.device_index]
        if cfg.expected_pci_bdf is not None:
            verify_lease_physical_device(physical_device,cfg.expected_pci_bdf)
        queue_family_index = _pick_compute_queue_family(physical_device, cfg.queue_family_index, cfg.queue_policy)
    except BaseException:
        vk.vkDestroyInstance(instance,None)
        raise
    device, queue = _create_device_and_queue(physical_device, queue_family_index, cfg.shader_float64)
    mem_props = vk.vkGetPhysicalDeviceMemoryProperties(physical_device)
    return VulkanHandles(
        instance=instance,
        physical_device=physical_device,
        device=device,
        queue=queue,
        queue_family_index=queue_family_index,
        mem_props=mem_props,
        shader_float64_enabled=cfg.shader_float64,
    )


# Exact selector from dashiCORE 2fce981d, original pinned queue diagnostic.
def select_compute_family(families, compute_bit, graphics_bit, preferred=None, policy="auto"):
    """Pure selector; explicit requests never fall back."""
    if policy not in ("auto", "dedicated_compute_required", "graphics_compute_required"):
        raise ValueError("unknown queue policy")
    def eligible(p):
        count, flags = p
        return count > 0 and bool(flags & compute_bit) and (
            policy == "auto" or bool(flags & graphics_bit) == (policy == "graphics_compute_required"))
    if preferred is not None:
        if type(preferred) is not int or not 0 <= preferred < len(families) or not eligible(families[preferred]):
            raise ValueError("requested queue family unavailable or incompatible")
        return preferred
    candidates = [i for i,p in enumerate(families) if eligible(p)]
    if policy == "auto":
        candidates.sort(key=lambda i: bool(families[i][1] & graphics_bit))
    if not candidates:
        raise RuntimeError("required compute queue topology unavailable")
    return candidates[0]



def _pick_compute_queue_family(physical_device, preferred: Optional[int] = None, policy: Optional[str] = None) -> int:
    queue_families = vk.vkGetPhysicalDeviceQueueFamilyProperties(physical_device)
    if policy is not None:
        return select_compute_family([(int(p.queueCount), int(p.queueFlags)) for p in queue_families],
                                     vk.VK_QUEUE_COMPUTE_BIT, vk.VK_QUEUE_GRAPHICS_BIT, preferred, policy)
    if preferred is not None:
        props = queue_families[preferred]
        if props.queueFlags & vk.VK_QUEUE_COMPUTE_BIT:
            return preferred
    for idx, props in enumerate(queue_families):
        if props.queueFlags & vk.VK_QUEUE_COMPUTE_BIT:
            return idx
    raise RuntimeError("No compute-capable queue family found")


def _create_buffer(device, mem_props, size: int, usage: int, required_flags: int):
    buffer_info = vk.VkBufferCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        size=size,
        usage=usage,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
    )
    buffer = vk.vkCreateBuffer(device, buffer_info, None)
    mem_req = vk.vkGetBufferMemoryRequirements(device, buffer)
    mem_type_index = find_memory_type(mem_props, mem_req.memoryTypeBits, required_flags)
    alloc_info = vk.VkMemoryAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        allocationSize=mem_req.size,
        memoryTypeIndex=mem_type_index,
    )
    memory = vk.vkAllocateMemory(device, alloc_info, None)
    vk.vkBindBufferMemory(device, buffer, memory, 0)
    return buffer, memory


def _write_buffer(device, memory, data: np.ndarray) -> None:
    mapped = vk.vkMapMemory(device, memory, 0, data.nbytes, 0)
    try:
        data_bytes = data.tobytes()
        if _try_write_via_buffer(mapped, data_bytes):
            return
        addr = _ptr_to_int(mapped)
        ctypes.memmove(ctypes.c_void_p(addr), data.ctypes.data, data.nbytes)
    finally:
        vk.vkUnmapMemory(device, memory)


def _read_buffer(device, memory, shape: Sequence[int], dtype: np.dtype) -> np.ndarray:
    bytes_len = int(np.prod(shape)) * np.dtype(dtype).itemsize
    mapped = vk.vkMapMemory(device, memory, 0, bytes_len, 0)
    try:
        try:
            mv = memoryview(mapped)
            return np.frombuffer(mv, dtype=dtype, count=int(np.prod(shape))).reshape(shape).copy()
        except TypeError:
            addr = _ptr_to_int(mapped)
            buf = ctypes.string_at(addr, bytes_len)
            return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()
    finally:
        vk.vkUnmapMemory(device, memory)


def _try_write_via_buffer(mapped, data_bytes: bytes) -> bool:
    try:
        mv = memoryview(mapped)
    except TypeError:
        return False
    try:
        mv[: len(data_bytes)] = data_bytes
        return True
    except (TypeError, ValueError):
        return False


def _ptr_to_int(ptr) -> int:
    try:
        return int(ptr)
    except (TypeError, ValueError):
        if isinstance(ptr, bytes):
            return int.from_bytes(ptr, "little")
        try:
            return ctypes.addressof(ctypes.c_char.from_buffer(ptr))
        except TypeError:
            raise TypeError("Cannot convert mapped pointer to address")


def _create_device_and_queue(physical_device, queue_family_index: int, shader_float64: bool = False):
    if shader_float64 and not vk.vkGetPhysicalDeviceFeatures(physical_device).shaderFloat64:
        raise RuntimeError("shaderFloat64 not supported")
    priorities = [1.0]
    queue_info = vk.VkDeviceQueueCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        queueFamilyIndex=queue_family_index,
        queueCount=1,
        pQueuePriorities=priorities,
    )
    device_info = vk.VkDeviceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,
        pQueueCreateInfos=[queue_info],
        pEnabledFeatures=vk.VkPhysicalDeviceFeatures(shaderFloat64=shader_float64),
    )
    device = vk.vkCreateDevice(physical_device, device_info, None)
    queue = vk.vkGetDeviceQueue(device, queue_family_index, 0)
    return device, queue


class VulkanCarrierDispatcher:
    """
    Minimal Vulkan compute dispatcher for Carrier tensors.

    Uses a storage-buffer GLSL compute shader compiled to SPIR-V. Expects four bindings:
    sign_in (int32), support_in (uint32), sign_out (int32), support_out (uint32).
    """

    def __init__(
        self,
        config: VulkanKernelConfig,
        dispatch_config: Optional[VulkanDispatchConfig] = None,
        *,
        shared_handles: Optional[VulkanHandles] = None,
    ):
        _require_vk()
        self.config = config
        self.dispatch_config = dispatch_config or VulkanDispatchConfig()
        self.shared_handles = shared_handles

    def __call__(self, carrier: Carrier) -> Carrier:
        return self.dispatch(carrier)

    def dispatch(self, carrier: Carrier) -> Carrier:
        """Single-dispatch convenience wrapper (kept for adapter compatibility)."""
        import os

        dispatches = int(os.getenv("DASHI_VULKAN_DISPATCHES", "1"))
        collect = bool(os.getenv("DASHI_VULKAN_TIMING"))
        debug = bool(os.getenv("DASHI_VULKAN_DEBUG"))

        out, timing, _ = self.dispatch_batched(
            carrier,
            dispatches=dispatches,
            collect_timing=collect,
            hash_only=False,
            handles=self.shared_handles,
        )
        if collect and timing is not None:
            print(
                f"[vk][dispatch] submit→fence={timing.submit_to_fence_ms:.3f} ms, wall={timing.wall_ms:.3f} ms, fence_waits={timing.fence_waits}, dispatches={dispatches}"
            )
        elif debug:
            print(f"[vk][dispatch] dispatches={dispatches} (timing disabled)")
        return out

    def dispatch_batched(
        self,
        carrier: Carrier,
        dispatches: int = 1,
        *,
        collect_timing: bool = False,
        hash_only: bool = False,
        handles: Optional[VulkanHandles] = None,
    ):
        """Record `dispatches` dispatches into one command buffer, submit once, wait once.

        When `hash_only` is True (device_local path), compute a GPU-side hash of outputs and
        avoid full readback; returns (Carrier | None, DispatchTiming | None, hash_value | None).
        """
        _require_vk()
        compile_shader(self.config.shader_path, self.config.spv_path)

        active_handles: Optional[VulkanHandles] = handles or self.shared_handles
        owns_handles = active_handles is None
        if active_handles is None:
            active_handles = create_vulkan_handles(self.dispatch_config)

        active_handles.validate_owner()
        device = active_handles.device
        queue = active_handles.queue
        mem_props = active_handles.mem_props
        instance = active_handles.instance
        physical_device = active_handles.physical_device
        queue_family_index = active_handles.queue_family_index

        sign_in, support_in, n, k = self._prepare_inputs(carrier)
        sign_out = np.empty_like(sign_in)
        support_out = np.empty_like(support_in)

        # Buffers and memories are tracked per role to avoid binding-order mixups.
        buffers = {}
        memories = {}
        staging_buffers = {}
        staging_memories = {}
        hash_buffer = None
        hash_memory = None
        hash_staging_buffer = None
        hash_staging_memory = None
        memory_mode = getattr(self.dispatch_config, "memory_mode", "host_visible")
        if memory_mode not in ("host_visible", "device_local"):
            memory_mode = "host_visible"
        submit_ms = None
        wall_start = _now_ms()
        try:
            if memory_mode == "device_local":
                # Device-local buffers for compute, host-visible staging for IO
                usage_storage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                usage_copy_src = vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                usage_copy_dst = vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT
                hash_shader_path = resolve_shader("hash_reduce")
                hash_spv_path = resolve_spv(hash_shader_path.stem)
                if hash_only:
                    compile_shader(hash_shader_path, hash_spv_path)

                # Staging inputs (host visible, copy src)
                for name, arr in (("support_in", support_in), ("sign_in", sign_in)):
                    buf, mem = _create_buffer(device, mem_props, arr.nbytes, usage_copy_src, HOST_VISIBLE_COHERENT)
                    staging_buffers[name] = buf
                    staging_memories[name] = mem
                # Device buffers (storage + copy src/dst)
                for name, arr in (
                    ("support_in", support_in),
                    ("sign_in", sign_in),
                    ("support_out", support_out),
                    ("sign_out", sign_out),
                ):
                    buf, mem = _create_buffer(
                        device,
                        mem_props,
                        arr.nbytes,
                        usage_storage | usage_copy_src | usage_copy_dst,
                        vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    )
                    buffers[name] = buf
                    memories[name] = mem
                # Device-local hash buffer (4 bytes) plus staging hash buffer
                hash_buffer, hash_memory = _create_buffer(
                    device,
                    mem_props,
                    4,
                    usage_storage | usage_copy_src | usage_copy_dst,
                    vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )
                hash_staging_buffer, hash_staging_memory = _create_buffer(
                    device,
                    mem_props,
                    4,
                    usage_copy_dst,
                    HOST_VISIBLE_COHERENT,
                )
                # Staging outputs (host visible, copy dst)
                for name, arr in (("support_out", support_out), ("sign_out", sign_out)):
                    buf, mem = _create_buffer(device, mem_props, arr.nbytes, usage_copy_dst, HOST_VISIBLE_COHERENT)
                    staging_buffers[name] = buf
                    staging_memories[name] = mem

                # Upload inputs to staging
                _write_buffer(device, staging_memories["support_in"], support_in)
                _write_buffer(device, staging_memories["sign_in"], sign_in)

                descriptor_set_layout, pipeline_layout = self._build_layouts(device)
                shader_module = self._create_shader_module(device, self.config.spv_path)
                pipeline = self._create_pipeline(device, pipeline_layout, shader_module)
                descriptor_pool, descriptor_set = self._allocate_descriptors(device, descriptor_set_layout)
                self._bind_buffers(
                    device,
                    descriptor_set,
                    buffers,
                    {"support_in": support_in, "sign_in": sign_in, "support_out": support_out, "sign_out": sign_out},
                )
                command_pool, command_buffer = self._build_command_buffer(device, queue_family_index)

                hash_handles: dict = {}
                submit_ms = self._record_with_copies(
                    device=device,
                    command_buffer=command_buffer,
                    pipeline=pipeline,
                    pipeline_layout=pipeline_layout,
                    descriptor_set=descriptor_set,
                    queue=queue,
                    global_size=n,
                    staging_support_in=staging_buffers["support_in"],
                    staging_sign_in=staging_buffers["sign_in"],
                    device_support_in=buffers["support_in"],
                    device_sign_in=buffers["sign_in"],
                    staging_support_out=staging_buffers["support_out"],
                    staging_sign_out=staging_buffers["sign_out"],
                    device_support_out=buffers["support_out"],
                    device_sign_out=buffers["sign_out"],
                    sign_nbytes=sign_in.nbytes,
                    support_nbytes=support_in.nbytes,
                    dispatch_count=max(1, int(dispatches)),
                    hash_only=hash_only,
                    hash_buffer=hash_buffer,
                    hash_staging_buffer=hash_staging_buffer,
                    hash_push_constant=sign_in.shape[0],
                    hash_spv_path=hash_spv_path if hash_only else None,
                    hash_handles=hash_handles,
                    push_consts=(n, k),
                )

                if not hash_only:
                    sign_result = _read_buffer(device, staging_memories["sign_out"], sign_out.shape, sign_out.dtype)
                    support_result = _read_buffer(device, staging_memories["support_out"], support_out.shape, support_out.dtype)
                else:
                    sign_result = None
                    support_result = None
                hash_value = None
                if hash_only:
                    mapped = vk.vkMapMemory(device, hash_staging_memory, 0, 4, 0)
                    try:
                        try:
                            mv = memoryview(mapped)
                            hash_value = int(np.frombuffer(mv, dtype=np.uint32, count=1)[0])
                        except TypeError:
                            addr = _ptr_to_int(mapped)
                            buf = ctypes.string_at(addr, 4)
                            hash_value = int(np.frombuffer(buf, dtype=np.uint32, count=1)[0])
                    finally:
                        vk.vkUnmapMemory(device, hash_staging_memory)
            else:
                host_flags = HOST_VISIBLE_COHERENT
                buffer_usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT

                for name, arr in (
                    ("support_in", support_in),
                    ("sign_in", sign_in),
                    ("support_out", support_out),
                    ("sign_out", sign_out),
                ):
                    buffer, memory = _create_buffer(device, mem_props, arr.nbytes, buffer_usage, host_flags)
                    buffers[name] = buffer
                    memories[name] = memory

                _write_buffer(device, memories["support_in"], support_in)
                _write_buffer(device, memories["sign_in"], sign_in)

                descriptor_set_layout, pipeline_layout = self._build_layouts(device)
                shader_module = self._create_shader_module(device, self.config.spv_path)
                pipeline = self._create_pipeline(device, pipeline_layout, shader_module)
                descriptor_pool, descriptor_set = self._allocate_descriptors(device, descriptor_set_layout)
                self._bind_buffers(
                    device,
                    descriptor_set,
                    buffers,
                    {"support_in": support_in, "sign_in": sign_in, "support_out": support_out, "sign_out": sign_out},
                )
                command_pool, command_buffer = self._build_command_buffer(device, queue_family_index)

                submit_ms = self._record_and_submit(
                    device=device,
                    command_buffer=command_buffer,
                    pipeline=pipeline,
                    pipeline_layout=pipeline_layout,
                    descriptor_set=descriptor_set,
                    queue=queue,
                    global_size=n,
                    dispatch_count=max(1, int(dispatches)),
                    push_consts=(n, k),
                )

                sign_result = _read_buffer(device, memories["sign_out"], sign_out.shape, sign_out.dtype)
                support_result = _read_buffer(device, memories["support_out"], support_out.shape, support_out.dtype)
                hash_value = None

            carrier_out = None
            if sign_result is not None and support_result is not None:
                support = support_result.astype(bool)
                sign = np.asarray(np.sign(sign_result), dtype=np.int8)
                carrier_out = Carrier(support=support, sign=sign)
            timing = None
            if collect_timing and submit_ms is not None:
                wall_ms = _now_ms() - wall_start
                timing = DispatchTiming(submit_to_fence_ms=submit_ms, wall_ms=wall_ms, fence_waits=1)
            return carrier_out, timing, hash_value
        finally:
            # Clean up resources (reverse order of creation where relevant)
            if 'command_pool' in locals():
                vk.vkDestroyCommandPool(device, command_pool, None)
            if 'descriptor_pool' in locals():
                vk.vkDestroyDescriptorPool(device, descriptor_pool, None)
            if 'pipeline' in locals():
                vk.vkDestroyPipeline(device, pipeline, None)
            if 'pipeline_layout' in locals():
                vk.vkDestroyPipelineLayout(device, pipeline_layout, None)
            if 'descriptor_set_layout' in locals():
                vk.vkDestroyDescriptorSetLayout(device, descriptor_set_layout, None)
            if 'shader_module' in locals():
                vk.vkDestroyShaderModule(device, shader_module, None)
            for buf in staging_buffers.values():
                vk.vkDestroyBuffer(device, buf, None)
            for mem in staging_memories.values():
                vk.vkFreeMemory(device, mem, None)
            for buf in buffers.values():
                vk.vkDestroyBuffer(device, buf, None)
            for mem in memories.values():
                vk.vkFreeMemory(device, mem, None)
            if hash_buffer is not None:
                vk.vkDestroyBuffer(device, hash_buffer, None)
            if hash_memory is not None:
                vk.vkFreeMemory(device, hash_memory, None)
            if hash_staging_buffer is not None:
                vk.vkDestroyBuffer(device, hash_staging_buffer, None)
            if hash_staging_memory is not None:
                vk.vkFreeMemory(device, hash_staging_memory, None)
            if 'hash_handles' in locals():
                h = hash_handles
                if h.get("hash_descriptor_pool"):
                    vk.vkDestroyDescriptorPool(device, h["hash_descriptor_pool"], None)
                if h.get("hash_pipeline"):
                    vk.vkDestroyPipeline(device, h["hash_pipeline"], None)
                if h.get("hash_pipeline_layout"):
                    vk.vkDestroyPipelineLayout(device, h["hash_pipeline_layout"], None)
                if h.get("hash_set_layout"):
                    vk.vkDestroyDescriptorSetLayout(device, h["hash_set_layout"], None)
                if h.get("hash_shader"):
                    vk.vkDestroyShaderModule(device, h["hash_shader"], None)
            if owns_handles and active_handles is not None:
                active_handles.close()

    def _prepare_inputs(self, carrier: Carrier) -> Tuple[np.ndarray, np.ndarray, int, int]:
        sign_in = carrier.sign.astype(np.int32, copy=False)
        support_in = carrier.support.astype(np.uint32, copy=False)
        flat_sign = sign_in.reshape(-1)
        flat_support = support_in.reshape(-1)
        if sign_in.ndim == 1:
            k = 1
            n = sign_in.shape[0]
        else:
            k = sign_in.shape[0]
            n = int(sign_in.size // k)
        return flat_sign, flat_support, n, k

    def _build_layouts(self, device):
        bindings = []
        for binding in range(4):
            bindings.append(
                vk.VkDescriptorSetLayoutBinding(
                    binding=binding,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptorCount=1,
                    stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                    pImmutableSamplers=None,
                )
            )
        layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=len(bindings),
            pBindings=bindings,
        )
        descriptor_set_layout = vk.vkCreateDescriptorSetLayout(device, layout_info, None)
        push_range = vk.VkPushConstantRange(
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            offset=0,
            size=8,  # two uint32: n, k
        )
        pipeline_layout_info = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=[descriptor_set_layout],
            pushConstantRangeCount=1,
            pPushConstantRanges=[push_range],
        )
        pipeline_layout = vk.vkCreatePipelineLayout(device, pipeline_layout_info, None)
        return descriptor_set_layout, pipeline_layout

    def _create_shader_module(self, device, spv_path: Path):
        code_bytes = spv_path.read_bytes()
        create_info = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(code_bytes),
            pCode=code_bytes,
        )
        return vk.vkCreateShaderModule(device, create_info, None)

    def _build_hash_layout(self, device):
        bindings = [
            vk.VkDescriptorSetLayoutBinding(
                binding=0,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers=None,
            ),
            vk.VkDescriptorSetLayoutBinding(
                binding=1,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers=None,
            ),
            vk.VkDescriptorSetLayoutBinding(
                binding=2,
                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                pImmutableSamplers=None,
            ),
        ]
        layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=len(bindings),
            pBindings=bindings,
        )
        descriptor_set_layout = vk.vkCreateDescriptorSetLayout(device, layout_info, None)
        push_range = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=4)
        pipeline_layout_info = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=[descriptor_set_layout],
            pushConstantRangeCount=1,
            pPushConstantRanges=[push_range],
        )
        pipeline_layout = vk.vkCreatePipelineLayout(device, pipeline_layout_info, None)
        return descriptor_set_layout, pipeline_layout

    def _create_hash_pipeline(self, device, pipeline_layout, shader_module):
        stage_info = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            module=shader_module,
            pName="main",
        )
        pipeline_info = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,
            layout=pipeline_layout,
        )
        return vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [pipeline_info], None)[0]

    def _allocate_hash_descriptors(self, device, descriptor_set_layout):
        pool_sizes = [
            vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=3,
            )
        ]
        pool_info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            poolSizeCount=len(pool_sizes),
            pPoolSizes=pool_sizes,
            maxSets=1,
        )
        descriptor_pool = vk.vkCreateDescriptorPool(device, pool_info, None)
        alloc_info = vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=descriptor_pool,
            descriptorSetCount=1,
            pSetLayouts=[descriptor_set_layout],
        )
        descriptor_set = vk.vkAllocateDescriptorSets(device, alloc_info)[0]
        return descriptor_pool, descriptor_set

    def _bind_hash_buffers(self, device, descriptor_set, sign_buffer, support_buffer, hash_buffer):
        infos = [
            vk.VkDescriptorBufferInfo(buffer=sign_buffer, offset=0, range=vk.VK_WHOLE_SIZE),
            vk.VkDescriptorBufferInfo(buffer=support_buffer, offset=0, range=vk.VK_WHOLE_SIZE),
            vk.VkDescriptorBufferInfo(buffer=hash_buffer, offset=0, range=vk.VK_WHOLE_SIZE),
        ]
        writes = []
        for idx, info in enumerate(infos):
            writes.append(
                vk.VkWriteDescriptorSet(
                    sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=descriptor_set,
                    dstBinding=idx,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[info],
                )
            )
        vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)

    def _create_pipeline(self, device, pipeline_layout, shader_module):
        stage_info = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            module=shader_module,
            pName="main",
        )
        pipeline_info = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,
            layout=pipeline_layout,
        )
        return vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [pipeline_info], None)[0]

    def _allocate_descriptors(self, device, descriptor_set_layout):
        pool_sizes = [
            vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount=4,
            )
        ]
        pool_info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            poolSizeCount=len(pool_sizes),
            pPoolSizes=pool_sizes,
            maxSets=1,
        )
        descriptor_pool = vk.vkCreateDescriptorPool(device, pool_info, None)
        alloc_info = vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=descriptor_pool,
            descriptorSetCount=1,
            pSetLayouts=[descriptor_set_layout],
        )
        descriptor_set = vk.vkAllocateDescriptorSets(device, alloc_info)[0]
        return descriptor_pool, descriptor_set

    def _bind_buffers(self, device, descriptor_set, buffers: dict, arrays: dict):
        order = getattr(self.config, "binding_order", ("support_in", "sign_in", "support_out", "sign_out"))
        writes = []
        for binding, name in enumerate(order):
            buf = buffers[name]
            arr = arrays[name]
            buffer_info = vk.VkDescriptorBufferInfo(
                buffer=buf,
                offset=0,
                range=arr.nbytes,
            )
            writes.append(
                vk.VkWriteDescriptorSet(
                    sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=descriptor_set,
                    dstBinding=binding,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pBufferInfo=[buffer_info],
                )
            )
        vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)

    def _build_command_buffer(self, device, queue_family_index: int):
        pool_info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=queue_family_index,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        )
        command_pool = vk.vkCreateCommandPool(device, pool_info, None)
        alloc_info = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=command_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        command_buffer = vk.vkAllocateCommandBuffers(device, alloc_info)[0]
        return command_pool, command_buffer

    def _record_and_submit(
        self,
        device,
        command_buffer,
        pipeline,
        pipeline_layout,
        descriptor_set,
        queue,
        global_size: int,
        dispatch_count: int = 1,
        push_consts: Tuple[int, int] = (0, 0),
    ) -> float:
        begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        )
        vk.vkBeginCommandBuffer(command_buffer, begin_info)
        vk.vkCmdBindPipeline(command_buffer, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        vk.vkCmdBindDescriptorSets(
            command_buffer,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline_layout,
            0,
            1,
            [descriptor_set],
            0,
            None,
        )
        # push constants: n, k
        n_val, k_val = push_consts
        vk.vkCmdPushConstants(
            command_buffer,
            pipeline_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            8,
            (ctypes.c_uint * 2)(n_val, k_val),
        )
        gx = (global_size + self.config.workgroup[0] - 1) // self.config.workgroup[0]
        for _ in range(dispatch_count):
            vk.vkCmdDispatch(command_buffer, gx, self.config.workgroup[1], self.config.workgroup[2])
        vk.vkEndCommandBuffer(command_buffer)

        submit_info = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount=1,
            pCommandBuffers=[command_buffer],
        )
        fence_info = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
        fence = vk.vkCreateFence(device, fence_info, None)
        submit_start = _now_ms()
        vk.vkQueueSubmit(queue, 1, [submit_info], fence)
        vk.vkWaitForFences(device, 1, [fence], vk.VK_TRUE, 0xFFFFFFFFFFFFFFFF)
        vk.vkDestroyFence(device, fence, None)
        return _now_ms() - submit_start

    def _record_with_copies(
        self,
        *,
        device,
        command_buffer,
        pipeline,
        pipeline_layout,
        descriptor_set,
        queue,
        global_size: int,
        staging_support_in,
        staging_sign_in,
        device_support_in,
        device_sign_in,
        staging_support_out,
        staging_sign_out,
        device_support_out,
        device_sign_out,
        sign_nbytes: int,
        support_nbytes: int,
        dispatch_count: int,
        hash_only: bool,
        hash_buffer,
        hash_staging_buffer,
        hash_push_constant: int,
        hash_spv_path: Optional[Path],
        hash_handles: dict,
        push_consts: Tuple[int, int],
    ):
        begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        )
        vk.vkBeginCommandBuffer(command_buffer, begin_info)

        # Copy staging inputs -> device-local inputs
        vk.vkCmdCopyBuffer(
            command_buffer,
            staging_support_in,
            device_support_in,
            1,
            [vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=support_nbytes)],
        )
        vk.vkCmdCopyBuffer(
            command_buffer,
            staging_sign_in,
            device_sign_in,
            1,
            [vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=sign_nbytes)],
        )

        # Barrier to make transfer writes visible to shader reads
        barriers_in = [
            vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=device_support_in,
                offset=0,
                size=support_nbytes,
            ),
            vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=device_sign_in,
                offset=0,
                size=sign_nbytes,
            ),
        ]
        vk.vkCmdPipelineBarrier(
            command_buffer,
            vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            None,
            len(barriers_in),
            barriers_in,
            0,
            None,
        )

        # Dispatch
        vk.vkCmdBindPipeline(command_buffer, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        vk.vkCmdBindDescriptorSets(
            command_buffer,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline_layout,
            0,
            1,
            [descriptor_set],
            0,
            None,
        )
        n_val, k_val = push_consts
        vk.vkCmdPushConstants(
            command_buffer,
            pipeline_layout,
            vk.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            8,
            (ctypes.c_uint * 2)(n_val, k_val),
        )
        gx = (global_size + self.config.workgroup[0] - 1) // self.config.workgroup[0]
        for _ in range(dispatch_count):
            vk.vkCmdDispatch(command_buffer, gx, self.config.workgroup[1], self.config.workgroup[2])

        # Barrier to make shader writes visible to transfer
        barriers_out = [
            vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_TRANSFER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=device_support_out,
                offset=0,
                size=support_nbytes,
            ),
            vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_TRANSFER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=device_sign_out,
                offset=0,
                size=sign_nbytes,
            ),
        ]
        vk.vkCmdPipelineBarrier(
            command_buffer,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0,
            None,
            len(barriers_out),
            barriers_out,
            0,
            None,
        )

        if hash_only:
            # Zero hash buffer then run hash reduction over outputs
            vk.vkCmdFillBuffer(command_buffer, hash_buffer, 0, vk.VK_WHOLE_SIZE, 0)
            hash_barrier_in = vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=hash_buffer,
                offset=0,
                size=vk.VK_WHOLE_SIZE,
            )
            vk.vkCmdPipelineBarrier(
                command_buffer,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                None,
                1,
                [hash_barrier_in],
                0,
                None,
            )
            hash_set_layout, hash_pipeline_layout = self._build_hash_layout(device)
            hash_shader = self._create_shader_module(device, hash_spv_path)
            hash_pipeline = self._create_hash_pipeline(device, hash_pipeline_layout, hash_shader)
            hash_descriptor_pool, hash_descriptor_set = self._allocate_hash_descriptors(device, hash_set_layout)
            hash_handles.update(
                {
                    "hash_set_layout": hash_set_layout,
                    "hash_pipeline_layout": hash_pipeline_layout,
                    "hash_shader": hash_shader,
                    "hash_pipeline": hash_pipeline,
                    "hash_descriptor_pool": hash_descriptor_pool,
                }
            )
            self._bind_hash_buffers(device, hash_descriptor_set, device_sign_out, device_support_out, hash_buffer)
            vk.vkCmdBindPipeline(command_buffer, vk.VK_PIPELINE_BIND_POINT_COMPUTE, hash_pipeline)
            vk.vkCmdBindDescriptorSets(
                command_buffer,
                vk.VK_PIPELINE_BIND_POINT_COMPUTE,
                hash_pipeline_layout,
                0,
                1,
                [hash_descriptor_set],
                0,
                None,
            )
            vk.vkCmdPushConstants(
                command_buffer,
                hash_pipeline_layout,
                vk.VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                4,
                np.int32(hash_push_constant).tobytes(),
            )
            gx_hash = (global_size + 256 - 1) // 256
            vk.vkCmdDispatch(command_buffer, gx_hash, 1, 1)
            # Barrier for hash writes -> transfer
            hash_barrier_out = vk.VkBufferMemoryBarrier(
                sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_TRANSFER_READ_BIT,
                srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                buffer=hash_buffer,
                offset=0,
                size=vk.VK_WHOLE_SIZE,
            )
            vk.vkCmdPipelineBarrier(
                command_buffer,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                None,
                1,
                [hash_barrier_out],
                0,
                None,
            )
            vk.vkCmdCopyBuffer(
                command_buffer,
                hash_buffer,
                hash_staging_buffer,
                1,
                [vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=4)],
            )
        else:
            # Copy outputs back to staging
            vk.vkCmdCopyBuffer(
                command_buffer,
                device_support_out,
                staging_support_out,
                1,
                [vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=support_nbytes)],
            )
            vk.vkCmdCopyBuffer(
                command_buffer,
                device_sign_out,
                staging_sign_out,
                1,
                [vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=sign_nbytes)],
            )

        vk.vkEndCommandBuffer(command_buffer)
        submit_info = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount=1,
            pCommandBuffers=[command_buffer],
        )
        fence_info = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
        fence = vk.vkCreateFence(device, fence_info, None)
        submit_start = _now_ms()
        vk.vkQueueSubmit(queue, 1, [submit_info], fence)
        vk.vkWaitForFences(device, 1, [fence], vk.VK_TRUE, 0xFFFFFFFFFFFFFFFF)
        vk.vkDestroyFence(device, fence, None)
        return _now_ms() - submit_start


def build_vulkan_dispatcher(
    config: VulkanKernelConfig,
    dispatch_config: Optional[VulkanDispatchConfig] = None,
    *,
    shared_handles: Optional[VulkanHandles] = None,
) -> DispatchFn:
    """Factory that returns a callable dispatcher for use in VulkanBackendAdapter."""
    dispatcher = VulkanCarrierDispatcher(
        config=config,
        dispatch_config=dispatch_config,
        shared_handles=shared_handles,
    )
    return dispatcher.dispatch
