// Minimal pybind11 bridge to DTolm/VkFFT (Vulkan backend).
// Exposes VkFFTPlan that records a single FFT/iFFT into a fresh command buffer,
// submits it to the provided queue, and waits via a fence.
//
// Build with `setup_vkfft_vulkan.py`. Expects VkFFT headers available
// (clone https://github.com/DTolm/VkFFT and point include path there).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef VKFFT_BACKEND
#define VKFFT_BACKEND 0  // Vulkan
#endif
#include "vkFFT/vkFFT.h"

namespace py = pybind11;

static uint64_t as_u64(py::handle h) {
    if (py::isinstance<py::int_>(h)) return h.cast<uint64_t>();
    if (py::hasattr(h, "handle")) return py::getattr(h, "handle").cast<uint64_t>();
    if (py::hasattr(h, "value")) return py::getattr(h, "value").cast<uint64_t>();
    throw std::runtime_error("Expected an int-like Vulkan handle (or object with .handle/.value)");
}

static void vkfft_check(VkFFTResult r, const char* what) {
    if (r != VKFFT_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: VkFFTResult=" + std::to_string((int)r));
    }
}

struct PyVkFFTPlan {
    VkPhysicalDevice physical_device{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool command_pool{};
    VkFence fence{};

    VkBuffer buffer{};
    VkBuffer scratch_buffer{};
    uint64_t buffer_size{};
    uint64_t scratch_size{};
    uint32_t queue_family_index{};

    int inverse_flag{-1};  // -1 = forward, 1 = inverse (VkFFT convention)
    VkFFTApplication app{};
    VkFFTConfiguration cfg{};
    VkFFTLaunchParams launch{};
    bool inited{false};
    bool uncertain_retirement{false};
    VkCommandBuffer plain_cmd{}, timed_cmd{};
    VkQueryPool query_pool{};
    uint32_t valid_bits{};
    double timestamp_period{};

    PyVkFFTPlan(uint64_t physical_device_h,
                uint64_t device_h,
                uint64_t queue_h,
                uint64_t command_pool_h,
                uint32_t queue_family_index_in,
                uint64_t buffer_size_bytes,
                uint64_t scratch_size_bytes,
                const std::vector<uint64_t>& dims,
                uint64_t buffer_h,
                uint64_t scratch_h,
                bool inverse, bool double_precision) {
        physical_device = reinterpret_cast<VkPhysicalDevice>(physical_device_h);
        device = reinterpret_cast<VkDevice>(device_h);
        queue = reinterpret_cast<VkQueue>(queue_h);
        command_pool = reinterpret_cast<VkCommandPool>(command_pool_h);
        queue_family_index = queue_family_index_in;

        buffer = reinterpret_cast<VkBuffer>(buffer_h);
        scratch_buffer = reinterpret_cast<VkBuffer>(scratch_h);
        buffer_size = buffer_size_bytes;
        scratch_size = scratch_size_bytes;
        inverse_flag = inverse ? 1 : -1;

        std::memset(&app, 0, sizeof(app));
        std::memset(&cfg, 0, sizeof(cfg));
        std::memset(&launch, 0, sizeof(launch));

        cfg.physicalDevice = &physical_device;
        cfg.device = &device;
        cfg.queue = &queue;
        cfg.commandPool = &command_pool;
        cfg.fence = &fence;
        if (dims.empty() || dims.size()>3) throw std::runtime_error("unsupported FFT dimension count");
        uint64_t bytes=double_precision?16:8;
        for (uint64_t n : dims) {
            if (n==0 || bytes>std::numeric_limits<uint64_t>::max()/n) throw std::runtime_error("invalid FFT shape");
            bytes*=n;
        }
        if (bytes!=buffer_size_bytes) throw std::runtime_error("FFT precision/shape buffer mismatch");
        if (double_precision) {
            VkPhysicalDeviceFeatures features{};
            vkGetPhysicalDeviceFeatures(physical_device,&features);
            if (!features.shaderFloat64) throw std::runtime_error("shaderFloat64 unsupported");
        }
        cfg.doublePrecision = double_precision ? 1 : 0;
        cfg.FFTdim = static_cast<uint64_t>(dims.size());
        // NumPy C-order: fastest-changing dimension first for VkFFT.
        for (size_t i = 0; i < dims.size(); i++) cfg.size[i] = dims[dims.size()-1-i];

        cfg.buffer = &buffer;
        cfg.bufferSize = &buffer_size;
        if (scratch_h != 0) cfg.tempBuffer = &scratch_buffer;
        if (scratch_h != 0) cfg.tempBufferSize = &scratch_size;
        // Build a bidirectional plan to avoid ONLY_FORWARD/ONLY_INVERSE errors.
        cfg.makeForwardPlanOnly = 0;
        cfg.makeInversePlanOnly = 0;
        // Normalize inverse transform so fft2 -> ifft2 returns the original array.
        cfg.normalize = 1;

        // Create fence for VkFFT internal use.
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
            throw std::runtime_error("vkCreateFence failed");
        }

        vkfft_check(initializeVkFFT(&app, cfg), "initializeVkFFT");
        inited = true;
    }

    ~PyVkFFTPlan() {
        if (uncertain_retirement) return; // retain until device recovery; no unsafe free
        if (plain_cmd) vkFreeCommandBuffers(device, command_pool, 1, &plain_cmd);
        if (timed_cmd) vkFreeCommandBuffers(device, command_pool, 1, &timed_cmd);
        if (query_pool) vkDestroyQueryPool(device, query_pool, nullptr);
        if (inited) {
            deleteVkFFT(&app);
            inited = false;
        }
        if (fence) {
            vkDestroyFence(device, fence, nullptr);
            fence = VK_NULL_HANDLE;
        }
    }

    void record(bool timed) {
        if (uncertain_retirement) throw std::runtime_error("VkFFT plan poisoned");
        VkCommandBuffer& cmd = timed ? timed_cmd : plain_cmd;
        if (cmd) return;
        if (timed) {
            uint32_t count=0;
            vkGetPhysicalDeviceQueueFamilyProperties(physical_device,&count,nullptr);
            std::vector<VkQueueFamilyProperties> qprops(count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical_device,&count,qprops.data());
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physical_device,&props);
            valid_bits=queue_family_index<count?qprops[queue_family_index].timestampValidBits:0;
            timestamp_period=props.limits.timestampPeriod;
            if (!valid_bits || valid_bits>64 || !(timestamp_period>0) || !std::isfinite(timestamp_period))
                throw std::runtime_error("queue timestamp unsupported");
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType=VK_QUERY_TYPE_TIMESTAMP; qp.queryCount=2;
            if (vkCreateQueryPool(device,&qp,nullptr,&query_pool)!=VK_SUCCESS)
                throw std::runtime_error("vkCreateQueryPool failed");
        }
        try {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool=command_pool; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=1;
            if (vkAllocateCommandBuffers(device,&ai,&cmd)!=VK_SUCCESS)
                throw std::runtime_error("vkAllocateCommandBuffers failed");
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            // Reuse only after a successful fence; not ONE_TIME_SUBMIT.
            if (vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS)
                throw std::runtime_error("vkBeginCommandBuffer failed");
            if (timed) {
                vkCmdResetQueryPool(cmd,query_pool,0,2);
                vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,query_pool,0);
            }
            launch.commandBuffer=&cmd;
            vkfft_check(VkFFTAppend(&app,inverse_flag,&launch),"VkFFTAppend");
            if (timed) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,query_pool,1);
            if (vkEndCommandBuffer(cmd)!=VK_SUCCESS) throw std::runtime_error("vkEndCommandBuffer failed");
        } catch (...) {
            if (cmd) vkFreeCommandBuffers(device,command_pool,1,&cmd);
            cmd=VK_NULL_HANDLE;
            if (timed && query_pool) {vkDestroyQueryPool(device,query_pool,nullptr);query_pool=VK_NULL_HANDLE;}
            throw;
        }
    }

    double submit(bool timed) {
        record(timed);
        VkCommandBuffer cmd=timed?timed_cmd:plain_cmd;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&cmd;
        // A failed reset is itself an uncertain device-generation event.
        uncertain_retirement=true;
        if (vkResetFences(device,1,&fence)!=VK_SUCCESS) throw std::runtime_error("vkResetFences failed");
        auto start=std::chrono::steady_clock::now();
        if (vkQueueSubmit(queue,1,&si,fence)!=VK_SUCCESS) throw std::runtime_error("VkFFT submit uncertain");
        if (vkWaitForFences(device,1,&fence,VK_TRUE,90000000000ULL)!=VK_SUCCESS)
            throw std::runtime_error("VkFFT fence did not retire");
        uncertain_retirement=false;
        return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
    }

    void exec() {submit(false);}

    double exec_timed() {
        double wall_ns=submit(true);
        uint64_t ts[2]={};
        if (vkGetQueryPoolResults(device,query_pool,0,2,sizeof(ts),ts,sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT)!=VK_SUCCESS)
            throw std::runtime_error("VkFFT timestamp unavailable after fence");
        if (wall_ns>=std::ldexp(timestamp_period,valid_bits))
            throw std::runtime_error("ambiguous VkFFT timestamp wrap");
        uint64_t mask=valid_bits==64?~uint64_t(0):(uint64_t(1)<<valid_bits)-1;
        return double((ts[1]-ts[0])&mask)*timestamp_period/1e6;
    }

};

PYBIND11_MODULE(vkfft_vulkan_py, m) {
    m.attr("strict_contract_version") = 4;
    py::class_<PyVkFFTPlan>(m, "VkFFTPlan")
        .def(py::init([](py::object physical_device,
                         py::object device,
                         py::object queue,
                         py::object command_pool,
                         uint32_t queue_family_index,
                         uint64_t buffer_size_bytes,
                         uint64_t scratch_size_bytes,
                         std::vector<uint64_t> dims,
                         py::object buffer,
                         py::object scratch_buffer,
                         bool inverse, bool double_precision) {
            return new PyVkFFTPlan(
                as_u64(physical_device),
                as_u64(device),
                as_u64(queue),
                as_u64(command_pool),
                queue_family_index,
                buffer_size_bytes,
                scratch_size_bytes,
                dims,
                as_u64(buffer),
                scratch_buffer.is_none() ? 0ULL : as_u64(scratch_buffer),
                inverse, double_precision);
        }),
        py::arg("physical_device"),
        py::arg("device"),
        py::arg("queue"),
        py::arg("command_pool"),
        py::arg("queue_family_index"),
        py::arg("buffer_size_bytes"),
        py::arg("scratch_size_bytes") = 0,
        py::arg("dims"),
        py::arg("buffer"),
        py::arg("scratch_buffer") = py::none(),
        py::arg("inverse") = false,
        py::arg("double_precision") = false)
        .def("exec", &PyVkFFTPlan::exec)
        .def("exec_timed", &PyVkFFTPlan::exec_timed);
}
