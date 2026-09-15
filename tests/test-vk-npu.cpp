// GPU in the loop: the 780M produces A, the NPU computes C straight into GPU
// memory, and the 780M consumes C. No CPU copy anywhere, and the only CPU part
// of either hand-off is waiting on a sync_file.
//
//   test-vk-npu [frames] [pci-bus]
//
// GPU -> NPU: the A job's fence is exported as a sync_file and polled before
// the NPU submit, because aie2 never waits on fences already on the BO.
// NPU -> GPU: aie2 publishes its job fence on the imported C dma-buf's
// reservation; DMA_BUF_IOCTL_EXPORT_SYNC_FILE lifts it out and Vulkan waits on
// it as an imported semaphore, so the GPU's C job starts when the NPU is done.
//
// A is written only by the GPU, never flushed from the CPU, which answers
// whether a GPU-written operand needs the CPU-side flush test-dmabuf found.
// The last frame deliberately skips the GPU -> NPU wait, to show what happens
// without it.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <linux/dma-buf.h>

#include <vulkan/vulkan.h>

#include "xdna1-driver.h"
#include "xdna1-tiling.h"
#include "xdna1-kernel.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static const uint32_t gen_a_spv[] = {
#include "gen_a.spv.inc"
};
static const uint32_t copy_c_spv[] = {
#include "copy_c.spv.inc"
};

static constexpr int CORES = 4;
static constexpr uint32_t SENTINEL = 0x7f7f7f7f;
static constexpr uint32_t D_MUL = 2654435761u;

static double us(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: VkResult %d\n", what, (int)r); exit(1); }
}

static void cpu_flush(void* view, size_t len) {
    const char* p = (const char*)view;
    _mm_mfence();
    for (size_t off = 0; off < len; off += 64) _mm_clflush(p + off);
    _mm_clflush(p + len - 1);
    _mm_mfence();
}

// Must match tests/shaders/gen_a.comp.
static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static uint8_t a_byte(uint32_t pos, uint32_t seed, uint32_t spin) {
    uint32_t h = hash32(pos ^ seed);
    for (uint32_t s = 0; s < spin; ++s) h = hash32(h);
    return (uint8_t)((h % 17u) - 8u);
}

// --- Vulkan -----------------------------------------------------------------------

// This system's loader does not export the external fd entry points, so they
// are resolved from the device's dispatch table instead.
static VkResult (*vk_get_memory_fd)(VkDevice, const VkMemoryGetFdInfoKHR*, int*);
static VkResult (*vk_get_fence_fd)(VkDevice, const VkFenceGetFdInfoKHR*, int*);
static VkResult (*vk_import_semaphore_fd)(VkDevice, const VkImportSemaphoreFdInfoKHR*);

struct Vk {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
};

static Vk vk_open(uint32_t want_bus) {
    Vk vk;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "test-vk-npu";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &vk.inst), "vkCreateInstance");

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(vk.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(vk.inst, &n, pds.data());
    for (auto pd : pds) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &pci;
        vkGetPhysicalDeviceProperties2(pd, &props);
        if (pci.pciBus == want_bus) {
            vk.pd = pd;
            printf("      Vulkan: %s, PCI bus 0x%x\n", props.properties.deviceName, pci.pciBus);
            break;
        }
    }
    if (!vk.pd) { fprintf(stderr, "no Vulkan device on PCI bus 0x%x\n", want_bus); exit(1); }
    vkGetPhysicalDeviceMemoryProperties(vk.pd, &vk.mem);

    vkGetPhysicalDeviceQueueFamilyProperties(vk.pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(vk.pd, &n, qf.data());
    vk.qfam = UINT32_MAX;
    for (uint32_t i = 0; i < n; ++i)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { vk.qfam = i; break; }
    if (vk.qfam == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); exit(1); }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = vk.qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* exts[] = {
        "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
        "VK_KHR_external_fence_fd", "VK_KHR_external_semaphore_fd",
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 4;
    dci.ppEnabledExtensionNames = exts;
    vk_check(vkCreateDevice(vk.pd, &dci, nullptr, &vk.dev), "vkCreateDevice");
    vkGetDeviceQueue(vk.dev, vk.qfam, 0, &vk.queue);
    vk_get_memory_fd = (decltype(vk_get_memory_fd))vkGetDeviceProcAddr(vk.dev, "vkGetMemoryFdKHR");
    vk_get_fence_fd = (decltype(vk_get_fence_fd))vkGetDeviceProcAddr(vk.dev, "vkGetFenceFdKHR");
    vk_import_semaphore_fd = (decltype(vk_import_semaphore_fd))vkGetDeviceProcAddr(vk.dev, "vkImportSemaphoreFdKHR");
    if (!vk_get_memory_fd || !vk_get_fence_fd || !vk_import_semaphore_fd) {
        fprintf(stderr, "external fd entry points unavailable\n");
        exit(1);
    }

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = vk.qfam;
    vk_check(vkCreateCommandPool(vk.dev, &cpi, nullptr, &vk.pool), "vkCreateCommandPool");

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    vk_check(vkCreateDescriptorPool(vk.dev, &dpi, nullptr, &vk.dpool), "vkCreateDescriptorPool");
    return vk;
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize alloc_size = 0;
    void* map = nullptr;
    int dmabuf = -1;
};

// Host-visible memory from a heap that is not DEVICE_LOCAL: GTT on this APU,
// which is what the NPU can attach without amdgpu migrating it.
static VkBuf vk_buffer(Vk& vk, VkDeviceSize size, bool exported) {
    VkBuf b;
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (exported) bi.pNext = &ebi;
    vk_check(vkCreateBuffer(vk.dev, &bi, nullptr, &b.buf), "vkCreateBuffer");

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk.dev, b.buf, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < vk.mem.memoryTypeCount; ++i) {
        const auto& t = vk.mem.memoryTypes[i];
        const bool local = vk.mem.memoryHeaps[t.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
        if ((req.memoryTypeBits & (1u << i)) && (t.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !local) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) { fprintf(stderr, "no host-visible non-local memory type\n"); exit(1); }

    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.buffer = b.buf;
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    exp.pNext = &ded;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = (req.size + 4095) & ~VkDeviceSize(4095);
    ai.memoryTypeIndex = type;
    if (exported) ai.pNext = &exp;
    vk_check(vkAllocateMemory(vk.dev, &ai, nullptr, &b.mem), "vkAllocateMemory");
    b.alloc_size = ai.allocationSize;
    vk_check(vkBindBufferMemory(vk.dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(vk.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    if (exported) {
        VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gi.memory = b.mem;
        gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        vk_check(vk_get_memory_fd(vk.dev, &gi, &b.dmabuf), "vkGetMemoryFdKHR");
    }
    return b;
}

struct Pipe {
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    uint32_t pc_size = 0;
};

static Pipe vk_pipe(Vk& vk, const uint32_t* spv, size_t spv_words, const std::vector<VkBuffer>& bufs,
                    uint32_t pc_size) {
    Pipe p;
    p.pc_size = pc_size;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv_words * 4;
    smi.pCode = spv;
    vk_check(vkCreateShaderModule(vk.dev, &smi, nullptr, &p.mod), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = (uint32_t)binds.size();
    dli.pBindings = binds.data();
    vk_check(vkCreateDescriptorSetLayout(vk.dev, &dli, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(vk.dev, &pli, nullptr, &p.layout), "vkCreatePipelineLayout");

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = p.mod;
    cpi.stage.pName = "main";
    cpi.layout = p.layout;
    vk_check(vkCreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), "vkCreateComputePipelines");

    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = vk.dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p.dsl;
    vk_check(vkAllocateDescriptorSets(vk.dev, &dai, &p.set), "vkAllocateDescriptorSets");
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); ++i) {
        infos[i] = { bufs[i], 0, VK_WHOLE_SIZE };
        writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[i].dstSet = p.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk.dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);

    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = vk.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(vk.dev, &cai, &p.cb), "vkAllocateCommandBuffers");
    return p;
}

static void vk_record(const Pipe& p, const void* pc, uint32_t groups) {
    vkResetCommandBuffer(p.cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(p.cb, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(p.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(p.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 0, nullptr);
    vkCmdPushConstants(p.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pc_size, pc);
    vkCmdDispatch(p.cb, groups, 1, 1);
    vk_check(vkEndCommandBuffer(p.cb), "vkEndCommandBuffer");
}

static void vk_submit(Vk& vk, const Pipe& p, VkFence fence, VkSemaphore wait_on = VK_NULL_HANDLE) {
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &p.cb;
    if (wait_on) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &wait_on;
        si.pWaitDstStageMask = &stage;
    }
    vk_check(vkQueueSubmit(vk.queue, 1, &si, fence), "vkQueueSubmit");
}

// --- the loop -----------------------------------------------------------------------

struct Frame {
    double gpu_a_us = 0;       // A job submit -> its sync_file readable
    double npu_us = 0;         // NPU submit -> NPU fence
    double gpu_c_after_us = 0; // NPU fence -> GPU C job fence
    double total_us = 0;       // A job submit -> GPU C job done
    long a_bad = 0, c_bad = 0, d_bad = 0, d_early = 0, c_prev = 0;
    size_t c_missing = 0;
};

int main(int argc, char** argv) {
    const int frames = argc > 1 ? atoi(argv[1]) : 10;
    const uint32_t bus = argc > 2 ? (uint32_t)strtoul(argv[2], nullptr, 0) : 0xc8;
    GemmShape s{ 4096, 1536, 64 };
    const size_t a_len = a_stream_elems(s, CORES);
    const size_t b_len = b_stream_elems(s, CORES);
    const size_t c_len = s.c_elems() * sizeof(int32_t);
    const uint32_t a_words = (uint32_t)(a_len / 4), c_words = (uint32_t)(c_len / 4);

    // Stream position -> A index, found by packing the index's three bytes.
    std::vector<uint32_t> perm(a_len, 0);
    {
        std::vector<int8_t> plane((size_t)s.M * s.K), packed(a_len);
        for (int b = 0; b < 3; ++b) {
            for (size_t i = 0; i < plane.size(); ++i) plane[i] = (int8_t)((i >> (8 * b)) & 0xff);
            pack_a(plane.data(), packed.data(), s, CORES);
            for (size_t p = 0; p < a_len; ++p) perm[p] |= (uint32_t)(uint8_t)packed[p] << (8 * b);
        }
    }

    std::vector<int8_t> B((size_t)s.K * s.N), b_full(s.b_elems());
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> dist(-8, 8);
    for (auto& x : B) x = (int8_t)dist(rng);
    pack_b(B.data(), b_full.data(), s, CORES);

    auto expected = [&](uint32_t seed, uint32_t spin, std::vector<uint8_t>& stream, std::vector<int32_t>& c) {
        stream.resize(a_len);
        std::vector<int8_t> A((size_t)s.M * s.K);
        for (size_t p = 0; p < a_len; ++p) {
            stream[p] = a_byte((uint32_t)p, seed, spin);
            A[perm[p]] = (int8_t)stream[p];
        }
        c.assign((size_t)s.M * s.N, 0);
        for (int m = 0; m < s.M; ++m)
            for (int n = 0; n < s.N; ++n) {
                int32_t acc = 0;
                for (int k = 0; k < s.K; ++k) acc += (int32_t)A[(size_t)m * s.K + k] * (int32_t)B[(size_t)k * s.N + n];
                c[(size_t)m * s.N + n] = acc;
            }
    };

    // Vulkan side.
    Vk vk = vk_open(bus);
    VkBuf va = vk_buffer(vk, a_len, true);
    VkBuf vc = vk_buffer(vk, c_len, true);
    VkBuf vd = vk_buffer(vk, c_len, false);
    Pipe gen = vk_pipe(vk, gen_a_spv, sizeof(gen_a_spv) / 4, { va.buf }, 12);
    Pipe copy = vk_pipe(vk, copy_c_spv, sizeof(copy_c_spv) / 4, { vc.buf, vd.buf }, 4);

    VkExportFenceCreateInfo efi{VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO};
    efi.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.pNext = &efi;
    VkFence gen_fence, copy_fence;
    vk_check(vkCreateFence(vk.dev, &fi, nullptr, &gen_fence), "vkCreateFence");
    fi.pNext = nullptr;
    vk_check(vkCreateFence(vk.dev, &fi, nullptr, &copy_fence), "vkCreateFence");
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore npu_done;
    vk_check(vkCreateSemaphore(vk.dev, &semi, nullptr, &npu_done), "vkCreateSemaphore");

    // NPU side: A and C are the Vulkan allocations, B stays in the heap.
    Xdna1Driver drv;
    if (!drv.init("/dev/accel/accel0", 1)) return 1;
    KernelBlob blob;
    if (!synthesise_kernel(s.M, s.K, s.N, blob, CORES, s.nt())) return 1;
    if (!drv.load_pdi(blob.pdi.data(), blob.pdi.size())) return 1;
    auto bo_b = drv.alloc_bo(b_len, BoType::Dev);
    if (!bo_b) return 1;
    std::memcpy(bo_b->host_ptr, b_full.data(), b_len);
    bo_b->sync_to_device();
    auto npu_a = drv.import_dmabuf(va.dmabuf, va.alloc_size);
    auto npu_c = drv.import_dmabuf(vc.dmabuf, vc.alloc_size);
    if (!npu_a || !npu_c) return 1;
    if (!drv.setup_gemm_pipeline(0, blob.insts.data(), blob.insts.size(), *npu_a, *bo_b, *npu_c)) return 1;
    printf("      A %.2f MB and C %.2f MB allocated by Vulkan, imported into amdxdna\n", a_len / 1e6, c_len / 1e6);

    // GPU C job on its own, to separate the hand-off from the job's run time.
    {
        const uint32_t pc = c_words;
        vk_record(copy, &pc, (c_words + 255) / 256);
        double t = 0;
        for (int i = 0; i < 5; ++i) {
            vkResetFences(vk.dev, 1, &copy_fence);
            const auto t0 = clk::now();
            vk_submit(vk, copy, copy_fence);
            vkWaitForFences(vk.dev, 1, &copy_fence, VK_TRUE, UINT64_MAX);
            t += us(t0, clk::now()) / 5;
        }
        printf("      GPU C job alone: %.0f us\n", t);
    }

    std::vector<uint8_t> stream, prev_stream;
    std::vector<int32_t> ref, prev_ref, got((size_t)s.M * s.N);

    auto run_frame = [&](uint32_t seed, uint32_t spin, bool wait_gpu) {
        Frame f;
        prev_ref = ref;
        expected(seed, spin, stream, ref);

        // C sentinel, written by the CPU, so flushed (see test-dmabuf).
        std::fill_n((uint32_t*)vc.map, c_words, SENTINEL);
        cpu_flush(vc.map, c_len);

        const uint32_t gen_pc[3] = { seed, spin, a_words };
        vk_record(gen, gen_pc, (a_words + 255) / 256);
        vkResetFences(vk.dev, 1, &gen_fence);
        const auto t0 = clk::now();
        vk_submit(vk, gen, gen_fence);
        VkFenceGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR};
        gfi.fence = gen_fence;
        gfi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        int gen_fd = -1;
        vk_check(vk_get_fence_fd(vk.dev, &gfi, &gen_fd), "vkGetFenceFdKHR");
        auto wait_fd = [](int fd) {
            if (fd < 0) return;  // -1 means already signalled
            pollfd p{fd, POLLIN, 0};
            while (poll(&p, 1, -1) < 0) {}
        };
        clk::time_point t1 = t0;
        if (wait_gpu) {
            wait_fd(gen_fd);
            t1 = clk::now();
            f.gpu_a_us = us(t0, t1);
        }

        // GPU -> NPU.
        uint64_t seq = 0;
        if (!drv.submit_gemm_async(0, *npu_a, *bo_b, *npu_c, &seq)) exit(1);
        const auto t2 = clk::now();
        std::atomic<bool> npu_ok{false};
        clk::time_point t_npu;
        std::thread waiter([&] { npu_ok = drv.wait_gemm_seq(seq, 60000); t_npu = clk::now(); });

        // NPU -> GPU: the NPU job's fence, lifted off the C dma-buf.
        dma_buf_export_sync_file es{};
        es.flags = DMA_BUF_SYNC_READ;
        if (ioctl(vc.dmabuf, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &es) != 0) { perror("EXPORT_SYNC_FILE"); exit(1); }
        VkImportSemaphoreFdInfoKHR isi{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        isi.semaphore = npu_done;
        isi.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        isi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        isi.fd = es.fd;
        vk_check(vk_import_semaphore_fd(vk.dev, &isi), "vkImportSemaphoreFdKHR");
        const uint32_t copy_pc = c_words;
        vk_record(copy, &copy_pc, (c_words + 255) / 256);
        vkResetFences(vk.dev, 1, &copy_fence);
        vk_submit(vk, copy, copy_fence, npu_done);
        vkWaitForFences(vk.dev, 1, &copy_fence, VK_TRUE, UINT64_MAX);
        const auto t4 = clk::now();
        waiter.join();
        if (!npu_ok || !drv.command_completed(0)) { fprintf(stderr, "NPU dispatch failed\n"); exit(1); }
        f.npu_us = us(t2, t_npu);
        f.gpu_c_after_us = us(t_npu, t4);
        f.total_us = us(t0, t4);
        if (!wait_gpu) wait_fd(gen_fd);
        if (gen_fd >= 0) ::close(gen_fd);

        // What the GPU read (D) is judged against C as it stood when the GPU
        // finished; C is then allowed to complete before judging the NPU.
        std::vector<uint32_t> c_at_gpu((uint32_t*)vc.map, (uint32_t*)vc.map + c_words);
        for (uint32_t i = 0; i < c_words; ++i) {
            const uint32_t d = ((const uint32_t*)vd.map)[i];
            f.d_early += d == SENTINEL * D_MUL + i;
        }
        const auto tc = clk::now();
        do {
            f.c_missing = std::count((uint32_t*)vc.map, (uint32_t*)vc.map + c_words, SENTINEL);
        } while (f.c_missing && us(tc, clk::now()) < 500e3);
        for (uint32_t i = 0; i < c_words; ++i)
            f.d_bad += ((const uint32_t*)vd.map)[i] != ((const uint32_t*)vc.map)[i] * D_MUL + i;
        f.a_bad = (long)(a_len - std::inner_product(stream.begin(), stream.end(), (const uint8_t*)va.map, 0L,
                                                    std::plus<long>(), [](uint8_t x, uint8_t y) { return x == y ? 1L : 0L; }));
        unpack_c((const int32_t*)vc.map, got.data(), s, CORES);
        for (size_t i = 0; i < ref.size(); ++i) {
            f.c_bad += got[i] != ref[i];
            f.c_prev += !prev_ref.empty() && got[i] != ref[i] && got[i] == prev_ref[i];
        }
        return f;
    };

    printf("      frame   GPU A job   NPU     NPU fence -> GPU C done   total    A/C/D errors   GPU read early\n");
    Frame sum;
    long failures = 0;
    for (int i = 0; i < frames; ++i) {
        const Frame f = run_frame(1000 + i, 0, true);
        printf("      %5d   %6.0f us  %5.0f us  %8.0f us               %6.0f us  %ld/%ld/%ld        %ld%s\n", i,
               f.gpu_a_us, f.npu_us, f.gpu_c_after_us, f.total_us, f.a_bad, f.c_bad, f.d_bad, f.d_early,
               f.c_missing ? "  (C incomplete)" : "");
        failures += f.a_bad || f.c_bad || f.d_bad || f.d_early || f.c_missing;
        if (i > 0) {  // the first frame pays pipeline warm-up
            sum.gpu_a_us += f.gpu_a_us; sum.npu_us += f.npu_us;
            sum.gpu_c_after_us += f.gpu_c_after_us; sum.total_us += f.total_us;
        }
    }
    if (frames > 1) {
        const double n = frames - 1;
        printf("%s  %d frames, mean after warm-up: GPU A %.0f us, NPU %.0f us, NPU -> GPU C done %.0f us, "
               "total %.0f us\n", failures ? "FAIL" : "PASS", frames, sum.gpu_a_us / n, sum.npu_us / n,
               sum.gpu_c_after_us / n, sum.total_us / n);
    }

    // Point 6: skip the GPU -> NPU wait with a deliberately slow A job.
    {
        const Frame slow = run_frame(5000, 64, true);
        printf("      slow A job (spin 64): GPU A %.0f us, errors %ld/%ld/%ld\n", slow.gpu_a_us, slow.a_bad,
               slow.c_bad, slow.d_bad);
        const Frame nowait = run_frame(6000, 64, false);
        printf("%s  no GPU -> NPU wait: %ld of %zu C values wrong, %ld of them equal to the previous frame's; "
               "A itself %s once the GPU finished\n", nowait.c_bad ? "SHOWN" : "NOT SHOWN", nowait.c_bad,
               ref.size(), nowait.c_prev, nowait.a_bad ? "wrong" : "correct");
    }

    npu_a.reset(); npu_c.reset();
    vkDeviceWaitIdle(vk.dev);
    return failures ? 1 : 0;
}
