// The upscaler end to end on the APU: the 780M cuts each LR frame into the
// NPU's windows directly in exported buffers, four NPU contexts run the
// network, and the 780M stitches the result and reconstructs the 2x frame.
// The CPU copies nothing; it only waits on sync_files and fences.
//
//   test-vk-upscaler <design-dir> <net-dir> [frames] [pci-bus]
//
// Frames alternate between the test frame and its mirror (different network
// outputs), and each is checked: the stitched map bit-exactly against
// upscaler_export.py's reference, the 2x frame against a CPU reconstruction.
//
// Two loops are timed. Sequential: pack, NPU, unpack, one frame at a time.
// Pipelined: the GPU packs frame N+1 while the NPU runs frame N, and unpacks
// N while the NPU runs N+1, using two sets of NPU buffers -- one frame of
// latency for the throughput.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <poll.h>
#include <unistd.h>

#include <vulkan/vulkan.h>

#include "xdna1-conv.h"
#include "xdna1-driver.h"

using namespace ggml_xdna1;
using clk = std::chrono::steady_clock;

static const uint32_t up_pack_spv[] = {
#include "up_pack.spv.inc"
};
static const uint32_t up_unpack_spv[] = {
#include "up_unpack.spv.inc"
};
static const uint32_t up_shuffle_spv[] = {
#include "up_shuffle.spv.inc"
};

static constexpr int WIN = 32, HALO = 4, NCTX = 4;  // the shaders assume 8 in and 16 out channels

static double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: VkResult %d\n", what, (int)r); exit(1); }
}
static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<uint8_t> v((size_t)f.tellg());
    f.seekg(0);
    f.read((char*)v.data(), v.size());
    return v;
}
static std::string text(const std::string& p) {
    const auto v = slurp(p);
    return std::string(v.begin(), v.end());
}
static long json_int(const std::string& t, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    size_t at = t.find(k);
    if (at == std::string::npos) { fprintf(stderr, "json lacks %s\n", key); exit(1); }
    return strtol(t.c_str() + at + k.size(), nullptr, 10);
}

// --- Vulkan ------------------------------------------------------------------------

static VkResult (*vk_get_memory_fd)(VkDevice, const VkMemoryGetFdInfoKHR*, int*);
static VkResult (*vk_get_fence_fd)(VkDevice, const VkFenceGetFdInfoKHR*, int*);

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
    app.pApplicationName = "test-vk-upscaler";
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
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = vk.qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* exts[] = { "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", "VK_KHR_external_fence_fd" };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = exts;
    vk_check(vkCreateDevice(vk.pd, &dci, nullptr, &vk.dev), "vkCreateDevice");
    vkGetDeviceQueue(vk.dev, vk.qfam, 0, &vk.queue);
    vk_get_memory_fd = (decltype(vk_get_memory_fd))vkGetDeviceProcAddr(vk.dev, "vkGetMemoryFdKHR");
    vk_get_fence_fd = (decltype(vk_get_fence_fd))vkGetDeviceProcAddr(vk.dev, "vkGetFenceFdKHR");
    if (!vk_get_memory_fd || !vk_get_fence_fd) { fprintf(stderr, "external fd entry points unavailable\n"); exit(1); }
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = vk.qfam;
    vk_check(vkCreateCommandPool(vk.dev, &cpi, nullptr, &vk.pool), "vkCreateCommandPool");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 24;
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

// Host-visible, non-device-local (GTT) memory; see tests/test-vk-npu.cpp.
static VkBuf vk_buffer(Vk& vk, VkDeviceSize size, bool exported) {
    VkBuf b;
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = (size + 3) & ~VkDeviceSize(3);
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
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t pc_size = 0;
};

static Pipe vk_pipe(Vk& vk, const uint32_t* spv, size_t words, uint32_t nbind, uint32_t pc_size) {
    Pipe p;
    p.pc_size = pc_size;
    VkShaderModule mod;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = words * 4;
    smi.pCode = spv;
    vk_check(vkCreateShaderModule(vk.dev, &smi, nullptr, &mod), "vkCreateShaderModule");
    std::vector<VkDescriptorSetLayoutBinding> binds(nbind);
    for (uint32_t i = 0; i < nbind; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = nbind;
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
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = p.layout;
    vk_check(vkCreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), "vkCreateComputePipelines");
    return p;
}

static VkDescriptorSet vk_set(Vk& vk, const Pipe& p, const std::vector<VkBuffer>& bufs) {
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = vk.dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p.dsl;
    vk_check(vkAllocateDescriptorSets(vk.dev, &dai, &set), "vkAllocateDescriptorSets");
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); ++i) {
        infos[i] = { bufs[i], 0, VK_WHOLE_SIZE };
        writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk.dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    return set;
}

struct Dispatch {
    const Pipe* p;
    VkDescriptorSet set;
    std::vector<uint8_t> pc;
    uint32_t gx, gy, gz;
};

static void vk_record(VkCommandBuffer cb, const std::vector<Dispatch>& ds) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    for (const auto& d : ds) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.p->pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.p->layout, 0, 1, &d.set, 0, nullptr);
        vkCmdPushConstants(cb, d.p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, d.p->pc_size, d.pc.data());
        vkCmdDispatch(cb, d.gx, d.gy, d.gz);
    }
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
}

static std::vector<uint8_t> pcs(std::initializer_list<uint32_t> v) {
    std::vector<uint8_t> out(v.size() * 4);
    std::memcpy(out.data(), v.begin(), out.size());
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <design-dir> <net-dir> [frames] [pci-bus]\n", argv[0]);
        return 2;
    }
    const std::string ddir = argv[1], ndir = argv[2];
    const int frames = argc > 3 ? atoi(argv[3]) : 60;
    const uint32_t bus = argc > 4 ? (uint32_t)strtoul(argv[4], nullptr, 0) : 0xc8;

    ConvDesign design;
    std::string err;
    if (!ConvDesign::load(ddir, design, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    if (design.width != WIN || design.in_channels != 8 || design.out_channels != 16) {
        fprintf(stderr, "the shaders need a %d-px design with 8 input and 16 output channels\n", WIN);
        return 2;
    }
    const std::string nj = text(ndir + "/net.json");
    const int H = design.height, per_ctx = design.windows;
    const uint32_t q_const = (uint32_t)json_int(nj, "q_in_const");
    const size_t at = nj.rfind("\"s_out\":");  // the output layer's, the last one
    const float s_out = (float)strtod(nj.c_str() + at + 8, nullptr);
    size_t fat = nj.find('[', nj.find("\"frame\":"));
    char* end = nullptr;
    const int W = (int)strtol(nj.c_str() + fat + 1, &end, 10);
    if ((int)strtol(end + 1, nullptr, 10) != H) { fprintf(stderr, "frame height differs from the design\n"); return 2; }
    // NPU contexts first; their buffers are the Vulkan allocations imported below.
    ConvRunner runner;
    if (!runner.init(design, NCTX, W, H, HALO, 2, false)) return 2;
    const std::vector<ConvWindow>& wins = runner.windows();
    const std::vector<uint8_t> rgb[2] = { slurp(ndir + "/frame_rgb.bin"), slurp(ndir + "/frame_rgb2.bin") };
    const std::vector<uint8_t> ref[2] = { slurp(ndir + "/frame_ref.bin"), slurp(ndir + "/frame_ref2.bin") };
    const size_t in_bytes = design.in_bytes, out_bytes = design.out_bytes;
    printf("      %dx%d -> %dx%d, %zu windows, %d per context x %d contexts\n", W, H, 2 * W, 2 * H, wins.size(),
           per_ctx, NCTX);

    // --- GPU buffers ------------------------------------------------------------------
    Vk vk = vk_open(bus);
    VkBuf lr = vk_buffer(vk, 2 * (size_t)W * H * 4, false);
    for (int f = 0; f < 2; ++f)
        for (size_t i = 0; i < (size_t)W * H; ++i)
            ((uint32_t*)lr.map)[f * (size_t)W * H + i] = rgb[f][i * 3] | rgb[f][i * 3 + 1] << 8 | rgb[f][i * 3 + 2] << 16;
    VkBuf plan = vk_buffer(vk, wins.size() * 12, false);
    for (size_t i = 0; i < wins.size(); ++i) {
        ((uint32_t*)plan.map)[i * 3] = wins[i].start;
        ((uint32_t*)plan.map)[i * 3 + 1] = wins[i].lo;
        ((uint32_t*)plan.map)[i * 3 + 2] = wins[i].hi;
    }
    VkBuf map = vk_buffer(vk, (size_t)design.out_channels * H * W * 4, false);
    VkBuf hr = vk_buffer(vk, (size_t)3 * 2 * H * 2 * W * 4, false);
    VkBuf npu_in[2][NCTX], npu_out[2][NCTX];
    for (int s = 0; s < 2; ++s)
        for (int c = 0; c < NCTX; ++c) {
            npu_in[s][c] = vk_buffer(vk, in_bytes, true);
            npu_out[s][c] = vk_buffer(vk, out_bytes, true);
        }

    Pipe pack = vk_pipe(vk, up_pack_spv, sizeof(up_pack_spv) / 4, 3, 28);
    Pipe unpack = vk_pipe(vk, up_unpack_spv, sizeof(up_unpack_spv) / 4, 3, 20);
    Pipe shuffle = vk_pipe(vk, up_shuffle_spv, sizeof(up_shuffle_spv) / 4, 3, 16);
    VkDescriptorSet pack_set[2][NCTX], unpack_set[2][NCTX];
    for (int s = 0; s < 2; ++s)
        for (int c = 0; c < NCTX; ++c) {
            pack_set[s][c] = vk_set(vk, pack, { lr.buf, plan.buf, npu_in[s][c].buf });
            unpack_set[s][c] = vk_set(vk, unpack, { npu_out[s][c].buf, plan.buf, map.buf });
        }
    VkDescriptorSet shuffle_set = vk_set(vk, shuffle, { lr.buf, map.buf, hr.buf });

    VkCommandBuffer cb_pack, cb_unpack;
    {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = vk.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(vk.dev, &cai, &cb_pack), "vkAllocateCommandBuffers");
        vk_check(vkAllocateCommandBuffers(vk.dev, &cai, &cb_unpack), "vkAllocateCommandBuffers");
    }
    VkExportFenceCreateInfo efi{VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO};
    efi.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.pNext = &efi;
    VkFence pack_fence, unpack_fence;
    vk_check(vkCreateFence(vk.dev, &fi, nullptr, &pack_fence), "vkCreateFence");
    fi.pNext = nullptr;
    vk_check(vkCreateFence(vk.dev, &fi, nullptr, &unpack_fence), "vkCreateFence");

    // --- NPU: both buffer sets of every context are the Vulkan allocations -----------
    for (int set = 0; set < 2; ++set)
        for (int c = 0; c < NCTX; ++c)
            if (!runner.use_imported(set, c, npu_in[set][c].dmabuf, npu_in[set][c].alloc_size,
                                     npu_out[set][c].dmabuf, npu_out[set][c].alloc_size))
                return 1;

    // --- stages ---------------------------------------------------------------------
    const uint32_t gy = (H + 15) / 16;
    int pack_fd = -1;
    auto submit_pack = [&](int n) {  // buffer set n % 2, content n % 2
        std::vector<Dispatch> ds;
        for (int c = 0; c < NCTX; ++c)
            ds.push_back({ &pack, pack_set[n % 2][c],
                           pcs({ (uint32_t)W, (uint32_t)H, (uint32_t)per_ctx, (uint32_t)c, (uint32_t)wins.size(),
                                 q_const, (uint32_t)(n % 2) }), 1, gy, (uint32_t)per_ctx });
        vk_record(cb_pack, ds);
        vkResetFences(vk.dev, 1, &pack_fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_pack;
        vk_check(vkQueueSubmit(vk.queue, 1, &si, pack_fence), "vkQueueSubmit");
        VkFenceGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR};
        gfi.fence = pack_fence;
        gfi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        vk_check(vk_get_fence_fd(vk.dev, &gfi, &pack_fd), "vkGetFenceFdKHR");
    };
    auto wait_pack = [&] {  // the GPU -> NPU hand-off: poll the pack job's sync_file
        if (pack_fd >= 0) {
            pollfd p{pack_fd, POLLIN, 0};
            while (poll(&p, 1, -1) < 0) {}
            ::close(pack_fd);
            pack_fd = -1;
        }
    };
    auto submit_npu = [&](int n) {
        if (!runner.submit(n % 2)) exit(1);
    };
    auto wait_npu = [&](int n) {
        if (!runner.wait(n % 2)) { fprintf(stderr, "NPU dispatch failed\n"); exit(1); }
    };
    auto submit_unpack = [&](int n) {
        std::vector<Dispatch> ds;
        for (int c = 0; c < NCTX; ++c)
            ds.push_back({ &unpack, unpack_set[n % 2][c],
                           pcs({ (uint32_t)W, (uint32_t)H, (uint32_t)per_ctx, (uint32_t)c, (uint32_t)wins.size() }),
                           1, gy, (uint32_t)per_ctx });
        std::vector<uint8_t> spc = pcs({ (uint32_t)W, (uint32_t)H, (uint32_t)(n % 2) });
        spc.resize(16);
        std::memcpy(spc.data() + 12, &s_out, 4);
        ds.push_back({ &shuffle, shuffle_set, spc, (uint32_t)(2 * W + 15) / 16, (uint32_t)(2 * H + 15) / 16, 1 });
        vk_record(cb_unpack, ds);
        vkResetFences(vk.dev, 1, &unpack_fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_unpack;
        vk_check(vkQueueSubmit(vk.queue, 1, &si, unpack_fence), "vkQueueSubmit");
    };
    auto wait_unpack = [&] { vkWaitForFences(vk.dev, 1, &unpack_fence, VK_TRUE, UINT64_MAX); };

    // --- checks -----------------------------------------------------------------------
    std::vector<float> want((size_t)3 * 2 * H * 2 * W);
    auto reconstruct = [&](int f) {  // must match tests/shaders/up_shuffle.comp
        auto lrc = [&](int x, int y, int c) {
            x = std::clamp(x, 0, W - 1);
            y = std::clamp(y, 0, H - 1);
            return rgb[f][((size_t)y * W + x) * 3 + c] / 255.0f;
        };
        for (int Y = 0; Y < 2 * H; ++Y)
            for (int X = 0; X < 2 * W; ++X) {
                const float u = (X + 0.5f) * 0.5f - 0.5f, v = (Y + 0.5f) * 0.5f - 0.5f;
                const int x0 = (int)std::floor(u), y0 = (int)std::floor(v);
                const float fx = u - x0, fy = v - y0;
                const int x = X / 2, y = Y / 2, a = Y % 2, b = X % 2;
                for (int c = 0; c < 3; ++c) {
                    const float top = lrc(x0, y0, c) + (lrc(x0 + 1, y0, c) - lrc(x0, y0, c)) * fx;
                    const float bot = lrc(x0, y0 + 1, c) + (lrc(x0 + 1, y0 + 1, c) - lrc(x0, y0 + 1, c)) * fx;
                    const float res = ((float)ref[f][(((size_t)c * 4 + a * 2 + b) * H + y) * W + x] - 128.0f) * s_out;
                    want[((size_t)Y * 2 * W + X) * 3 + c] = top + (bot - top) * fy + res;
                }
            }
    };
    long failures = 0;
    auto verify = [&](int n, const char* tag) {
        const int f = n % 2;
        long bad = 0;
        const uint32_t* m = (const uint32_t*)map.map;
        for (size_t i = 0; i < ref[f].size(); ++i) bad += m[i] != ref[f][i];
        reconstruct(f);
        double worst = 0;
        const float* h = (const float*)hr.map;
        for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, (double)std::fabs(h[i] - want[i]));
        const bool ok = !bad && worst < 1e-4;
        printf("%s  %s frame %d (%s): map %ld/%zu values off the reference, 2x frame max |error| %.2g\n",
               ok ? "PASS" : "FAIL", tag, n, f ? "mirror" : "original", bad, ref[f].size(), worst);
        failures += !ok;
    };

    // --- sequential -----------------------------------------------------------------
    for (int n = 0; n < 2; ++n) {
        submit_pack(n); wait_pack(); submit_npu(n); wait_npu(n); submit_unpack(n); wait_unpack();
        verify(n, "sequential");
    }
    const auto s0 = clk::now();
    for (int n = 0; n < frames; ++n) {
        submit_pack(n); wait_pack(); submit_npu(n); wait_npu(n); submit_unpack(n); wait_unpack();
    }
    const double seq_ms = ms(s0, clk::now()) / frames;

    // --- pipelined --------------------------------------------------------------------
    // Steady state per iteration: NPU(n) overlaps GPU pack(n+1); GPU unpack(n)
    // overlaps NPU(n+1). Frames 0-3 are checked, which also covers both buffer
    // sets and both contents.
    std::vector<clk::time_point> t_start(frames + 1), t_done(frames);
    auto pipelined = [&](int count, bool check) {
        t_start[0] = clk::now();
        submit_pack(0); wait_pack(); submit_npu(0);
        for (int n = 0; n < count; ++n) {
            if (n + 1 < count) { t_start[n + 1] = clk::now(); submit_pack(n + 1); }
            wait_npu(n);
            submit_unpack(n);
            if (n + 1 < count) { wait_pack(); submit_npu(n + 1); }
            wait_unpack();
            t_done[n] = clk::now();
            if (check) verify(n, "pipelined ");
        }
    };
    pipelined(4, true);
    const auto p0 = clk::now();
    pipelined(frames, false);
    const double pipe_ms = ms(p0, clk::now()) / frames;
    double latency = 0;
    for (int n = 0; n < frames; ++n) latency += ms(t_start[n], t_done[n]) / frames;

    printf("%s  %dx%d -> %dx%d over %d frames: sequential %.1f ms/frame (%.1f fps); pipelined %.1f ms/frame "
           "(%.1f fps), latency %.1f ms\n", failures ? "FAIL" : "PASS", W, H, 2 * W, 2 * H, frames, seq_ms,
           1e3 / seq_ms, pipe_ms, 1e3 / pipe_ms, latency);
    vkDeviceWaitIdle(vk.dev);
    return failures ? 1 : 0;
}
