// Ground truth for porting the FSR4 v07 INT8 model: runs model passes 1-12
// on the GPU exactly as Q2RTX does and snapshots the scratch buffer after each.
//
//   fsr4-gpu-reference <shader-dir> <out-dir> [preset] [seed] [pci-bus]
//
// <shader-dir> holds the compiled model: fsr4_model_v07_i8_<preset>_1080_pass<N>.spv
// and fsr4_model_v07_i8_<preset>_initializers.bin (e.g. Q2RTX's baseq2/fsr4_shaders).
// Nothing from the model is embedded here; it is read at run time.
//
// Passes 1-12 are pure INT8 and touch only two buffers, which is what makes
// them the part to move to the NPU: binding 3 is the activation scratch buffer
// and binding 1 the initializer (weight) buffer. Pass 1 reads a 960x540x16
// int8 tensor at scratch offset 0 -- written by the float pre-pass in a real
// frame, filled from <seed> here -- and the passes chain through fixed offsets.
//
// Writes scratch_input.bin (the scratch buffer before pass 1),
// scratch_after_pass<N>.bin, and timing.txt. The scratch layout is 1080p output.
//
// With XDNA1 support built in, a sixth and seventh argument hand the model to
// the NPU part way through:
//
//   fsr4-gpu-reference <shader-dir> <out-dir> <preset> <seed> <pci-bus> <designs> [first-npu-pass]
//
// The GPU runs passes 1..K-1 and the NPU (kernel/gen_fsr4.py designs, run by
// src/xdna1-fsr4.h) runs K..12 in place on the GPU's own scratch buffer,
// which is cached host-visible GPU memory. Snapshots are then
// scratch_after_pass<N>.bin from whichever device ran the pass.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#ifdef FSR4_WITH_XDNA1
#include "xdna1-fsr4.h"
#endif

using clk = std::chrono::steady_clock;

static constexpr uint32_t SCRATCH_BYTES_1080 = 20880256u;  // ffxFsr4GetDot4ScratchSize(1920, 1080)
// Every tensor scales with the output area, so 4K's layout is 1080p's at 4x.

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: VkResult %d\n", what, (int)r); exit(1); }
}

static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    std::vector<char> v((size_t)f.tellg());
    f.seekg(0);
    f.read(v.data(), (std::streamsize)v.size());
    return v;
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    VkDeviceSize size = 0;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <shader-dir> <out-dir> [preset] [seed] [pci-bus]\n", argv[0]);
        return 2;
    }
    const std::string sdir = argv[1], odir = argv[2];
    const std::string preset = argc > 3 ? argv[3] : "quality";
    const unsigned seed = argc > 4 ? (unsigned)strtoul(argv[4], nullptr, 0) : 1;
    const uint32_t bus = argc > 5 ? (uint32_t)strtoul(argv[5], nullptr, 0) : 0xc8;
    const std::string model = "fsr4_model_v07_i8_" + preset;
    // FSR4_RES=2160 selects the 4K output layout (default 1080)
    const int res = getenv("FSR4_RES") ? atoi(getenv("FSR4_RES")) : 1080;
    if (res != 1080 && res != 2160) { fprintf(stderr, "FSR4_RES must be 1080 or 2160\n"); return 2; }
    const uint32_t scale = res / 1080;  // 1 or 2
    const size_t scratch_bytes = (size_t)SCRATCH_BYTES_1080 * scale * scale;
    const std::string npu_designs = argc > 6 ? argv[6] : "";
    const int first_npu = npu_designs.empty() ? 13 : (argc > 7 ? atoi(argv[7]) : 1);
#ifdef FSR4_WITH_XDNA1
    ggml_xdna1::Fsr4Npu npu;
    if (first_npu <= 12 && !npu.init(npu_designs, first_npu, 12)) return 1;
#else
    if (first_npu <= 12) { fprintf(stderr, "built without XDNA1 support\n"); return 2; }
#endif

    // --- device with the features the generated shaders declare -------------------------
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto p : pds) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &pci;
        vkGetPhysicalDeviceProperties2(p, &props);
        if (pci.pciBus == bus) { pd = p; printf("GPU: %s\n", props.properties.deviceName); }
    }
    if (!pd) { fprintf(stderr, "no Vulkan device on PCI bus 0x%x\n", bus); return 1; }

    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qf.data());
    uint32_t qfam = 0;
    while (qfam < n && !(qf[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qfam;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderInt8 = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    f12.pNext = &f13;
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats.features.shaderInt16 = VK_TRUE;
    feats.pNext = &f12;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feats;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    check(vkCreateDevice(pd, &dci, nullptr, &dev), "vkCreateDevice");
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkPhysicalDeviceMemoryProperties memp;
    vkGetPhysicalDeviceMemoryProperties(pd, &memp);

    // GPU memory the host can also read quickly: on the 780M a cached host-visible
    // (GTT) type. Its device-local host-visible types map write-combined and read
    // back ~30x slower, which the NPU hand-off would pay on every pass.
    auto make_buf = [&](VkDeviceSize size) {
        Buf b;
        b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(dev, &bi, nullptr, &b.buf), "vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        uint32_t type = UINT32_MAX;
        const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (VkMemoryPropertyFlags want : { cached, (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT })
            for (uint32_t i = 0; i < memp.memoryTypeCount && type == UINT32_MAX; ++i)
                if ((req.memoryTypeBits & (1u << i)) && (memp.memoryTypes[i].propertyFlags & want) == want) type = i;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        check(vkAllocateMemory(dev, &ai, nullptr, &b.mem), "vkAllocateMemory");
        check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        return b;
    };

    const auto init = slurp(sdir + "/" + model + "_initializers.bin");
    Buf scratch = make_buf(scratch_bytes);
    Buf initb = make_buf((init.size() + 3) & ~size_t(3));
    std::memcpy(initb.map, init.data(), init.size());
    std::memset(scratch.map, 0, scratch.size);

    // Pass 1's input: 960x540x16 int8 at offset 0, NHWC. Smooth structure plus
    // noise, and some saturated values, so both ordinary and clamping paths run.
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 18.0f);
    int8_t* in = (int8_t*)scratch.map;
    const int in_w = 960 * (int)scale, in_h = 540 * (int)scale;
    for (int y = 0; y < in_h; ++y)
        for (int x = 0; x < in_w; ++x)
            for (int c = 0; c < 16; ++c) {
                float v = 60.0f * std::sin(0.013f * x * (1 + c % 3) + 0.021f * y * (1 + c % 5) + c) + noise(rng);
                if (((x * 7 + y * 13 + c) % 997) == 0) v = (c & 1) ? 400.0f : -400.0f;
                in[((size_t)y * in_w + x) * 16 + c] = (int8_t)std::max(-128.0f, std::min(127.0f, std::round(v)));
            }
    std::ofstream(odir + "/scratch_input.bin", std::ios::binary).write((const char*)scratch.map, scratch.size);

    // --- pipelines: one layout (initializer at 1, scratch at 3) for every pass -----------
    VkDescriptorSetLayoutBinding binds[2] = {
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    };
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 2;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl;
    check(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout;
    check(vkCreatePipelineLayout(dev, &pli, nullptr, &layout), "vkCreatePipelineLayout");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dpool;
    check(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(dev, &dai, &set), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo bi_init{ initb.buf, 0, VK_WHOLE_SIZE }, bi_scr{ scratch.buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet w[2] = { { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }, { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET } };
    w[0].dstSet = set; w[0].dstBinding = 1; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &bi_init;
    w[1].dstSet = set; w[1].dstBinding = 3; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &bi_scr;
    vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qfam;
    VkCommandPool pool;
    check(vkCreateCommandPool(dev, &cpi, nullptr, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    check(vkAllocateCommandBuffers(dev, &cai, &cb), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    check(vkCreateFence(dev, &fci, nullptr, &fence), "vkCreateFence");

    // Dispatch sizes from the v07 DOT4 schedule at 1920x1080 output
    // (extern/ffx-vulkan/src/ffx_vk_fsr4_v07_schedule.c in Q2RTX).
    auto div_up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
    const uint32_t e0w = 960 * scale, e0h = 540 * scale, e1w = 480 * scale, e1h = 270 * scale,
                   e2w = 240 * scale, e2h = 135 * scale;
    const uint32_t groups[13][2] = {
        { 0, 0 },
        { div_up(e0w, 64), e0h }, { div_up(e0w, 64), e0h },
        { div_up(e1w, 64), e1h }, { div_up(e1w, 64), e1h }, { div_up(e1w, 64), e1h },
        { div_up(e2w, 64), e2h }, { div_up(e2w, 64), e2h }, { div_up(e2w, 64), e2h },
        { div_up(e2w, 8), div_up(e2h, 8) },
        { div_up(e1w, 64), e1h }, { div_up(e1w, 64), e1h },
        { div_up(e0w, 64), e0h },
    };

    std::ofstream timing(odir + "/timing.txt");
    for (int p = 1; p <= 12; ++p) {
        if (p >= first_npu) {
#ifdef FSR4_WITH_XDNA1
            // the GPU queue is idle here: every earlier submit waited on its fence
            ggml_xdna1::Fsr4Npu::Timing t;
            const auto t0 = clk::now();
            if (!npu.run_pass(p, (uint8_t*)scratch.map, &t)) return 1;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            timing << "pass" << p << " " << ms << " ms (npu)\n";
            printf("pass%-2d NPU  %.2f ms (pack %.2f, run %.2f, unpack %.2f)\n", p, ms, t.pack_us / 1e3,
                   t.npu_us / 1e3, t.unpack_us / 1e3);
            std::ofstream(odir + "/scratch_after_pass" + std::to_string(p) + ".bin", std::ios::binary)
                .write((const char*)scratch.map, scratch.size);
#endif
            continue;
        }
        const std::string name = model + "_" + std::to_string(res) + "_pass" + std::to_string(p);
        const auto spv = slurp(sdir + "/" + name + ".spv");
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = spv.size();
        smi.pCode = (const uint32_t*)spv.data();
        VkShaderModule mod;
        check(vkCreateShaderModule(dev, &smi, nullptr, &mod), "vkCreateShaderModule");
        const std::string entry = "fsr4_model_v07_i8_pass" + std::to_string(p);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = entry.c_str();
        cpci.layout = layout;
        VkPipeline pipe;
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe), "vkCreateComputePipelines");

        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cb, &cbi), "vkBeginCommandBuffer");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(cb, groups[p][0], groups[p][1], 1);
        check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        const auto t0 = clk::now();
        check(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
        check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        timing << "pass" << p << " " << ms << " ms\n";
        printf("pass%-2d dispatch %ux%u  %.2f ms\n", p, groups[p][0], groups[p][1], ms);
        std::ofstream(odir + "/scratch_after_pass" + std::to_string(p) + ".bin", std::ios::binary)
            .write((const char*)scratch.map, scratch.size);
        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
    }
    vkDeviceWaitIdle(dev);
    return 0;
}
