#include "xdna1-driver.h"

#include <iostream>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/drm.h>
#include <x86intrin.h>

namespace ggml_xdna1 {

namespace {

#define AMDXDNA_INVALID_CMD_HANDLE      (~0UL)
#define AMDXDNA_INVALID_ADDR            (~0UL)
#define AMDXDNA_INVALID_CTX_HANDLE      0
#define AMDXDNA_INVALID_BO_HANDLE       0
#define AMDXDNA_INVALID_FENCE_HANDLE    0

#define ERT_CMD_STATE_NEW               1
#define ERT_CMD_STATE_COMPLETED         4
#define ERT_START_NPU                   20

enum amdxdna_drm_ioctl_id {
    DRM_AMDXDNA_CREATE_HWCTX = 0,
    DRM_AMDXDNA_DESTROY_HWCTX,
    DRM_AMDXDNA_CONFIG_HWCTX,
    DRM_AMDXDNA_CREATE_BO,
    DRM_AMDXDNA_GET_BO_INFO,
    DRM_AMDXDNA_SYNC_BO,
    DRM_AMDXDNA_EXEC_CMD,
    DRM_AMDXDNA_GET_INFO,
    DRM_AMDXDNA_SET_STATE,
    DRM_AMDXDNA_WAIT_CMD,
    DRM_AMDXDNA_GET_ARRAY,
};

enum amdxdna_drm_config_hwctx_param {
    DRM_AMDXDNA_HWCTX_CONFIG_CU = 0,
};

struct amdxdna_qos_info {
    uint32_t gops;
    uint32_t fps;
    uint32_t dma_bandwidth;
    uint32_t latency;
    uint32_t frame_exec_time;
    uint32_t priority;
};

struct amdxdna_drm_create_hwctx {
    uint64_t ext;
    uint64_t ext_flags;
    uint64_t qos_p;
    uint32_t umq_bo;
    uint32_t log_buf_bo;
    uint32_t max_opc;
    uint32_t num_tiles;
    uint32_t mem_size;
    uint32_t umq_doorbell;
    uint32_t handle;
    uint32_t syncobj_handle;
};

struct amdxdna_drm_destroy_hwctx {
    uint32_t handle;
    uint32_t pad;
};

struct amdxdna_cu_config {
    uint32_t cu_bo;
    uint8_t  cu_func;
    uint8_t  pad[3];
};

struct amdxdna_hwctx_param_config_cu {
    uint16_t num_cus;
    uint16_t pad[3];
    struct amdxdna_cu_config cu_configs[1];
};

struct amdxdna_drm_config_hwctx {
    uint32_t handle;
    uint32_t param_type;
    uint64_t param_val;
    uint32_t param_val_size;
    uint32_t pad;
};

struct amdxdna_drm_create_bo {
    uint64_t flags;
    uint64_t vaddr;
    uint64_t size;
    uint32_t type;
    uint32_t handle;
};

struct amdxdna_drm_get_bo_info {
    uint64_t ext;
    uint64_t ext_flags;
    uint32_t handle;
    uint32_t pad;
    uint64_t map_offset;
    uint64_t vaddr;
    uint64_t xdna_addr;
};

struct amdxdna_drm_sync_bo {
    uint32_t handle;
    uint32_t direction;
    uint64_t offset;
    uint64_t size;
};

struct amdxdna_drm_exec_cmd {
    uint64_t ext;
    uint64_t ext_flags;
    uint32_t hwctx;
    uint32_t type;
    uint64_t cmd_handles;
    uint64_t args;
    uint32_t cmd_count;
    uint32_t arg_count;
    uint64_t seq;
};

#define DRM_IOCTL_AMDXDNA_CREATE_HWCTX DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_HWCTX, struct amdxdna_drm_create_hwctx)
#define DRM_IOCTL_AMDXDNA_DESTROY_HWCTX DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_DESTROY_HWCTX, struct amdxdna_drm_destroy_hwctx)
#define DRM_IOCTL_AMDXDNA_CONFIG_HWCTX DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CONFIG_HWCTX, struct amdxdna_drm_config_hwctx)
#define DRM_IOCTL_AMDXDNA_CREATE_BO    DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO, struct amdxdna_drm_create_bo)
#define DRM_IOCTL_AMDXDNA_GET_BO_INFO  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO, struct amdxdna_drm_get_bo_info)
#define DRM_IOCTL_AMDXDNA_SYNC_BO      DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_SYNC_BO, struct amdxdna_drm_sync_bo)
#define DRM_IOCTL_AMDXDNA_EXEC_CMD     DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_EXEC_CMD, struct amdxdna_drm_exec_cmd)

inline void clflush_range(const void* base, size_t len) {
    const char* cur = static_cast<const char*>(base);
    uintptr_t lastline = (reinterpret_cast<uintptr_t>(cur + len - 1)) | (64 - 1);
    _mm_mfence();
    while (cur <= reinterpret_cast<const char*>(lastline)) {
        _mm_clflush(cur);
        cur += 64;
    }
    _mm_mfence();
}

} // anonymous namespace

// The manual clflush duplicates the cache maintenance SYNC_BO already performs,
// and skipping it is worth about 10%. It was opt-in while the only evidence was
// a handful of clean benchmark runs; it is now the default because the whole of
// llama.cpp's conformance suite passes without it (1245/1245, MUL_MAT and
// MUL_MAT_ID, every quantisation type). Set XDNA1_CLFLUSH=1 to put it back --
// the failure mode if this is ever wrong on some other part is silent wrong
// answers, not a crash, so the escape hatch stays.
static bool want_clflush() {
    static const bool want = getenv("XDNA1_CLFLUSH") != nullptr;
    return want;
}

void BufferObject::sync_to_device(size_t sz) {
    // SYNC_BO refuses an imported BO, but pages the CPU wrote still have to be
    // flushed before the NPU reads them -- without it dispatches stall part-way
    // through their output while still reporting success -- so flush through
    // the mapping instead.
    if (imported) {
        if (host_ptr) clflush_range(host_ptr, sz ? sz : size);
        return;
    }
    if (want_clflush() && (type == BoType::Dev || type == BoType::DevHeap)) {
        clflush_range(host_ptr, sz ? sz : size);
    }
    amdxdna_drm_sync_bo sbo = {};
    sbo.handle = handle;
    sbo.direction = 0; // TO_DEVICE
    sbo.offset = 0;
    sbo.size = sz ? sz : size;
    ioctl(fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &sbo);
}

void BufferObject::sync_from_device(size_t sz) {
    if (imported) return;
    if (want_clflush() && (type == BoType::Dev || type == BoType::DevHeap)) {
        clflush_range(host_ptr, sz ? sz : size);
    }
    amdxdna_drm_sync_bo sbo = {};
    sbo.handle = handle;
    sbo.direction = 1; // FROM_DEVICE
    sbo.offset = 0;
    sbo.size = sz ? sz : size;
    ioctl(fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &sbo);
}

void BufferObject::free() {
    if (type != BoType::Dev && host_ptr && host_ptr != MAP_FAILED) {
        munmap(host_ptr, size);
        host_ptr = nullptr;
    }
    if (handle && fd >= 0) {
        drm_gem_close cl = { handle, 0 };
        ioctl(fd, DRM_IOCTL_GEM_CLOSE, &cl);
        handle = 0;
    }
}

Xdna1Driver::Xdna1Driver() {}

Xdna1Driver::~Xdna1Driver() {
    close();
}

bool Xdna1Driver::init(const std::string& dev_node, int num_cols) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_initialized) return true;

    if (const char* mb = getenv("XDNA1_HEAP_MB")) {
        const long v = atol(mb);
        if (v > 0) m_heap_size = (size_t)v * 1024 * 1024;
    }

    m_fd = open(dev_node.c_str(), O_RDWR);
    if (m_fd < 0) {
        std::cerr << "[ggml-xdna] Failed to open " << dev_node << ": " << strerror(errno) << std::endl;
        return false;
    }

    // 1. Allocate 64MB DEV_HEAP
    amdxdna_drm_create_bo heap_bo = {};
    heap_bo.size = m_heap_size;
    heap_bo.type = static_cast<uint32_t>(BoType::DevHeap);
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &heap_bo) != 0) {
        std::cerr << "[ggml-xdna] Failed to allocate DEV_HEAP: " << strerror(errno) << std::endl;
        ::close(m_fd);
        m_fd = -1;
        return false;
    }
    m_heap_bo_handle = heap_bo.handle;

    amdxdna_drm_get_bo_info gbo = {};
    gbo.handle = m_heap_bo_handle;
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) != 0) {
        std::cerr << "[ggml-xdna] Failed to get DEV_HEAP bo info: " << strerror(errno) << std::endl;
        close();
        return false;
    }

    // 64MB aligned mmap
    size_t align = 64 * 1024 * 1024;
    m_anon_size = m_heap_size + align;
    m_anon_ptr = mmap(NULL, m_anon_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uintptr_t raw_val = reinterpret_cast<uintptr_t>(m_anon_ptr);
    uintptr_t aligned_val = (raw_val + align - 1) & ~(align - 1);
    void* aligned_addr = reinterpret_cast<void*>(aligned_val);

    if (aligned_val > raw_val) munmap(m_anon_ptr, aligned_val - raw_val);
    size_t suffix_sz = (raw_val + m_heap_size + align) - (aligned_val + m_heap_size);
    if (suffix_sz > 0) munmap(reinterpret_cast<void*>(aligned_val + m_heap_size), suffix_sz);

    m_heap_ptr = mmap(aligned_addr, m_heap_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED | MAP_LOCKED, m_fd, gbo.map_offset);
    if (m_heap_ptr == MAP_FAILED) {
        std::cerr << "[ggml-xdna] Failed to mmap DEV_HEAP: " << strerror(errno) << std::endl;
        close();
        return false;
    }

    // 2. Create Hardware Context (1 column = 4 tiles)
    amdxdna_qos_info qos = {};
    qos.priority = 0x200; // Normal priority

    amdxdna_drm_create_hwctx ctx = {};
    ctx.qos_p = reinterpret_cast<uintptr_t>(&qos);
    ctx.num_tiles = 4 * num_cols;
    ctx.max_opc = getenv("XDNA1_MAX_OPC") ? atoi(getenv("XDNA1_MAX_OPC")) : 0;
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &ctx) != 0) {
        std::cerr << "[ggml-xdna] CREATE_HWCTX failed: " << strerror(errno) << std::endl;
        close();
        return false;
    }
    m_hwctx_handle = ctx.handle;
    m_syncobj_handle = ctx.syncobj_handle;
    m_initialized = true;

    return true;
}


void Xdna1Driver::close() {
    for (int i = 0; i < 4; ++i) {
        if (m_exec_bo[i]) m_exec_bo[i]->free();
        if (m_inst_bo[i]) m_inst_bo[i]->free();
    }
    if (m_pdi_bo) m_pdi_bo->free();



    if (m_hwctx_handle && m_fd >= 0) {
        amdxdna_drm_destroy_hwctx dctx = { m_hwctx_handle, 0 };
        ioctl(m_fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &dctx);
        m_hwctx_handle = 0;
    }
    if (m_heap_ptr && m_heap_ptr != MAP_FAILED) {
        munmap(m_heap_ptr, m_heap_size);
        m_heap_ptr = nullptr;
    }
    if (m_heap_bo_handle && m_fd >= 0) {
        drm_gem_close cl = { m_heap_bo_handle, 0 };
        ioctl(m_fd, DRM_IOCTL_GEM_CLOSE, &cl);
        m_heap_bo_handle = 0;
    }
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
    }
    m_initialized = false;
}

std::unique_ptr<BufferObject> Xdna1Driver::alloc_bo(size_t size, BoType type) {
    if (!m_initialized && type != BoType::DevHeap) return nullptr;

    auto bo = std::make_unique<BufferObject>();
    bo->fd = m_fd;
    bo->size = size;
    bo->type = type;

    amdxdna_drm_create_bo cbo = {};
    cbo.size = size;
    cbo.type = static_cast<uint32_t>(type);
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo) != 0) {
        std::cerr << "[ggml-xdna] CREATE_BO (size=" << size << ") failed: " << strerror(errno) << std::endl;
        return nullptr;
    }
    bo->handle = cbo.handle;

    amdxdna_drm_get_bo_info gbo = {};
    gbo.handle = bo->handle;
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) != 0) {
        std::cerr << "[ggml-xdna] GET_BO_INFO failed: " << strerror(errno) << std::endl;
        bo->free();
        return nullptr;
    }
    bo->xdna_addr = gbo.xdna_addr;

    if (type == BoType::Dev) {
        bo->host_ptr = reinterpret_cast<void*>(gbo.vaddr);
    } else {
        bo->host_ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, gbo.map_offset);
        if (bo->host_ptr == MAP_FAILED) {
            std::cerr << "[ggml-xdna] mmap failed: " << strerror(errno) << std::endl;
            bo->free();
            return nullptr;
        }
    }

    return bo;
}

std::unique_ptr<BufferObject> Xdna1Driver::import_dmabuf(int dmabuf_fd, size_t size) {
    if (!m_initialized || dmabuf_fd < 0) return nullptr;

    // struct amdxdna_drm_va_tbl with no VA entries: the import form.
    struct { int32_t dmabuf_fd; uint32_t num_entries; } va_tbl = { dmabuf_fd, 0 };

    auto bo = std::make_unique<BufferObject>();
    bo->fd = m_fd;
    bo->size = size;
    bo->type = BoType::Share;
    bo->imported = true;

    amdxdna_drm_create_bo cbo = {};
    cbo.vaddr = reinterpret_cast<uintptr_t>(&va_tbl);
    cbo.size = size;
    cbo.type = static_cast<uint32_t>(BoType::Share);
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo) != 0) {
        std::cerr << "[ggml-xdna1] CREATE_BO (dmabuf import) failed: " << strerror(errno) << std::endl;
        return nullptr;
    }
    bo->handle = cbo.handle;

    amdxdna_drm_get_bo_info gbo = {};
    gbo.handle = bo->handle;
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) != 0) {
        std::cerr << "[ggml-xdna1] GET_BO_INFO failed: " << strerror(errno) << std::endl;
        bo->free();
        return nullptr;
    }

    bo->host_ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, gbo.map_offset);
    if (bo->host_ptr == MAP_FAILED) {
        std::cerr << "[ggml-xdna1] mmap of imported BO failed: " << strerror(errno) << std::endl;
        bo->host_ptr = nullptr;
        bo->free();
        return nullptr;
    }

    // The device address is only known once the BO is mapped in PASID mode.
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) == 0) bo->xdna_addr = gbo.xdna_addr;
    return bo;
}

bool Xdna1Driver::remap(BufferObject& bo) {
    if (!m_initialized || !bo.host_ptr || bo.type == BoType::Dev) return false;

    amdxdna_drm_get_bo_info gbo = {};
    gbo.handle = bo.handle;
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) != 0) {
        std::cerr << "[ggml-xdna1] GET_BO_INFO failed: " << strerror(errno) << std::endl;
        return false;
    }
    munmap(bo.host_ptr, bo.size);
    bo.host_ptr = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, gbo.map_offset);
    if (bo.host_ptr == MAP_FAILED) {
        std::cerr << "[ggml-xdna1] remap failed: " << strerror(errno) << std::endl;
        bo.host_ptr = nullptr;
        return false;
    }
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gbo) == 0) bo.xdna_addr = gbo.xdna_addr;
    return true;
}

bool Xdna1Driver::load_pdi(const uint8_t* pdi_data, size_t pdi_size) {
    if (!m_initialized) return false;

    m_pdi_bo = alloc_bo(pdi_size, BoType::Dev);
    if (!m_pdi_bo) return false;

    std::memcpy(m_pdi_bo->host_ptr, pdi_data, pdi_size);
    m_pdi_bo->sync_to_device();

    amdxdna_hwctx_param_config_cu cu_cfg = {};
    cu_cfg.num_cus = 1;
    cu_cfg.cu_configs[0].cu_bo = m_pdi_bo->handle;
    cu_cfg.cu_configs[0].cu_func = 0; // functional

    amdxdna_drm_config_hwctx cfg = {};
    cfg.handle = m_hwctx_handle;
    cfg.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    cfg.param_val = reinterpret_cast<uintptr_t>(&cu_cfg);
    cfg.param_val_size = sizeof(cu_cfg);

    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &cfg) != 0) {
        std::cerr << "[ggml-xdna] CONFIG_HWCTX (PDI load) failed: " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}

size_t Xdna1Driver::load_kernels(const std::vector<std::pair<const uint8_t*, size_t>>& pdis) {
    if (!m_initialized || pdis.empty()) return 0;

    // Rebuild the hardware context: its CU list cannot be replaced in place.
    if (m_hwctx_handle) {
        for (int i = 0; i < 4; ++i) { m_exec_bo[i].reset(); m_inst_bo[i].reset(); }
        amdxdna_drm_destroy_hwctx dctx = { m_hwctx_handle, 0 };
        ioctl(m_fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &dctx);
        m_hwctx_handle = 0;

        amdxdna_qos_info qos = {};
        qos.priority = 0x200;
        amdxdna_drm_create_hwctx ctx = {};
        ctx.qos_p = reinterpret_cast<uintptr_t>(&qos);
        ctx.num_tiles = 4;
        if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &ctx) != 0) {
            std::cerr << "[ggml-xdna1] CREATE_HWCTX (rebuild) failed: "
                      << strerror(errno) << std::endl;
            return 0;
        }
        m_hwctx_handle = ctx.handle;
        m_syncobj_handle = ctx.syncobj_handle;
    }

    m_pdi_bos.clear();
    for (const auto& p : pdis) {
        auto bo = alloc_bo(p.second, BoType::Dev);
        if (!bo) return 0;
        std::memcpy(bo->host_ptr, p.first, p.second);
        bo->sync_to_device();
        m_pdi_bos.push_back(std::move(bo));
    }

    const size_t n = m_pdi_bos.size();
    std::vector<uint8_t> blob(sizeof(uint16_t) * 4 + n * sizeof(amdxdna_cu_config), 0);
    auto* cfg = reinterpret_cast<amdxdna_hwctx_param_config_cu*>(blob.data());
    cfg->num_cus = static_cast<uint16_t>(n);
    for (size_t i = 0; i < n; ++i) {
        cfg->cu_configs[i].cu_bo   = m_pdi_bos[i]->handle;
        cfg->cu_configs[i].cu_func = 0;
    }

    amdxdna_drm_config_hwctx hc = {};
    hc.handle = m_hwctx_handle;
    hc.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    hc.param_val = reinterpret_cast<uintptr_t>(blob.data());
    hc.param_val_size = static_cast<uint32_t>(blob.size());
    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &hc) != 0) {
        std::cerr << "[ggml-xdna1] CONFIG_HWCTX with " << n << " CUs failed: "
                  << strerror(errno) << std::endl;
        return 0;
    }
    return n;
}

bool Xdna1Driver::load_pdi_from_file(const std::string& pdi_path) {
    std::ifstream file(pdi_path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "[ggml-xdna] Failed to open PDI file: " << pdi_path << std::endl;
        return false;
    }
    size_t sz = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(sz);
    file.read(reinterpret_cast<char*>(data.data()), sz);
    return load_pdi(data.data(), sz);
}

void Xdna1Driver::patch_insts(uint8_t* inst_buf, size_t inst_size, const std::vector<uint64_t>& addrs) {
    uint32_t* u32 = reinterpret_cast<uint32_t*>(inst_buf);
    uint32_t num_ops = u32[2];
    size_t offset = 16;
    constexpr uint64_t ddr_aie_addr_offset = 0x80000000ULL;

    for (uint32_t i = 0; i < num_ops && offset < inst_size; ++i) {
        uint32_t* op_ptr = reinterpret_cast<uint32_t*>(inst_buf + offset);
        uint32_t opc = op_ptr[0];

        if (opc == 0x81) { // DDR_PATCH
            uint32_t size = op_ptr[1];
            uint32_t regaddr = op_ptr[6];
            uint32_t argidx = op_ptr[8];
            uint32_t argplus = op_ptr[10];

            if (argidx < addrs.size()) {
                uint64_t patch_val = addrs[argidx] + argplus;
                size_t scan_off = 16;
                for (uint32_t s = 0; s < i; ++s) {
                    uint32_t* prev_op = reinterpret_cast<uint32_t*>(inst_buf + scan_off);
                    if (prev_op[0] == 1) { // BLOCKWRITE
                        uint32_t bw_addr = prev_op[2];
                        uint32_t bw_size = prev_op[3];
                        uint32_t words = (bw_size - 16) / 4;
                        if (regaddr >= bw_addr && regaddr < bw_addr + words * 4) {
                            uint32_t w_idx = (regaddr - bw_addr) / 4;
                            uint32_t* bd_data_ptr = &prev_op[4 + w_idx - 1]; // bd_data_ptr[1] is regaddr
                            uint64_t base_address = ((static_cast<uint64_t>(bd_data_ptr[2]) & 0xFFFF) << 32) |
                                                    static_cast<uint64_t>(bd_data_ptr[1]);
                            base_address = base_address + patch_val + ddr_aie_addr_offset;
                            bd_data_ptr[1] = static_cast<uint32_t>(base_address & 0xFFFFFFFC);
                            bd_data_ptr[2] = (bd_data_ptr[2] & 0xFFFF0000) | (static_cast<uint32_t>(base_address >> 32) & 0xFFFF);
                        }
                    }
                    scan_off += prev_op[0] == 1 ? prev_op[3] : (prev_op[0] == 3 ? prev_op[6] : (prev_op[0] == 0 ? prev_op[5] : prev_op[1]));
                }
            }
            offset += size;
        } else if (opc == 1) {
            offset += op_ptr[3];
        } else if (opc == 3) {
            offset += op_ptr[6];
        } else if (opc == 0) {
            offset += op_ptr[5];
        } else {
            offset += op_ptr[1];
        }
    }
}

bool Xdna1Driver::setup_pipeline(
    int buf_idx,
    const uint8_t* inst_template,
    size_t inst_size,
    const std::vector<const BufferObject*>& args,
    int cu_index
) {

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_initialized || buf_idx < 0 || buf_idx >= 4 || args.empty()) return false;


    // 1. Allocate / Prepare Instruction BO
    if (!m_inst_bo[buf_idx] || m_inst_bo[buf_idx]->size < inst_size) {
        m_inst_bo[buf_idx] = alloc_bo(inst_size, BoType::Dev);
        if (!m_inst_bo[buf_idx]) return false;
    }

    std::memcpy(m_inst_bo[buf_idx]->host_ptr, inst_template, inst_size);
    std::vector<uint64_t> buf_addrs;
    for (const BufferObject* bo : args) buf_addrs.push_back(reinterpret_cast<uint64_t>(bo->host_ptr));
    patch_insts(reinterpret_cast<uint8_t*>(m_inst_bo[buf_idx]->host_ptr), inst_size, buf_addrs);
    m_inst_bo[buf_idx]->sync_to_device(inst_size);

    // 2. Allocate / Prepare Exec BO
    if (!m_exec_bo[buf_idx]) {
        m_exec_bo[buf_idx] = alloc_bo(4096, BoType::Cmd);
        if (!m_exec_bo[buf_idx]) return false;
    }

    uint32_t* pkt = reinterpret_cast<uint32_t*>(m_exec_bo[buf_idx]->host_ptr);
    std::memset(pkt, 0, m_exec_bo[buf_idx]->size);

    // opcode (2 words), then an (address, size) pair of 64-bit values per argument
    uint32_t num_arg_words = 2 + 4 * (uint32_t)args.size();
    uint32_t payload_words = 1 + 4 + num_arg_words;
    if ((payload_words + 1) * 4 > m_exec_bo[buf_idx]->size) return false;
    uint32_t header = (ERT_CMD_STATE_NEW & 0xF) |
                      (0 << 10) |
                      (payload_words << 12) |
                      (ERT_START_NPU << 23);
    pkt[0] = header;
    pkt[1] = 1u << cu_index; // cu_mask selects which registered kernel runs

    uint64_t inst_dev_addr = m_inst_bo[buf_idx]->xdna_addr;
    std::memcpy(&pkt[2], &inst_dev_addr, sizeof(uint64_t));
    pkt[4] = inst_size;
    pkt[5] = 0; // prop_count

    uint64_t op = 3;
    std::memcpy(&pkt[6], &op, sizeof(uint64_t));

    for (size_t i = 0; i < args.size(); ++i) {
        uint64_t addr = reinterpret_cast<uint64_t>(args[i]->host_ptr);
        uint64_t sz = args[i]->size;
        std::memcpy(&pkt[8 + 4 * i], &addr, sizeof(uint64_t));
        std::memcpy(&pkt[10 + 4 * i], &sz, sizeof(uint64_t));
    }

    m_exec_bo[buf_idx]->sync_to_device();
    return true;
}

bool Xdna1Driver::setup_gemm_pipeline(
    int buf_idx,
    const uint8_t* inst_template,
    size_t inst_size,
    const BufferObject& bo_a,
    const BufferObject& bo_b,
    const BufferObject& bo_c,
    int cu_index
) {
    return setup_pipeline(buf_idx, inst_template, inst_size, { &bo_a, &bo_b, &bo_c }, cu_index);
}

bool Xdna1Driver::submit_async(
    int buf_idx,
    const std::vector<const BufferObject*>& args,
    uint64_t* out_seq
) {
    if (!m_initialized || buf_idx < 0 || buf_idx >= 4 || !m_exec_bo[buf_idx] || !m_inst_bo[buf_idx] || !out_seq) {
        return false;
    }

    std::vector<uint32_t> arg_handles;
    for (const BufferObject* bo : args) arg_handles.push_back(bo->handle);
    arg_handles.push_back(m_inst_bo[buf_idx]->handle);
    amdxdna_drm_exec_cmd exec_cmd = {};
    exec_cmd.hwctx = m_hwctx_handle;
    exec_cmd.type = 0;
    exec_cmd.cmd_handles = m_exec_bo[buf_idx]->handle;
    exec_cmd.args = reinterpret_cast<uintptr_t>(arg_handles.data());
    exec_cmd.cmd_count = 1;
    exec_cmd.arg_count = (uint32_t)arg_handles.size();

    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &exec_cmd) != 0) {
        std::cerr << "[ggml-xdna1] DRM_IOCTL_AMDXDNA_EXEC_CMD failed: " << strerror(errno) << std::endl;
        return false;
    }

    *out_seq = exec_cmd.seq;
    return true;
}

bool Xdna1Driver::submit_gemm_async(
    int buf_idx,
    const BufferObject& bo_a,
    const BufferObject& bo_b,
    const BufferObject& bo_c,
    uint64_t* out_seq
) {
    return submit_async(buf_idx, { &bo_a, &bo_b, &bo_c }, out_seq);
}

bool Xdna1Driver::wait_gemm_seq(uint64_t seq, uint32_t timeout_ms) {
    struct timespec tp;
    clock_gettime(CLOCK_MONOTONIC, &tp);
    uint64_t timeout_nsec = static_cast<uint64_t>(timeout_ms) * 1000000ULL + tp.tv_sec * 1000000000ULL + tp.tv_nsec;

    struct drm_syncobj_timeline_wait swait = {};
    swait.handles = reinterpret_cast<uintptr_t>(&m_syncobj_handle);
    swait.points = reinterpret_cast<uintptr_t>(&seq);
    swait.timeout_nsec = timeout_nsec;
    swait.count_handles = 1;
    swait.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;

    if (ioctl(m_fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &swait) != 0) {
        std::cerr << "[ggml-xdna] DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT failed: " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}

bool Xdna1Driver::command_completed(int buf_idx) const {
    // NOLINTNEXTLINE: sync is a cache operation, not a logical mutation
    if (buf_idx < 0 || buf_idx >= 4 || !m_exec_bo[buf_idx]) return false;
    m_exec_bo[buf_idx]->sync_from_device();
    const uint32_t state = *reinterpret_cast<const uint32_t*>(m_exec_bo[buf_idx]->host_ptr) & 0xF;
    if (state != ERT_CMD_STATE_COMPLETED) {
        std::cerr << "[ggml-xdna1] command did not complete: ERT state " << state
                  << " (firmware aborted or timed out)" << std::endl;
        return false;
    }
    return true;
}

bool Xdna1Driver::execute_gemm(
    const uint8_t* inst_template,
    size_t inst_size,
    const BufferObject& bo_a,
    const BufferObject& bo_b,
    const BufferObject& bo_c,
    uint32_t timeout_ms
) {
    if (!m_exec_bo[0] || !m_inst_bo[0]) {
        if (!setup_gemm_pipeline(0, inst_template, inst_size, bo_a, bo_b, bo_c)) {
            return false;
        }
    }
    uint64_t seq = 0;
    if (!submit_gemm_async(0, bo_a, bo_b, bo_c, &seq)) return false;
    if (!wait_gemm_seq(seq, timeout_ms)) return false;
    return command_completed(0);
}

bool Xdna1Driver::submit_gemm_batch(
    const std::vector<uint32_t>& cmd_handles,
    const std::vector<uint32_t>& arg_handles,
    uint32_t timeout_ms
) {

    if (!m_initialized || cmd_handles.empty()) return false;

    amdxdna_drm_exec_cmd exec_cmd = {};
    exec_cmd.hwctx = m_hwctx_handle;
    exec_cmd.type = 0;
    exec_cmd.cmd_handles = reinterpret_cast<uintptr_t>(cmd_handles.data());
    exec_cmd.args = reinterpret_cast<uintptr_t>(arg_handles.data());
    exec_cmd.cmd_count = cmd_handles.size();
    exec_cmd.arg_count = arg_handles.size();

    if (ioctl(m_fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &exec_cmd) != 0) {
        std::cerr << "[ggml-xdna] DRM_IOCTL_AMDXDNA_EXEC_CMD batch failed: " << strerror(errno) << std::endl;
        return false;
    }

    if (exec_cmd.seq != 0) {
        return wait_gemm_seq(exec_cmd.seq, timeout_ms);
    }
    return true;
}

} // namespace ggml_xdna1


