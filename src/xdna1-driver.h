#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include <mutex>

namespace ggml_xdna1 {

enum class BoType {
    DevHeap = 2,
    Dev     = 3,
    Cmd     = 4,
    Share   = 1,
};

struct BufferObject {
    uint32_t handle = 0;
    uint64_t xdna_addr = 0;
    uint64_t size = 0;
    BoType   type = BoType::Dev;
    void*    host_ptr = nullptr;
    int      fd = -1;
    // Imported from another device's dma-buf. The exporter owns the memory, so
    // the driver refuses SYNC_BO on it (-EOPNOTSUPP since 0ba8e0f);
    // sync_to_device() flushes through the mapping instead.
    bool     imported = false;

    void sync_to_device(size_t sz = 0);
    void sync_from_device(size_t sz = 0);
    void free();
};

class Xdna1Driver {
public:
    Xdna1Driver();
    ~Xdna1Driver();

    // num_cols must match the column count the kernel was generated for
    // (gen_gemm.py --cores): the hardware context reserves 4 tiles per column.
    bool init(const std::string& dev_node = "/dev/accel/accel0", int num_cols = 1);
    void close();

    bool load_pdi(const uint8_t* pdi_data, size_t pdi_size);
    bool load_pdi_from_file(const std::string& pdi_path);

    // Registers several kernel PDIs as compute units on one hardware context.
    // A kernel is compiled for a fixed M/K/N, so a model needing several GEMM
    // shapes needs several PDIs; selecting between them per dispatch via the
    // command's CU mask is far cheaper than reconfiguring the context.
    // Returns the number of CUs registered, or 0 on failure.
    // CONFIG_HWCTX only accepts one CU list per hardware context, so adding a
    // kernel means tearing the context down and rebuilding it. Buffer objects
    // belong to the file descriptor, not the context, and survive this.
    size_t load_kernels(const std::vector<std::pair<const uint8_t*, size_t>>& pdis);

    std::unique_ptr<BufferObject> alloc_bo(size_t size, BoType type = BoType::Dev);

    // Wraps another device's dma-buf as a SHARE BO and maps it through this fd.
    // With PASID on, the device address of a SHARE BO is its user VA, so the
    // returned host_ptr can be patched into instructions like any other BO.
    // Does not take ownership of dmabuf_fd.
    std::unique_ptr<BufferObject> import_dmabuf(int dmabuf_fd, size_t size);

    // Drops a mapped BO's CPU mapping and maps it again at a new address. With
    // PASID the device address moves with it, so instructions must be patched
    // again (setup_gemm_pipeline) before the next dispatch.
    bool remap(BufferObject& bo);

    bool execute_gemm(
        const uint8_t* inst_template,
        size_t inst_size,
        const BufferObject& bo_a,
        const BufferObject& bo_b,
        const BufferObject& bo_c,
        uint32_t timeout_ms = 5000
    );

    // Prepares slot buf_idx for any runtime sequence: patches each argument's
    // address into the instructions (args in the order the sequence declares
    // them) and builds the ERT_START_NPU command. The GEMM forms below are
    // this with (A, B, C).
    bool setup_pipeline(
        int buf_idx,
        const uint8_t* inst_template,
        size_t inst_size,
        const std::vector<const BufferObject*>& args,
        int cu_index = 0
    );

    bool submit_async(
        int buf_idx,
        const std::vector<const BufferObject*>& args,
        uint64_t* out_seq
    );

    bool setup_gemm_pipeline(
        int buf_idx,
        const uint8_t* inst_template,
        size_t inst_size,
        const BufferObject& bo_a,
        const BufferObject& bo_b,
        const BufferObject& bo_c,
        int cu_index = 0
    );

    // Submits one dispatch and reports the timeline fence point in *out_seq.
    // Returns false on failure. Note that seq 0 is a *valid* fence point (it is
    // the first command ever submitted on a hardware context), so success must
    // never be inferred from a non-zero seq.
    bool submit_gemm_async(
        int buf_idx,
        const BufferObject& bo_a,
        const BufferObject& bo_b,
        const BufferObject& bo_c,
        uint64_t* out_seq
    );

    bool wait_gemm_seq(uint64_t seq, uint32_t timeout_ms = 5000);

    // The timeline fence signals even when the firmware aborted the command
    // (e.g. a hung multi-column stream recovered by TDR), so a successful
    // wait_gemm_seq() alone does not mean the work ran. Check the ERT command
    // state as well.
    bool command_completed(int buf_idx) const;

    bool submit_gemm_batch(
        const std::vector<uint32_t>& cmd_handles,
        const std::vector<uint32_t>& arg_handles,
        uint32_t timeout_ms = 5000
    );

    bool is_initialized() const { return m_initialized; }


private:
    int m_fd = -1;
    bool m_initialized = false;
    uint32_t m_hwctx_handle = 0;
    uint32_t m_syncobj_handle = 0;

    // 64MB Dev Heap
    size_t m_heap_size = 64 * 1024 * 1024;
    uint32_t m_heap_bo_handle = 0;
    void* m_heap_ptr = nullptr;
    void* m_anon_ptr = nullptr;
    size_t m_anon_size = 0;

    std::vector<std::unique_ptr<BufferObject>> m_pdi_bos;
    std::unique_ptr<BufferObject> m_pdi_bo;
    std::unique_ptr<BufferObject> m_exec_bo[4];
    std::unique_ptr<BufferObject> m_inst_bo[4];

    std::mutex m_mutex;


    void patch_insts(uint8_t* inst_buf, size_t inst_size, const std::vector<uint64_t>& addrs);
};

} // namespace ggml_xdna1

