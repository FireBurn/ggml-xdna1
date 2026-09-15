#pragma once
// The INT8 passes of FSR4's v07 model on the NPU.
//
// kernel/gen_fsr4.py compiles one design per pass; each runs the pass on one
// vertical strip of the frame on one NPU column. Fsr4Npu registers every
// pass's design as a compute unit on one hardware context per column, cuts
// the pass's input out of the model's scratch buffer into strips (with one
// halo pixel per side for passes that start with a 3x3), dispatches the strips
// together and writes the results back into the scratch buffer where the GPU's
// passes would have put them.
//
// The scratch buffer is the one the shaders use: tensors of int8 laid out
// [y][x][c] at offsets given in each design.json.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xdna1-driver.h"

namespace ggml_xdna1 {

struct Fsr4Tensor {
    int w = 0, h = 0, c = 0;
    size_t offset = 0;
    size_t bytes() const { return (size_t)w * h * c; }
};

// One compiled pass: DIR/passN/{main.pdi, insts.bin, design.json}.
struct Fsr4Pass {
    int number = 0;
    std::string op;            // convnext, fnb, fnbct or k2s2
    int strips = 0;            // columns, one hardware context each
    int windows = 1;           // strips each column runs back to back per dispatch
    int strip_width = 0, halo = 0, out_width = 0, out_rows = 0;
    size_t in_bytes = 0, skip_bytes = 0, out_bytes = 0;  // per dispatch
    double macs = 0;           // per dispatch
    Fsr4Tensor in, out, skip;  // skip.w == 0 when the pass has none
    std::vector<uint8_t> pdi, insts;

    static bool load(const std::string& dir, int number, Fsr4Pass& out, std::string* err = nullptr);
};

class Fsr4Npu {
public:
    struct Timing {
        double pack_us = 0, npu_us = 0, unpack_us = 0;
    };

    // Loads root/pass<first>..root/pass<last> and opens one hardware context
    // per strip (the designs' strip count), each holding every pass as a CU.
    bool init(const std::string& root, int first = 1, int last = 12);

    // Runs one pass in place on the scratch buffer.
    bool run_pass(int number, uint8_t* scratch, Timing* t = nullptr);

    const std::vector<Fsr4Pass>& passes() const { return m_passes; }
    const Fsr4Pass* pass(int number) const;
    int contexts() const { return (int)m_ctx.size(); }

private:
    struct Context {
        Xdna1Driver drv;
        std::unique_ptr<BufferObject> in, skip, out;
    };
    void pack(const Fsr4Pass& p, int column, const uint8_t* scratch, Context& x) const;
    void unpack(const Fsr4Pass& p, int column, uint8_t* scratch, Context& x) const;

    std::vector<Fsr4Pass> m_passes;
    std::vector<std::unique_ptr<Context>> m_ctx;
};

} // namespace ggml_xdna1
