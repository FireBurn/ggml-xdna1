#!/usr/bin/env python3
"""CPU reference for FSR4 v07 INT8 model passes 1-12.

Reads ML2Code's generated HLSL (passes_<res>.hlsl) and the model initializer at
run time -- no model data is embedded here -- and executes each pass's fused
operator in numpy with the same float32 operation order and round-half-even
rounding as the shaders. Checked pass by pass against tools/fsr4's GPU
reference snapshots, it is the specification the NPU kernels are built from.

  python3 tools/fsr4/fsr4_ref.py passes_1080.hlsl initializers.bin GPU_DIR [--pass N] [--chain]

Operators (all NHWC int8, per-tensor float scales, float16 biases):
  ConvNextBlock        3x3 conv, 1x1 expand + ReLU, 1x1 contract, residual add
  FusedConv2D_k2s2b    2x2 stride-2 conv, two output scales (one per channel half)
  FasterNetBlock<C,G>  3x3 partial conv on the first half of the channels (G groups),
                       1x1 expand + ReLU, 1x1 contract, residual add
  FNB_CT2D_ADD<C,G>    FasterNetBlock, then a 2x2 stride-2 transposed conv added to a skip
"""
import argparse
import re
import sys

import numpy as np

F = np.float32


def f32(v):
    return np.float32(v)


def rint_clamp(v, lo=-128, hi=127):
    return np.clip(np.rint(v), lo, hi).astype(np.int32)


# --- parsing the generated HLSL ------------------------------------------------------

def parse_arrays(src):
    arrays = {}
    for m in re.finditer(r'static const uint (\w+)\[(\d+)\]\s*=\s*\{(.*?)\};', src, re.S):
        body = re.sub(r'//[^\n]*', '', m.group(3))
        vals = [int(v.strip(), 0) for v in body.split(',') if v.strip()]
        arrays[m.group(1)] = np.array(vals, dtype=np.uint32).tobytes()
    return arrays


def split_args(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '(<': depth += 1
        if ch in ')>': depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip(): out.append(cur.strip())
    return out


class Tensor:
    def __init__(self, dims, strides, offset, scale, source):
        self.dims, self.strides, self.offset, self.scale, self.source = dims, strides, offset, scale, source

    def __repr__(self):
        return f"T{self.dims}@{self.source}+{self.offset} s={self.scale}"


def parse_pass(src, p):
    m = re.search(rf'void fsr4_model_v07_i8_pass{p}\((.*?)\n\}}', src, re.S)
    body = m.group(1)
    storage = dict(re.findall(r'const\s+(?:RW)?(?:BufferStorage|ConstantBufferStorage<\d+>)\s+(storage_\w+)\s*=\s*\{\s*(\w+)\s*\};', body))
    tensors = {}
    for d in re.finditer(r'const\s+(?:Quantized)?Tensor(\d)(?:i8|h|i32|f)(?:_(?:NHWC|HWCN|HWNC))?\s*<[^;{]*?>\s+(\w+)\s*=\s*\{(.*?)\};', body, re.S):
        name, fields = d.group(2), d.group(3)
        if '// logicalSize' not in fields:  # slices are declared from separate locals, below
            continue
        lg = re.search(r'(?:uint\d\(([^)]*)\)|(\d+)),\s*// logicalSize', fields)
        dims = tuple(int(x) for x in (lg.group(1) or lg.group(2)).split(','))
        st = re.search(r'(?:uint\d\(([^)]*)\)|(\d+)),\s*// storageByteStrides', fields)
        strides = tuple(int(x) for x in (st.group(1) or st.group(2)).split(','))
        off = int(re.search(r'(\d+),\s*// threadGroupStorageByteOffset', fields).group(1))
        sc = re.search(r'// threadGroupStorageByteOffset\s*([-0-9.eE+]+)\s*,', fields)
        stor = re.search(r'(storage_\w+)\s*$', fields.strip()).group(1)
        tensors[name] = Tensor(dims, strides, off, float(sc.group(1)) if sc else None, storage[stor])
    for s in re.finditer(r'const\s+(?:Quantized)?Tensor3i8_NHWC<RWBufferStorage>\s+(slice_\d+)\s*=\s*\{(.*?)\};', body, re.S):
        name, fields = s.group(1), s.group(2)
        dims = tuple(int(x) for x in re.search(rf'logicalSize_{name}\s*=\s*uint3\(([^)]*)\)', body).group(1).split(','))
        strides = tuple(int(x) for x in re.search(rf'tensorByteStrides_{name}\s*=\s*uint3\(([^)]*)\)', body).group(1).split(','))
        base = int(re.search(rf'threadGroupByteOffsetInTensor_{name}\s*\+\s*(\d+)', fields).group(1))
        scale = None
        if f'quantizationScale_{name}' in fields:
            scale = float(re.search(rf'quantizationScale_{name}\s*=\s*([-+0-9.eE]+)', body).group(1))
        tensors[name] = Tensor(dims, strides, base, scale, 'ScratchBuffer')
    call = re.search(r'\n\s*(ConvNextBlock|FusedConv2D_k2s2b_QuantizedOutput|FasterNetBlock|FNB_CT2D_ADD)(?:<(\d+),\s*(\d+)>)?\((.*?)\);', body, re.S)
    op, tmpl = call.group(1), (int(call.group(2)), int(call.group(3))) if call.group(2) else None
    args = split_args(call.group(4))[:-1]  # drop computeShaderParams
    floats = [float(a) for a in args if re.fullmatch(r'[-0-9.eE+]+', a)]
    names = [a for a in args if not re.fullmatch(r'[-0-9.eE+]+', a)]
    return op, tmpl, floats, [tensors[n] for n in names]


class Model:
    def __init__(self, hlsl_path, init_path):
        self.src = open(hlsl_path).read()
        self.arrays = parse_arrays(self.src)
        self.init = open(init_path, 'rb').read()

    def source(self, t, scratch):
        if t.source == 'ScratchBuffer': return scratch
        if t.source == 'InitializerBuffer': return self.init
        return self.arrays[t.source]

    def weights(self, t):
        """int8 weights as [n, y, x, c] (NHWC kernels) or [y, x, z, c] (HWCN transposed)."""
        buf = np.frombuffer(self.source(t, None), dtype=np.int8)
        sx, sy, sc, sn = t.strides
        X, Y, C, N = t.dims
        xi, yi, ci, ni = np.meshgrid(np.arange(X), np.arange(Y), np.arange(C), np.arange(N), indexing='ij')
        v = buf[t.offset + sx * xi + sy * yi + sc * ci + sn * ni]   # indexed [x, y, c, n]
        return v.transpose(3, 1, 0, 2).astype(np.int64)            # [n, y, x, c]

    def bias(self, t):
        buf = np.frombuffer(self.source(t, None), dtype='<f2')
        return buf[t.offset // 2: t.offset // 2 + t.dims[0]].astype(F)

    def act(self, t, scratch):
        X, Y, C = t.dims
        return np.frombuffer(scratch, dtype=np.int8, count=X * Y * C, offset=t.offset).reshape(Y, X, C).astype(np.int32)

    def store(self, t, scratch, v):
        X, Y, C = t.dims
        assert v.shape == (Y, X, C), (v.shape, t.dims)
        scratch[t.offset:t.offset + X * Y * C] = v.astype(np.int8).tobytes()


# --- integer convolutions (exact: float64 holds these sums) ---------------------------

def conv3x3(x, w, rows=64):
    """x [H, W, Cin] int, w [F, 3, 3, Cin] int -> [H, W, F] int64, zero padding."""
    H, W, C = x.shape
    Fo = w.shape[0]
    xp = np.pad(x.astype(np.float64), ((1, 1), (1, 1), (0, 0)))
    wm = w.reshape(Fo, -1).astype(np.float64)
    out = np.empty((H, W, Fo), np.int64)
    for r in range(0, H, rows):
        r1 = min(H, r + rows)
        win = np.lib.stride_tricks.sliding_window_view(xp[r:r1 + 2], (3, 3), axis=(0, 1))  # [h, W, C, 3, 3]
        cols = win.transpose(0, 1, 3, 4, 2).reshape(r1 - r, W, 9 * C)
        out[r:r1] = np.rint(cols @ wm.T).astype(np.int64)
    return out


def conv1x1(x, w):
    """x [H, W, Cin], w [F, 1, 1, Cin] -> [H, W, F]"""
    wm = w.reshape(w.shape[0], -1).astype(np.float64)
    return np.rint(x.astype(np.float64) @ wm.T).astype(np.int64)


def conv2x2s2(x, w):
    H, W, C = x.shape
    win = x[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2, C).transpose(0, 2, 1, 3, 4)  # [h, w, ky, kx, C]
    cols = win.reshape(H // 2, W // 2, 4 * C).astype(np.float64)
    return np.rint(cols @ w.reshape(w.shape[0], -1).astype(np.float64).T).astype(np.int64)


def convT2x2s2(x, w):
    """x [h, w, Cin], w [ky, kx, Cout, Cin] -> [2h, 2w, Cout]"""
    h, ww, _ = x.shape
    Co = w.shape[2]
    out = np.empty((2 * h, 2 * ww, Co), np.int64)
    for ky in range(2):
        for kx in range(2):
            out[ky::2, kx::2] = np.rint(x.astype(np.float64) @ w[ky, kx].astype(np.float64).T).astype(np.int64)
    return out


# --- the fused operators ---------------------------------------------------------------

def half_split(v, C):
    return v[..., :C // 2], v[..., C // 2:]


def conv_next(m, s, fl, T):
    r0, in1, r1, in2 = map(f32, fl)
    ti, w0, b0, w1, b1, w2, b2, to = T
    x = m.act(ti, s)
    acc = conv3x3(x, m.weights(w0)).astype(F)
    cr = rint_clamp((acc * (f32(ti.scale) * f32(w0.scale)) + m.bias(b0)) * r0)
    acc = conv1x1(cr, m.weights(w1)).astype(F)
    rl = rint_clamp((acc * (in1 * f32(w1.scale)) + m.bias(b1)) * r1, 0, 127)
    acc = conv1x1(rl, m.weights(w2)).astype(F)
    res = acc * (f32(w2.scale) * in2) + m.bias(b2)
    res = res + x.astype(F) * f32(ti.scale)
    m.store(to, s, rint_clamp(res * f32(1.0 / to.scale)))


def fused_k2s2(m, s, fl, T):
    q0, q1 = map(f32, fl)
    ti, w, b, to = T
    x = m.act(ti, s)
    acc = conv2x2s2(x, m.weights(w)).astype(F)
    pre = (acc * f32(w.scale)) * f32(ti.scale) + m.bias(b)
    Co = pre.shape[-1]
    out = np.concatenate([rint_clamp(pre[..., :Co // 2] * f32(1.0 / q0)),
                          rint_clamp(pre[..., Co // 2:] * f32(1.0 / q1))], -1)
    m.store(to, s, out)


def faster_net_body(m, x, C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2, grouped_first, relu_grouped, contract_grouped):
    """Shared by FasterNetBlock and FNB_CT2D_ADD. Returns (contract output as
    float before the residual, the conv_result used for the second half)."""
    half = C // 2
    W0 = m.weights(w0)
    if G == 1:
        acc = conv3x3(x[..., :half], W0)
    else:  # G groups, each over its own slice of the first half
        g = half // G
        acc = np.concatenate([conv3x3(x[..., i * g:(i + 1) * g], W0[i * g:(i + 1) * g]) for i in range(G)], -1)
    acc = acc.astype(F)
    if grouped_first:
        pre0 = acc * (qs0 * f32(w0.scale)) + m.bias(b0)
    else:
        pre0 = (acc * qs0) * f32(w0.scale) + m.bias(b0)
    cr = np.concatenate([rint_clamp(pre0 * f32(1.0 / qs1)), x[..., half:]], -1)
    acc = conv1x1(cr, m.weights(w1)).astype(F)
    if relu_grouped:
        pre1 = acc * (qs1 * f32(w1.scale)) + m.bias(b1)
    else:
        pre1 = (acc * qs1) * f32(w1.scale) + m.bias(b1)
    rl = rint_clamp(pre1 * f32(1.0 / act), 0, 127)
    acc = conv1x1(rl, m.weights(w2)).astype(F)
    if contract_grouped:
        res = acc * (f32(w2.scale) * act) + m.bias(b2)
    else:
        res = (acc * f32(w2.scale)) * act + m.bias(b2)
    res = np.concatenate([res[..., :half] + x[..., :half].astype(F) * qs0,
                          res[..., half:] + cr[..., half:].astype(F) * qs1], -1)
    return res


def faster_net(m, s, tmpl, fl, T):
    C, G = tmpl
    if len(fl) == 5:
        qs0, qs1, act, qo0, qo1 = map(f32, fl)
    else:
        qs0, qs1, act = map(f32, fl)
    ti, w0, b0, w1, b1, w2, b2, to = T
    if len(fl) == 3:
        qo0 = qo1 = f32(to.scale)
    x = m.act(ti, s)
    wide = C == 64
    res = faster_net_body(m, x, C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2,
                          grouped_first=not wide, relu_grouped=False, contract_grouped=wide)
    half = C // 2
    out = np.concatenate([rint_clamp(res[..., :half] * f32(1.0 / qo0)),
                          rint_clamp(res[..., half:] * f32(1.0 / qo1))], -1)
    m.store(to, s, out)


def fnb_ct2d_add(m, s, tmpl, fl, T):
    C, G = tmpl
    if len(fl) == 6:
        qs0, qs1, act, fnb, qo0, qo1 = map(f32, fl)
    else:
        qs0, qs1, act, fnb = map(f32, fl)
    ti, ta, w0, b0, w1, b1, w2, b2, wt, bt, to = T
    if len(fl) == 4:
        qo0 = qo1 = f32(to.scale)
    x = m.act(ti, s)
    res = faster_net_body(m, x, C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2,
                          grouped_first=True, relu_grouped=True, contract_grouped=True)
    q = rint_clamp(res * f32(1.0 / fnb))
    WT = m.weights(wt)                 # read as [n, y, x, c] with HWCN strides
    X, Y, Z, N = wt.dims                # (2, 2, Cout, Cin)
    buf = np.frombuffer(m.source(wt, None), dtype=np.int8)
    sx, sy, sz, sn = wt.strides
    ky, kx, zz, cc = np.meshgrid(np.arange(Y), np.arange(X), np.arange(Z), np.arange(N), indexing='ij')
    Wk = buf[wt.offset + sx * kx + sy * ky + sz * zz + sn * cc].astype(np.int64)  # [ky, kx, Cout, Cin]
    acc = convT2x2s2(q, Wk).astype(F)
    res = acc * (fnb * f32(wt.scale)) + m.bias(bt)
    add = m.act(ta, s)
    Ho, Wo, Co = to.dims[1], to.dims[0], to.dims[2]
    res = res[:Ho, :Wo] + add.astype(F) * f32(ta.scale)
    out = np.concatenate([rint_clamp(res[..., :Co // 2] * f32(1.0 / qo0)),
                          rint_clamp(res[..., Co // 2:] * f32(1.0 / qo1))], -1)
    m.store(to, s, out)


def run_pass(m, p, scratch):
    op, tmpl, fl, T = parse_pass(m.src, p)
    if op == 'ConvNextBlock': conv_next(m, scratch, fl, T)
    elif op == 'FusedConv2D_k2s2b_QuantizedOutput': fused_k2s2(m, scratch, fl, T)
    elif op == 'FasterNetBlock': faster_net(m, scratch, tmpl, fl, T)
    elif op == 'FNB_CT2D_ADD': fnb_ct2d_add(m, scratch, tmpl, fl, T)
    return op, tmpl, T[-1]


def compare(p, op, tmpl, out, mine, gpu):
    X, Y, C = out.dims
    a = np.frombuffer(mine, np.int8, X * Y * C, out.offset).reshape(Y, X, C).astype(np.int16)
    b = np.frombuffer(gpu, np.int8, X * Y * C, out.offset).reshape(Y, X, C).astype(np.int16)
    d = a != b
    n = int(d.sum())
    where = ''
    if n:
        yy, xx, cc = np.nonzero(d)
        rows = np.unique(yy)
        where = (f" first at (y={yy[0]}, x={xx[0]}, c={cc[0]}) cpu {a[yy[0], xx[0], cc[0]]} gpu {b[yy[0], xx[0], cc[0]]};"
                 f" max |diff| {int(np.abs(a - b).max())}; x range {xx.min()}-{xx.max()}; {len(rows)} rows")
    t = f"<{tmpl[0]},{tmpl[1]}>" if tmpl else ""
    print(f"pass{p:<2d} {op}{t:9s} out {X}x{Y}x{C}@{out.offset}: {n} of {d.size} values differ ({100 * n / d.size:.4f}%){where}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hlsl"); ap.add_argument("init"); ap.add_argument("gpu_dir")
    ap.add_argument("--pass", dest="only", type=int)
    ap.add_argument("--chain", action="store_true", help="also run 1-12 from the input on CPU alone")
    a = ap.parse_args()
    m = Model(a.hlsl, a.init)
    snap = lambda p: open(f"{a.gpu_dir}/scratch_after_pass{p}.bin" if p else f"{a.gpu_dir}/scratch_input.bin", 'rb').read()
    total = 0
    for p in ([a.only] if a.only else range(1, 13)):
        scratch = bytearray(snap(p - 1))
        op, tmpl, out = run_pass(m, p, scratch)
        total += compare(p, op, tmpl, out, bytes(scratch), snap(p))
    if a.chain:
        scratch = bytearray(snap(0))
        for p in range(1, 13):
            run_pass(m, p, scratch)
        op, tmpl, out = parse_pass(m.src, 12)[0], None, parse_pass(m.src, 12)[3][-1]
        print("chained 1-12 on CPU alone:", end=" ")
        compare(12, op, tmpl, out, bytes(scratch), snap(12))
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
