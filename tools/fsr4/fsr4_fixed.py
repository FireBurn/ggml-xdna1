#!/usr/bin/env python3
"""The FSR4 v07 INT8 passes with the NPU's integer requantisation.

fsr4_ref.py reproduces the GPU's float32 arithmetic. An AIE2 core has no
floating point, so each "multiply by a scale, add a float16 bias, multiply by a
reciprocal output scale, round, saturate" becomes

    y   = acc * M  (+ x * Mx)  +  B
    out = saturate((y + 2^(S-1)) >> S)

with M = round(a * r * 2^S), Mx = round(c * r * 2^S), B = round(b * r * 2^S)
chosen per layer so every multiplier fits an int32 and the sum a 64-bit
accumulator (AIE2's acc64). This module derives
those constants from the same scales the shaders use, runs every pass with
them, and reports how far the result is from the float reference -- the error
budget the NPU kernels are then built to.

  python3 tools/fsr4/fsr4_fixed.py passes_1080.hlsl initializers.bin GPU_DIR [--chain | --export DIR]

--export writes what the NPU needs (kernel/gen_fsr4.py, tools/fsr4/fsr4-npu):
layer blobs in kernel/aie/fsr4_ops.cc's layout, each pass's geometry, and the
fixed-point scratch buffer after every pass for bit-exact checks. That is the
model's weights: keep the directory out of the repository.
"""
import argparse
import math
import sys

import numpy as np

import fsr4_ref as R

MUL_BITS = 31      # each multiplier is an int32 in the kernel
MAX_SHIFT = 48     # keeps acc * M + B inside the kernel's 64-bit accumulator


def shift_for(coef):
    """Largest S with |round(coef * 2^S)| < 2^MUL_BITS."""
    c = abs(coef)
    if c == 0:
        return MAX_SHIFT
    return max(0, min(MAX_SHIFT, int(math.floor(math.log2((2 ** MUL_BITS - 1) / c)))))


class Requant:
    """out = sat(round(acc * ka + x * kx + kb)), all coefficients per channel.

    The kernel form: one shift S for the layer, int32 multipliers
    M = round(ka * 2^S) and Mx = round(kx * 2^S), and the bias as an int32 Bq
    shifted left by BS, so that

        out = sat((acc * M + x * Mx + (Bq << BS) + 2^(S-1)) >> S)

    fits AIE2's 64-bit accumulators and to_vector's round-half-up shift.
    """

    def __init__(self, ka, kb, kx=None, lo=-128, hi=127):
        ka = np.asarray(ka, np.float64)
        n = ka.size
        kx = np.zeros(n) if kx is None else np.broadcast_to(np.asarray(kx, np.float64), (n,))
        self.S = min(shift_for(np.abs(ka).max()), shift_for(np.abs(kx).max()))
        scale = 2.0 ** self.S
        self.M = np.round(ka * scale).astype(np.int64)
        self.Mx = np.round(kx * scale).astype(np.int64)
        braw = np.round(np.asarray(kb, np.float64) * scale)
        big = np.abs(braw).max()
        self.BS = max(0, int(big).bit_length() - 31) if big >= 1 else 0
        self.Bq = np.round(braw / 2.0 ** self.BS).astype(np.int64)
        assert np.abs(self.Bq).max() < 2 ** 31 and np.abs(self.M).max() < 2 ** 31 and np.abs(self.Mx).max() < 2 ** 31
        self.lo, self.hi = lo, hi

    def __call__(self, acc, x=None):
        y = acc.astype(np.int64) * self.M + (self.Bq << self.BS)
        if x is not None:
            y = y + x.astype(np.int64) * self.Mx
        y = (y + (1 << (self.S - 1))) >> self.S
        return np.clip(y, self.lo, self.hi).astype(np.int32)


def halves(v0, v1, n):
    """Per-channel array: v0 for the first n // 2 channels, v1 for the rest."""
    return np.concatenate([np.full(n // 2, v0), np.full(n - n // 2, v1)])


def f64(v):
    return float(np.float32(v))


def conv_next(m, s, fl, T, rec=None):
    r0, in1, r1, in2 = map(f64, fl)
    ti, w0, b0, w1, b1, w2, b2, to = T
    x = m.act(ti, s)
    q0 = Requant(np.full(16, f64(ti.scale) * f64(w0.scale) * r0), m.bias(b0) * r0)
    cr = q0(R.conv3x3(x, m.weights(w0)))
    q1 = Requant(np.full(32, in1 * f64(w1.scale) * r1), m.bias(b1) * r1, lo=0)
    rl = q1(R.conv1x1(cr, m.weights(w1)))
    ro = 1.0 / f64(to.scale)
    q2 = Requant(np.full(16, f64(w2.scale) * in2 * ro), m.bias(b2) * ro, kx=f64(ti.scale) * ro)
    m.store(to, s, q2(R.conv1x1(rl, m.weights(w2)), x))
    if rec is not None:
        rec.update(op='convnext', w=[m.weights(w0), m.weights(w1), m.weights(w2)], q=[q0, q1, q2])


def fused_k2s2(m, s, fl, T, rec=None):
    q0, q1 = map(f64, fl)
    ti, w, b, to = T
    x = m.act(ti, s)
    acc = R.conv2x2s2(x, m.weights(w))
    n = acc.shape[-1]
    r = halves(1.0 / q0, 1.0 / q1, n)
    q = Requant(f64(w.scale) * f64(ti.scale) * r, m.bias(b) * r)
    m.store(to, s, q(acc))
    if rec is not None:
        rec.update(op='k2s2', w=[m.weights(w)], q=[q])


def fnb_body(m, x, C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2, r_out, rec=None):
    half = C // 2
    W0 = m.weights(w0)
    if G == 1:
        acc = R.conv3x3(x[..., :half], W0)
    else:
        g = half // G
        acc = np.concatenate([R.conv3x3(x[..., i * g:(i + 1) * g], W0[i * g:(i + 1) * g]) for i in range(G)], -1)
    qa = Requant(np.full(half, qs0 * f64(w0.scale) / qs1), m.bias(b0) / qs1)
    cr = np.concatenate([qa(acc), x[..., half:]], -1)
    qb = Requant(np.full(2 * C, qs1 * f64(w1.scale) / act), m.bias(b1) / act, lo=0)
    rl = qb(R.conv1x1(cr, m.weights(w1)))
    qc = Requant(f64(w2.scale) * act * r_out, m.bias(b2) * r_out, kx=halves(qs0, qs1, C) * r_out)
    # the residual is x on the first half and cr (= x) on the second
    out = qc(R.conv1x1(rl, m.weights(w2)), x)
    if rec is not None:
        rec.update(w=[W0, m.weights(w1), m.weights(w2)], q=[qa, qb, qc])
    return out


def faster_net(m, s, tmpl, fl, T, rec=None):
    C, G = tmpl
    ti, w0, b0, w1, b1, w2, b2, to = T
    qs0, qs1, act = map(f64, fl[:3])
    qo = (f64(fl[3]), f64(fl[4])) if len(fl) == 5 else (f64(to.scale), f64(to.scale))
    if rec is not None:
        rec.update(op='fnb', C=C, G=G)
    m.store(to, s, fnb_body(m, m.act(ti, s), C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2,
                            halves(1.0 / qo[0], 1.0 / qo[1], C), rec))


def fnb_ct2d_add(m, s, tmpl, fl, T, rec=None):
    C, G = tmpl
    ti, ta, w0, b0, w1, b1, w2, b2, wt, bt, to = T
    qs0, qs1, act, fnb = map(f64, fl[:4])
    qo = (f64(fl[4]), f64(fl[5])) if len(fl) == 6 else (f64(to.scale), f64(to.scale))
    if rec is not None:
        rec.update(op='fnbct', C=C, G=G)
    q = fnb_body(m, m.act(ti, s), C, G, qs0, qs1, act, w0, b0, w1, b1, w2, b2, np.full(C, 1.0 / fnb), rec)
    X, Y, Z, N = wt.dims
    buf = np.frombuffer(m.source(wt, None), dtype=np.int8)
    sx, sy, sz, sn = wt.strides
    ky, kx, zz, cc = np.meshgrid(np.arange(Y), np.arange(X), np.arange(Z), np.arange(N), indexing='ij')
    Wk = buf[wt.offset + sx * kx + sy * ky + sz * zz + sn * cc].astype(np.int64)
    acc = R.convT2x2s2(q, Wk)
    add = m.act(ta, s)
    Ho, Wo, Co = to.dims[1], to.dims[0], to.dims[2]
    acc = acc[:Ho, :Wo]
    r = halves(1.0 / qo[0], 1.0 / qo[1], Co)
    qt = Requant(fnb * f64(wt.scale) * r, m.bias(bt) * r, kx=f64(ta.scale) * r)
    m.store(to, s, qt(acc, add))
    if rec is not None:
        rec['w'].append(Wk)
        rec['q'].append(qt)


def run_pass(m, p, scratch, rec=None):
    """Runs pass p in place on scratch; fills rec with its weights and requants."""
    op, tmpl, fl, T = R.parse_pass(m.src, p)
    {'ConvNextBlock': lambda: conv_next(m, scratch, fl, T, rec),
     'FusedConv2D_k2s2b_QuantizedOutput': lambda: fused_k2s2(m, scratch, fl, T, rec),
     'FasterNetBlock': lambda: faster_net(m, scratch, tmpl, fl, T, rec),
     'FNB_CT2D_ADD': lambda: fnb_ct2d_add(m, scratch, tmpl, fl, T, rec)}[op]()
    return op, tmpl, T[-1]


# --- layer blobs for kernel/aie/fsr4_ops.cc --------------------------------------------

def tile_weights(W, taps, groups):
    """[groups * nout, taps..., cin] (the shaders' [n][y][x][c]) -> the kernel's
    [groups][taps][cin/8][nout/8][8 in][8 out], flattened."""
    n, cin = W.shape[0], W.shape[-1]
    nout = n // groups
    W = np.asarray(W).reshape(groups, nout, taps, cin).transpose(0, 2, 3, 1)      # [g, t, cin, nout]
    W = W.reshape(groups, taps, cin // 8, 8, nout // 8, 8).transpose(0, 1, 2, 4, 3, 5)
    return W.astype(np.int8).ravel(), cin, nout


def layer_blob(q, W, taps, groups=1, has_x=False):
    w, cin, nout = tile_weights(W, taps, groups)
    n = groups * nout
    assert q.M.size == n and q.S >= 1, (q.M.size, n, q.S)
    hdr = np.array([q.S, q.BS, q.lo, q.hi, taps, groups, cin, nout, int(has_x), 0, 0, 0], np.int64)
    ints = np.concatenate([hdr, q.M, q.Mx, q.Bq]).astype(np.int32)
    raw = ints.tobytes() + bytes(32) + w.tobytes()   # slack the kernel aligns the weights into
    raw += bytes(-len(raw) % 4)
    return np.frombuffer(raw, np.int32), dict(cin=cin, nout=nout, taps=taps, groups=groups)


def export_pass(rec, tmpl, T):
    """Layer blobs and the geometry gen_fsr4.py and the host runner need."""
    op, W, Q = rec['op'], rec['w'], rec['q']
    to = T[-1]
    geo = dict(op=op, out=dict(w=to.dims[0], h=to.dims[1], c=to.dims[2], offset=to.offset),
               inp=dict(w=T[0].dims[0], h=T[0].dims[1], c=T[0].dims[2], offset=T[0].offset))
    if op == 'k2s2':
        blobs = [layer_blob(Q[0], W[0], 4)]
    else:
        G = rec.get('G', 1)
        blobs = [layer_blob(Q[0], W[0], 9, G), layer_blob(Q[1], W[1], 1), layer_blob(Q[2], W[2], 1, has_x=True)]
        if op == 'fnbct':
            Wk = W[3]                                        # [ky, kx, cout, cin]
            Wt = Wk.reshape(4, Wk.shape[2], Wk.shape[3]).transpose(1, 0, 2)   # [cout, t, cin]
            blobs.append(layer_blob(Q[3], Wt, 4, has_x=True))
            ta = T[1]
            geo['skip'] = dict(w=ta.dims[0], h=ta.dims[1], c=ta.dims[2], offset=ta.offset)
    geo['layers'] = [meta for _, meta in blobs]
    return [b for b, _ in blobs], geo


def export(m, snap0, outdir, passes):
    import json
    import os
    os.makedirs(outdir, exist_ok=True)
    scratch = bytearray(snap0)
    open(f"{outdir}/scratch_input.bin", 'wb').write(scratch)
    for p in passes:
        rec = {}
        op, tmpl, out = run_pass(m, p, scratch, rec)
        blobs, geo = export_pass(rec, tmpl, R.parse_pass(m.src, p)[3])
        d = f"{outdir}/pass{p}"
        os.makedirs(d, exist_ok=True)
        for i, b in enumerate(blobs):
            b.tofile(f"{d}/layer{i}.bin")
        open(f"{d}/pass.json", 'w').write(json.dumps(geo, indent=2))
        open(f"{outdir}/fixed_after_pass{p}.bin", 'wb').write(scratch)
        print(f"pass{p}: {op} {geo['inp']['w']}x{geo['inp']['h']}x{geo['inp']['c']} -> "
              f"{geo['out']['w']}x{geo['out']['h']}x{geo['out']['c']}, {len(blobs)} layers -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hlsl"); ap.add_argument("init"); ap.add_argument("gpu_dir")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--export", metavar="DIR",
                    help="write each pass's layer blobs, geometry and fixed-point output (model data: keep it private)")
    a = ap.parse_args()
    m = R.Model(a.hlsl, a.init)
    snap = lambda p: open(f"{a.gpu_dir}/scratch_after_pass{p}.bin" if p else f"{a.gpu_dir}/scratch_input.bin", 'rb').read()
    if a.export:
        export(m, snap(0), a.export, range(1, 13))
        return
    print("fixed point vs the float32 CPU reference, each pass from the same input:")
    for p in range(1, 13):
        base = bytearray(snap(p - 1))
        ref = bytearray(base)
        R.run_pass(m, p, ref)
        mine = bytearray(base)
        op, tmpl, out = run_pass(m, p, mine)
        R.compare(p, op, tmpl, out, bytes(mine), bytes(ref))
    if a.chain:
        fx, fl = bytearray(snap(0)), bytearray(snap(0))
        for p in range(1, 13):
            run_pass(m, p, fx)
            R.run_pass(m, p, fl)
        out = R.parse_pass(m.src, 12)[3][-1]
        print("chained 1-12, fixed vs float:", end=" ")
        R.compare(12, "ConvNextBlock", None, out, bytes(fx), bytes(fl))


if __name__ == "__main__":
    main()
