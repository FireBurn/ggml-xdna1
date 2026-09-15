#!/usr/bin/env python3
"""numpy model of kernel/aie/fsr4_ops.cc, fed the blobs fsr4_fixed.py --export writes.

It checks the blob layout and the kernels' arithmetic -- block tiling, halo
pixels, the grouped 3x3, the transposed convolution's pixel interleave, the
int64 requantisation -- against the fixed-point scratch buffers, one pass at a
time on whole-width rows, before anything is run on the NPU.

  python3 tools/fsr4/fsr4_npu_sim.py EXPORT_DIR [--pass N]
"""
import argparse
import json

import numpy as np


class Layer:
    def __init__(self, path):
        raw = np.fromfile(path, np.int32)
        self.S, self.BS, self.lo, self.hi, self.taps, self.groups, self.cin, self.nout, self.has_x = raw[:9].tolist()
        n = self.groups * self.nout
        self.M, self.Mx, self.Bq = (raw[12 + i * n:12 + (i + 1) * n].astype(np.int64) for i in range(3))
        w = raw[12 + 3 * n:].tobytes()[32:]  # after the slack
        cb, nb = self.cin // 8, self.nout // 8
        size = self.groups * self.taps * cb * nb * 64
        # [g][t][cin/8][nout/8][8 in][8 out] -> [g][t][cin][nout]
        W = np.frombuffer(w[:size], np.int8).reshape(self.groups, self.taps, cb, nb, 8, 8)
        self.W = W.transpose(0, 1, 2, 4, 3, 5).reshape(self.groups, self.taps, self.cin, self.nout).astype(np.int64)

    def requant(self, acc, x=None):  # acc [..., n]
        y = acc * self.M + (self.Bq << self.BS)
        if self.has_x and x is not None:
            y = y + x.astype(np.int64) * self.Mx
        return np.clip((y + (1 << (self.S - 1))) >> self.S, self.lo, self.hi)


def conv3x3(L, x):  # x [H, W, C] -> [H, W, groups * nout], zero padded
    H, W, _ = x.shape
    p = np.pad(x.astype(np.int64), ((1, 1), (1, 1), (0, 0)))
    outs = []
    for g in range(L.groups):
        acc = np.zeros((H, W, L.nout), np.int64)
        for t in range(9):
            ky, kx = divmod(t, 3)
            acc += p[ky:ky + H, kx:kx + W, g * L.cin:(g + 1) * L.cin] @ L.W[g, t]
        outs.append(acc)
    return L.requant(np.concatenate(outs, -1))


def conv1x1(L, x, res=None):
    return L.requant(x.astype(np.int64) @ L.W[0, 0], res)


def k2s2(L, x):
    H, W, _ = x.shape
    acc = 0
    for t in range(4):
        ky, kx = divmod(t, 2)
        acc = acc + x[ky::2, kx::2].astype(np.int64) @ L.W[0, t]
    return L.requant(acc)


def ct_add(L, q, skip):
    h, w, _ = q.shape
    acc = np.zeros((2 * h, 2 * w, L.nout), np.int64)
    for t in range(4):
        ky, kx = divmod(t, 2)
        acc[ky::2, kx::2] = q.astype(np.int64) @ L.W[0, t]
    return L.requant(acc, skip)


def tensor(buf, g):
    return np.frombuffer(buf, np.int8, g['w'] * g['h'] * g['c'], g['offset']).reshape(g['h'], g['w'], g['c'])


def run(d, p, scratch):
    geo = json.load(open(f"{d}/pass{p}/pass.json"))
    Ls = [Layer(f"{d}/pass{p}/layer{i}.bin") for i in range(len(geo['layers']))]
    x = tensor(scratch, geo['inp'])
    if geo['op'] == 'k2s2':
        out = k2s2(Ls[0], x)
    else:
        C = x.shape[-1]
        cr = conv3x3(Ls[0], x)
        n_cr = cr.shape[-1]
        rl = conv1x1(Ls[1], np.concatenate([cr, x[..., n_cr:]], -1) if n_cr < C else cr)
        out = conv1x1(Ls[2], rl, x)
        if geo['op'] == 'fnbct':
            out = ct_add(Ls[3], out, tensor(scratch, geo['skip']))
    o = geo['out']
    view = np.frombuffer(scratch, np.int8, o['w'] * o['h'] * o['c'], o['offset']).reshape(o['h'], o['w'], o['c'])
    res = bytearray(scratch)
    np.frombuffer(res, np.int8)[o['offset']:o['offset'] + view.size] = out[:o['h'], :o['w']].astype(np.int8).ravel()
    return res, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--pass", dest="only", type=int)
    a = ap.parse_args()
    d = a.export_dir
    ok = True
    for p in ([a.only] if a.only else range(1, 13)):
        before = open(f"{d}/scratch_input.bin" if p == 1 else f"{d}/fixed_after_pass{p - 1}.bin", 'rb').read()
        want = open(f"{d}/fixed_after_pass{p}.bin", 'rb').read()
        got, geo = run(d, p, before)
        diff = np.count_nonzero(np.frombuffer(bytes(got), np.int8) != np.frombuffer(want, np.int8))
        print(f"pass{p:<3} {geo['op']:<9} {diff} bytes differ from the fixed-point model")
        ok &= diff == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
