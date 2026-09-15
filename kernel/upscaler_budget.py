#!/usr/bin/env python3
"""TODO step 3: is an NPU upscaler on Hawk Point worth building?

Part 1 budgets a streaming, line-buffered 2x upscaler against this repo's
measured hardware constants. Part 2 trains the network that budget allows --
four 3x3 conv layers predicting a residual over bilinear, pixel-shuffled --
in numpy, and measures what it buys over bilinear and bicubic in float and in
int8, which is all the NPU can run.

  python3 kernel/upscaler_budget.py                  # both parts, channels 16
  python3 kernel/upscaler_budget.py --channels 8 16 24 --steps 3000
  python3 kernel/upscaler_budget.py --budget-only
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np

# --- part 1: the budget ------------------------------------------------------------

# Measured in this repo unless marked otherwise.
CORE_MEM_KB = 64          # compute tile data memory; "a C tile is 16 KB of 64 KB" (xdna1-kernel.h)
CORE_RESERVE_KB = 8       # stack, heap and the kernel's own state -- an allowance, not measured
CORE_GMAC_S = 242         # one core tile, measured (README)
CORE_GMAC_S_PEAK = 435    # 256 int8 MACs/cycle at ~1.7 GHz (AM020), the kernel reaches 56% of it
COLUMNS, CORES_PER_COL = 4, 4
SHIM_GBS = 13.5           # shim read bandwidth, measured (docs/optimisations-tried.md)


def budget(width=1920, height=1080, fps=60, channels=16, layers=4, out_ch=12):
    """Frame split into one vertical strip per column; each column chains its
    four cores, one conv layer per core, a row at a time. A 3x3 layer keeps two
    rows of its input plus the row being produced."""
    strip = math.ceil(width / COLUMNS) + 2 * layers  # halo so strips stitch exactly
    rows = []
    chans = [3] + [channels] * (layers - 1) + [out_ch]
    for li in range(layers):
        cin, cout = chans[li], chans[li + 1]
        weights = cin * cout * 9 + 4 * cout                # int8 weights, int32 bias
        line_buf = 3 * (strip + 2) * cin                   # rows y-1, y, y+1 of int8 input
        out_row = strip * cout
        mem_kb = (weights + line_buf + out_row) / 1024
        macs_frame = height * strip * 9 * cin * cout       # per strip, per frame
        gmac_s = macs_frame * fps / 1e9
        rows.append((li, cin, cout, mem_kb, gmac_s))
    shim_in = width * height * 3 * fps / 1e9
    shim_out = width * height * out_ch * fps / 1e9
    return strip, rows, shim_in, shim_out


def print_budget(channels_list, fps_list):
    print("Part 1: budget for a strip-parallel, line-buffered 2x upscaler at 1080p")
    print(f"  {COLUMNS} columns x {CORES_PER_COL} cores, one strip per column, one 3x3 layer per core")
    print(f"  per core: {CORE_MEM_KB} KB ({CORE_MEM_KB - CORE_RESERVE_KB} usable), "
          f"{CORE_GMAC_S} GMAC/s measured, {CORE_GMAC_S_PEAK} peak; shim {SHIM_GBS} GB/s")
    print()
    print("  ch  fps  worst layer mem  worst layer compute   fits memory  fits measured  fits peak   shim in+out")
    verdicts = {}
    for ch in channels_list:
        for fps in fps_list:
            strip, rows, sin, sout = budget(fps=fps, channels=ch)
            mem = max(r[3] for r in rows)
            gm = max(r[4] for r in rows)
            ok_mem = mem <= CORE_MEM_KB - CORE_RESERVE_KB
            ok_meas = gm <= CORE_GMAC_S
            ok_peak = gm <= CORE_GMAC_S_PEAK
            verdicts[(ch, fps)] = ok_mem and ok_meas
            print(f"  {ch:2d}  {fps:3d}  {mem:9.1f} KB     {gm:9.1f} GMAC/s     "
                  f"{'yes' if ok_mem else 'NO ':>6}       {'yes' if ok_meas else 'NO ':>6}      "
                  f"{'yes' if ok_peak else 'NO ':>6}     {sin + sout:5.2f} GB/s")
    print(f"\n  strip width {budget()[0]} px including a {4}-px halo each side")
    print("  Not budgeted: requantisation and ReLU per output value, row hand-off between cores,")
    print("  and the pixel shuffle and residual add, which stay on the GPU.")
    return verdicts


# --- part 2: what the network buys ---------------------------------------------------

def load_rgb(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def downsample2(hr):
    h, w = hr.shape[0] // 2 * 2, hr.shape[1] // 2 * 2
    hr = hr[:h, :w]
    return hr, hr.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))


def resize(lr, size, method):
    from PIL import Image
    m = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
         "lanczos": Image.LANCZOS}[method]
    return np.stack([np.asarray(Image.fromarray(lr[..., c], mode="F").resize(size, m)) for c in range(3)], -1)


# --- FSR1, ported from ffx_fsr1.h / ffx_a.h (gamescope 3.16.28's copy) ---------------------
# The comparison that matters on the 780M: FSR1 runs on the GPU for free, so
# an NPU network has to beat it, not just bilinear.

def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def prx_lo_rcp(a):   # APrxLoRcpF1: 1/a from float bits
    return (np.uint32(0x7ef07ebb) - _f32(a).view(np.uint32)).view(np.float32)


def prx_med_rcp(a):  # APrxMedRcpF1: one Newton step on the above
    a = _f32(a)
    b = (np.uint32(0x7ef19fff) - a.view(np.uint32)).view(np.float32)
    return b * (-b * a + np.float32(2.0))


def prx_lo_rsq(a):   # APrxLoRsqF1: 1/sqrt(a) from float bits
    return (np.uint32(0x5f347d74) - (_f32(a).view(np.uint32) >> np.uint32(1))).view(np.float32)


EASU_TAPS = dict(b=(0, -1), c=(1, -1), e=(-1, 0), f=(0, 0), g=(1, 0), h=(2, 0),
                 i=(-1, 1), j=(0, 1), k=(1, 1), l=(2, 1), n=(0, 2), o=(1, 2))


def fsr1_easu(img, out_w, out_h):
    """FsrEasuF for every output pixel. Taps are read by integer index with
    clamp-to-edge, which is what the textureGather calls resolve to."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        img = _f32(img)
        h, w, _ = img.shape
        sx, sy = np.float32(w / out_w), np.float32(h / out_h)
        ppx = np.arange(out_w, dtype=np.float32) * sx + (np.float32(0.5) * sx - np.float32(0.5))
        ppy = np.arange(out_h, dtype=np.float32) * sy + (np.float32(0.5) * sy - np.float32(0.5))
        fpx, fpy = np.floor(ppx), np.floor(ppy)
        PX, PY = np.meshgrid(ppx - fpx, ppy - fpy)
        FX, FY = np.meshgrid(fpx.astype(np.int64), fpy.astype(np.int64))
        C = {k: img[np.clip(FY + dy, 0, h - 1), np.clip(FX + dx, 0, w - 1)] for k, (dx, dy) in EASU_TAPS.items()}
        L = {k: v[..., 2] * np.float32(0.5) + (v[..., 0] * np.float32(0.5) + v[..., 1]) for k, v in C.items()}

        dirx = np.zeros_like(PX); diry = np.zeros_like(PX); ln = np.zeros_like(PX)
        def accumulate(wt, lA, lB, lC, lD, lE):
            nonlocal dirx, diry, ln
            lenX = prx_lo_rcp(np.maximum(np.abs(lD - lC), np.abs(lC - lB)))
            dirX = lD - lB
            dirx = dirx + dirX * wt
            ln = ln + np.clip(np.abs(dirX) * lenX, 0, 1) ** 2 * wt
            lenY = prx_lo_rcp(np.maximum(np.abs(lE - lC), np.abs(lC - lA)))
            dirY = lE - lA
            diry = diry + dirY * wt
            ln = ln + np.clip(np.abs(dirY) * lenY, 0, 1) ** 2 * wt
        accumulate((1 - PX) * (1 - PY), L["b"], L["e"], L["f"], L["g"], L["j"])
        accumulate(PX * (1 - PY), L["c"], L["f"], L["g"], L["h"], L["k"])
        accumulate((1 - PX) * PY, L["f"], L["i"], L["j"], L["k"], L["n"])
        accumulate(PX * PY, L["g"], L["j"], L["k"], L["l"], L["o"])

        dir_r = dirx * dirx + diry * diry
        zro = dir_r < np.float32(1.0 / 32768.0)
        dir_r = np.where(zro, np.float32(1.0), prx_lo_rsq(dir_r))
        dirx = np.where(zro, np.float32(1.0), dirx)
        dirx, diry = dirx * dir_r, diry * dir_r
        ln = (ln * np.float32(0.5)) ** 2
        stretch = (dirx * dirx + diry * diry) * prx_lo_rcp(np.maximum(np.abs(dirx), np.abs(diry)))
        len2x = 1 + (stretch - 1) * ln
        len2y = 1 - np.float32(0.5) * ln
        lob = np.float32(0.5) + np.float32((1.0 / 4.0 - 0.04) - 0.5) * ln
        clp = prx_lo_rcp(lob)

        near = np.stack([C["f"], C["g"], C["j"], C["k"]])
        min4, max4 = near.min(0), near.max(0)
        aC = np.zeros_like(img, shape=C["f"].shape)
        aW = np.zeros_like(PX)
        for k, (dx, dy) in EASU_TAPS.items():
            offx, offy = dx - PX, dy - PY
            vx = (offx * dirx + offy * diry) * len2x
            vy = (offx * -diry + offy * dirx) * len2y
            d2 = np.minimum(vx * vx + vy * vy, clp)
            wB = (np.float32(2.0 / 5.0) * d2 - 1) ** 2
            wA = (lob * d2 - 1) ** 2
            wt = (np.float32(25.0 / 16.0) * wB - np.float32(25.0 / 16.0 - 1.0)) * wA
            aC += C[k] * wt[..., None]
            aW += wt
        return np.minimum(max4, np.maximum(min4, aC / aW[..., None]))


def fsr1_rcas(img, sharpness=0.2, denoise=False):
    """FsrRcasF. sharpness is in stops, 0 = strongest. 0/0 in the limiters
    (flat black or white neighbourhoods) is taken as no sharpening there."""
    limit = 0.25 - 1.0 / 16.0
    con = np.float32(2.0 ** -sharpness)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p = np.pad(_f32(img), ((1, 1), (1, 1), (0, 0)), mode="edge")
        b, d, e, f, h = p[:-2, 1:-1], p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:], p[2:, 1:-1]
        lum = lambda x: x[..., 2] * np.float32(0.5) + (x[..., 0] * np.float32(0.5) + x[..., 1])
        bL, dL, eL, fL, hL = (lum(x) for x in (b, d, e, f, h))
        ring = np.stack([b, d, f, h])
        mn4, mx4 = ring.min(0), ring.max(0)
        hit_min = np.nan_to_num(np.minimum(mn4, e) / (4 * mx4), nan=0.0, posinf=0.0)
        hit_max = np.nan_to_num((1 - np.maximum(mx4, e)) / (4 * mn4 - 4), nan=0.0, neginf=0.0)
        lobe = np.maximum(-limit, np.minimum(np.maximum(-hit_min, hit_max).max(-1), 0)) * con
        if denoise:
            lums = np.stack([bL, dL, eL, fL, hL])
            nz = np.abs(0.25 * (bL + dL + fL + hL) - eL) * prx_med_rcp(lums.max(0) - lums.min(0))
            lobe = lobe * (-0.5 * np.clip(nz, 0, 1) + 1)
        rcp = prx_med_rcp(4 * lobe + 1)
        return (lobe[..., None] * (b + d + h + f) + e) * rcp[..., None]


def _fsr1_selftest():
    flat = np.full((16, 16, 3), 0.37, np.float32)
    assert np.allclose(fsr1_easu(flat, 32, 32), 0.37, atol=1e-5), "EASU must preserve a flat image"
    # RCAS resolves through APrxMedRcpF1, which is only good to ~0.3%, so a flat
    # image comes back within that of itself (0.37 -> 0.3694), as on the GPU.
    assert np.allclose(fsr1_rcas(flat), 0.37, rtol=4e-3), "RCAS must preserve a flat image"
    ramp = np.repeat(np.repeat(np.linspace(0.1, 0.9, 16, dtype=np.float32)[None, :, None], 16, 0), 3, 2)
    up = fsr1_easu(ramp, 32, 32)
    assert np.all(np.diff(up[8, 2:-2, 0]) >= -1e-5), "EASU must keep a ramp monotonic"


def conv_fwd(x, W, b):
    n, c, h, w = x.shape
    o = W.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
    cols = np.ascontiguousarray(cols.transpose(0, 2, 3, 1, 4, 5)).reshape(n * h * w, c * 9)
    out = cols @ W.reshape(o, -1).T + b
    return out.reshape(n, h, w, o).transpose(0, 3, 1, 2), cols


def conv_bwd(dout, cols, xshape, W):
    n, c, h, w = xshape
    o = W.shape[0]
    d = np.ascontiguousarray(dout.transpose(0, 2, 3, 1)).reshape(-1, o)
    dW = (d.T @ cols).reshape(W.shape)
    db = d.sum(0)
    dcols = (d @ W.reshape(o, -1)).reshape(n, h, w, c, 3, 3).transpose(0, 3, 1, 2, 4, 5)
    dxp = np.zeros((n, c, h + 2, w + 2), np.float32)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + h, j:j + w] += dcols[..., i, j]
    return dxp[:, :, 1:-1, 1:-1], dW, db


def pixel_shuffle(y):
    n, c, h, w = y.shape
    return y.reshape(n, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c // 4, 2 * h, 2 * w)


def pixel_unshuffle(g):
    n, c, H, W = g.shape
    return g.reshape(n, c, H // 2, 2, W // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(n, c * 4, H // 2, W // 2)


class Net:
    def __init__(self, ch, rng, npu=False):
        # With npu=True the network is the one mlir-aie's conv2dk3 can run:
        # channel counts on the device are multiples of 8, and one hidden channel
        # per layer is spent carrying a constant that stands in for the bias
        # the kernel does not have, so ch-1 hidden channels are learned.
        self.npu = npu
        h = ch - 1 if npu else ch
        dims = [(3, h), (h, h), (h, h), (h, 12)]
        self.W = [(rng.standard_normal((o, i, 3, 3)) * math.sqrt(2 / (i * 9))).astype(np.float32) for i, o in dims]
        self.W[-1] *= 0.1
        self.b = [np.zeros(o, np.float32) for _, o in dims]

    def forward(self, x, keep=False):
        cache = []
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            y, cols = conv_fwd(x, W, b)
            if keep:
                cache.append((cols, x.shape))
            x = np.maximum(y, 0) if li < len(self.W) - 1 else y
            if keep and li < len(self.W) - 1:
                cache[-1] = cache[-1] + (y > 0,)
        return pixel_shuffle(x), cache

    def backward(self, g, cache):
        g = pixel_unshuffle(g)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for li in reversed(range(len(self.W))):
            if li < len(self.W) - 1:
                cols, xs, mask = cache[li]
                g = g * mask
            else:
                cols, xs = cache[li]
            g, gW[li], gb[li] = conv_bwd(g, cols, xs, self.W[li])
        return gW, gb

    def forward_int8(self, x, act_scales):
        """Symmetric per-layer int8 weights, int8 activations at calibrated
        scales, int32 bias -- what an AIE2 MMUL kernel would compute."""
        s_in = 1 / 127
        q = np.clip(np.round(x / s_in), -127, 127)
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            s_w = np.abs(W).max() / 127
            qW = np.clip(np.round(W / s_w), -127, 127)
            qb = np.round(b / (s_in * s_w))
            acc, _ = conv_fwd(q.astype(np.float32), qW.astype(np.float32), qb.astype(np.float32))
            real = acc * (s_in * s_w)
            if li < len(self.W) - 1:
                real = np.maximum(real, 0)
            s_in = act_scales[li]
            q = np.clip(np.round(real / s_in), -127, 127)
        return pixel_shuffle(q * s_in)

    def forward_conv2dk3(self, x, act_scales):
        """Integer semantics of conv2dk3_ui8 on AIE2: uint8 input lines, int8
        weights, int32 accumulator, out = clamp((acc + 2^(s-1)) >> s, 0, 255).
        The bias arrives as weights on a constant uint8 channel, so it is
        representable only in steps of that constant and up to 9*127*const.
        Scales are powers of two apart; the output layer is offset by 128 to
        carry a signed residual in uint8."""
        Q_CONST = 64
        s_in = 1 / 255
        q = np.clip(np.round(x / s_in), 0, 255)
        saturated_bias = 0
        n = len(self.W)
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            last = li == n - 1
            target = act_scales[li] * (127 / 255 if not last else 1.0)  # uint8 range for ReLU layers
            s_w0 = np.abs(W).max() / 127
            shift = max(0, int(round(math.log2(target / (s_in * s_w0)))))
            s_w = max(s_w0, target / (s_in * 2 ** shift))
            s_out = s_in * s_w * 2 ** shift
            qW = np.clip(np.round(W / s_w), -127, 127)
            bias_acc = b / (s_in * s_w) + (128 * 2 ** shift if last else 0)
            step = Q_CONST  # one weight unit on the constant channel
            qb = np.round(bias_acc / step)
            saturated_bias += int(np.sum(np.abs(qb) > 9 * 127))
            qb = np.clip(qb, -9 * 127, 9 * 127) * step
            acc, _ = conv_fwd(q.astype(np.float64), qW.astype(np.float64), qb.astype(np.float64))
            half = 2 ** (shift - 1) if shift else 0  # rounding_mode::positive_inf
            q = np.clip(np.floor((acc + half) / 2 ** shift), 0, 255)
            if last:
                real = (q - 128) * s_out
            s_in = s_out
        self.last_saturated_bias = saturated_bias
        return pixel_shuffle(real)

    def calibrate(self, x, pct=99.99):
        scales = []
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            y, _ = conv_fwd(x, W, b)
            x = np.maximum(y, 0) if li < len(self.W) - 1 else y
            scales.append(max(np.percentile(np.abs(x), pct), 1e-6) / 127)
        return scales


def psnr(a, b, border=8):
    a = np.clip(a, 0, 1)[border:-border, border:-border]
    b = b[border:-border, border:-border]
    return 10 * math.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12))


def quality(channels_list, steps, batch, patch, rng_seed, npu=False, save=None):
    print("\nPart 2: what a 4-layer residual 2x network buys over plain resampling")
    home = os.path.expanduser("~")
    train_paths = sorted(glob.glob(f"{home}/luxmark/scenes/hallbench/imagemap-*.png") +
                         glob.glob(f"{home}/luxmark/scenes/food/imagemap-*.png"))
    test_paths = [p for p in [f"{home}/luxmark/scenes/wallpaper/reference.png",
                              f"{home}/FastFlowLM/src/iceCream.jpg",
                              f"{home}/Janus/images/teaser.png"] if os.path.exists(p)]
    if not train_paths or not test_paths:
        print("  no images found; skipping")
        return None
    print(f"  train: {len(train_paths)} luxmark textures; test: {', '.join(os.path.basename(p) for p in test_paths)}")
    print("  degradation: 2x box downsample (a render at half resolution); PSNR on RGB, 8-px border cropped")

    rng = np.random.default_rng(rng_seed)
    crops = []
    for p in train_paths:
        img = load_rgb(p)
        for _ in range(4):
            h, w = img.shape[:2]
            ch_, cw = min(512, h // 2 * 2), min(512, w // 2 * 2)
            y0, x0 = rng.integers(0, h - ch_ + 1), rng.integers(0, w - cw + 1)
            hr, lr = downsample2(img[y0:y0 + ch_, x0:x0 + cw])
            base = resize(lr, (hr.shape[1], hr.shape[0]), "bilinear")
            crops.append((lr, hr, base))

    tests = []
    for p in test_paths:
        img = load_rgb(p)
        h, w = img.shape[:2]
        s = min(1024, h // 2 * 2, w // 2 * 2)
        y0, x0 = (h - s) // 2, (w - s) // 2
        hr, lr = downsample2(img[y0:y0 + s, x0:x0 + s])
        tests.append((os.path.basename(p), lr, hr))

    base_rows = {}
    for method in ["nearest", "bilinear", "bicubic", "lanczos"]:
        base_rows[method] = [psnr(resize(lr, (hr.shape[1], hr.shape[0]), method), hr) for _, lr, hr in tests]
    _fsr1_selftest()
    easu = [fsr1_easu(lr, hr.shape[1], hr.shape[0]) for _, lr, hr in tests]
    base_rows["FSR1 EASU"] = [psnr(u, hr) for u, (_, _, hr) in zip(easu, tests)]
    for sharp in (1.0, 0.2):
        base_rows[f"FSR1 EASU+RCAS {sharp}"] = [psnr(fsr1_rcas(u, sharp), hr) for u, (_, _, hr) in zip(easu, tests)]

    def batch_of(n):
        xs, ys, bs = [], [], []
        for _ in range(n):
            lr, hr, base = crops[rng.integers(len(crops))]
            y0, x0 = rng.integers(1, lr.shape[0] - patch - 1), rng.integers(1, lr.shape[1] - patch - 1)
            xs.append(lr[y0:y0 + patch, x0:x0 + patch])
            ys.append(hr[2 * y0:2 * (y0 + patch), 2 * x0:2 * (x0 + patch)])
            bs.append(base[2 * y0:2 * (y0 + patch), 2 * x0:2 * (x0 + patch)])
        f = lambda a: np.stack(a).transpose(0, 3, 1, 2).astype(np.float32)
        return f(xs), f(ys), f(bs)

    results = {}
    for ch in channels_list:
        if npu and ch % 8:
            print(f"  ch {ch}: conv2dk3 needs a multiple of 8, skipped")
            continue
        net = Net(ch, np.random.default_rng(rng_seed), npu=npu)
        m = [np.zeros_like(w) for w in net.W + net.b]
        v = [np.zeros_like(w) for w in net.W + net.b]
        t0 = time.time()
        for step in range(1, steps + 1):
            lr_ = 1e-3 * (0.1 ** (step / steps))
            x, y, base = batch_of(batch)
            out, cache = net.forward(x, keep=True)
            err = base + out - y
            loss = float(np.mean(err ** 2))
            gW, gb = net.backward((2 / err.size) * err, cache)
            for i, (p, g) in enumerate(zip(net.W + net.b, gW + gb)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= lr_ * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
            if step % max(1, steps // 10) == 0:
                print(f"  ch {ch}: step {step}/{steps}  train PSNR {10 * math.log10(1 / max(loss, 1e-12)):.2f} dB"
                      f"  ({time.time() - t0:.0f} s)", flush=True)
        calib_x, _, _ = batch_of(64)
        scales = net.calibrate(calib_x)
        if save:
            path = f"{save}_ch{ch}{'_npu' if npu else ''}.npz"
            np.savez(path, npu=npu, ch=ch, scales=np.array(scales, np.float64),
                     **{f"W{i}": w for i, w in enumerate(net.W)}, **{f"b{i}": b for i, b in enumerate(net.b)})
            print(f"  saved {path}")
        fl, q8, dk = [], [], []
        for _, lr, hr in tests:
            x = lr.transpose(2, 0, 1)[None]
            base = resize(lr, (hr.shape[1], hr.shape[0]), "bilinear")
            fl.append(psnr(base + net.forward(x)[0][0].transpose(1, 2, 0), hr))
            q8.append(psnr(base + net.forward_int8(x, scales)[0].transpose(1, 2, 0), hr))
            if npu:
                dk.append(psnr(base + net.forward_conv2dk3(x, scales)[0].transpose(1, 2, 0), hr))
        if npu:
            print(f"  ch {ch}: {net.last_saturated_bias} bias values saturated the constant channel")
        results[ch] = (fl, q8, dk)

    names = [n for n, _, _ in tests]
    print("\n  PSNR (dB)          " + "  ".join(f"{n[:14]:>14}" for n in names) + "      mean")
    rows = [(k, v) for k, v in base_rows.items()]
    for ch, (fl, q8, dk) in results.items():
        tag = f"ch{ch}" + ("/npu" if npu else "")
        rows.append((f"net {tag} float", fl))
        rows.append((f"net {tag} int8", q8))
        if dk:
            rows.append((f"net {tag} conv2dk3", dk))
    for name, vals in rows:
        print(f"  {name:21s}  " + "  ".join(f"{x:14.2f}" for x in vals) + f"  {np.mean(vals):8.2f}")
    return base_rows, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, nargs="+", default=[16])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget-only", action="store_true")
    ap.add_argument("--no-train", action="store_true", help="resampling and FSR1 baselines only")
    ap.add_argument("--save", help="save each trained network's float weights, biases and "
                                   "activation scales to <SAVE>_ch<N>[_npu].npz")
    ap.add_argument("--npu", action="store_true",
                    help="train the conv2dk3-runnable variant and add its integer simulation")
    a = ap.parse_args()
    print_budget(sorted(set([8, 12, 16, 24, 32] + a.channels)), [30, 60])
    if not a.budget_only:
        quality([] if a.no_train else a.channels, a.steps, a.batch, a.patch, a.seed, npu=a.npu, save=a.save)


if __name__ == "__main__":
    main()
