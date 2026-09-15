#!/usr/bin/env python3
"""TODO step 4: turn a trained upscaler (upscaler_budget.py --npu --save) into
the integer network mlir-aie's conv2dk3 runs, and a bit-exact reference of it.

What deploys, per layer (all conv2dk3_ui8: uint8 in, int8 weights, uint8 out):
  out = clamp((acc + 2^(shift-1)) >> shift, 0, 255)
  acc = sum over 3x3 taps and input channels of in * w, zero border.
Channel counts are multiples of 8. conv2dk3 has no bias, so the last input
channel of every layer holds a constant, and each output channel's bias is a
weight on that channel's *centre* tap -- the only tap no border removes. The
hidden layers pass the constant on in their own last channel. The output layer
adds 128 the same way, to carry the signed residual in uint8.

Line layout (from the kernel): a row of C channels and width W is stored as
[C/8 blocks][W pixels][8 channels]; outputs likewise.

  python3 kernel/upscaler_export.py WEIGHTS.npz OUTDIR [--width 32] [--height 64]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import upscaler_budget as ub  # noqa: E402

Q_IN_CONST = 255


def conv2dk3_ref(q, wts, cin, cout, shift, border="zero"):
    """Bit-exact conv2dk3_ui8 over a whole frame. q: (C, H, W) uint8-valued.
    wts: flat int8 in the kernel's layout. border: 'zero' (vector path) or
    'replicate_lr' (the scalar path replicates left and right)."""
    # [oc/8][ic/8][ky][kx][ic%8][oc%8] -> (oc, ic, ky, kx)
    W4 = wts.reshape(cout // 8, cin // 8, 3, 3, 8, 8).transpose(0, 5, 1, 4, 2, 3).reshape(cout, cin, 3, 3)
    x = q.astype(np.float64)
    C, H, Wd = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    if border == "replicate_lr":
        xp[:, :, 0] = xp[:, :, 1]
        xp[:, :, -1] = xp[:, :, -2]
    acc = np.zeros((cout, H, Wd), np.float64)
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, ky:ky + H, kx:kx + Wd]
            acc += np.einsum("oc,chw->ohw", W4[:, :, ky, kx].astype(np.float64), patch)
    half = 2 ** (shift - 1) if shift > 0 else 0
    return np.clip(np.floor((acc + half) / 2 ** shift), 0, 255)


def to_lines(q):
    """(C, H, W) -> (H, C*W) in the kernel's [C/8][W][8] row layout."""
    C, H, W = q.shape
    return q.reshape(C // 8, 8, H, W).transpose(2, 0, 3, 1).reshape(H, C * W).astype(np.uint8)


def from_lines(lines, C, W):
    """(H, C*W) row layout -> (C, H, W)."""
    H = lines.shape[0]
    return lines.reshape(H, C // 8, W, 8).transpose(1, 3, 0, 2).reshape(C, H, W)


def export(npz):
    d = np.load(npz)
    assert bool(d["npu"]), "export needs a network trained with --npu"
    ch = int(d["ch"])
    Ws = [d[f"W{i}"].astype(np.float64) for i in range(4)]
    bs = [d[f"b{i}"].astype(np.float64) for i in range(4)]
    scales = [float(x) for x in d["scales"]]

    # Each layer's output scale is its calibrated target, so the input scale of
    # every layer is fixed before any shift is chosen.
    targets = [scales[li] * (1.0 if li == 3 else 127 / 255) for li in range(4)]
    s_ins = [1 / 255] + targets[:3]
    shifts = [max(0, int(math.floor(math.log2(targets[li] / (s_ins[li] * np.abs(Ws[li]).max() / 127)))))
              for li in range(4)]

    def plan(li, shift):
        s_w = targets[li] / (s_ins[li] * 2 ** shift)
        bias_acc = bs[li] / (s_ins[li] * s_w) + (128 * 2 ** shift if li == 3 else 0)
        need = max(1, int(math.ceil(np.abs(bias_acc).max() / 127)))
        return s_w, bias_acc, need

    # The constant a layer sees must cover its own biases (127 steps of it) and
    # be large enough to carry forward: a carrier weight of at most 127 turns q
    # into (q * 127) >> shift, so a layer feeding one that needs r must see at
    # least ceil(r * 2^shift / 127). Requirements are propagated backwards, and
    # wherever one exceeds uint8 that layer's weights are made coarser.
    while True:
        plans = [plan(li, shifts[li]) for li in range(4)]
        req = [0] * 4
        req[3] = plans[3][2]
        for li in (2, 1, 0):
            req[li] = max(plans[li][2], int(math.ceil(req[li + 1] * 2 ** shifts[li] / 127)))
        over = [li for li in range(4) if req[li] > 255]
        if not over:
            break
        li = max(over)
        if shifts[li] == 0:
            sys.exit(f"layer {li}: bias cannot be carried by a uint8 constant even at shift 0")
        shifts[li] -= 1

    layers = []
    q_const = req[0]
    for li in range(4):
        W = Ws[li]
        s_w, bias_acc, _ = plans[li]
        shift, last = shifts[li], li == 3
        n_out, n_in = W.shape[0], W.shape[1]
        cin = 8 if li == 0 else ch
        cout = 16 if last else ch
        wb = np.round(bias_acc / q_const)
        assert np.all(np.abs(wb) <= 127), "constant does not cover the bias"
        full = np.zeros((cout, cin, 3, 3))
        full[:n_out, :n_in] = np.clip(np.round(W / s_w), -127, 127)
        full[:n_out, cin - 1, 1, 1] = wb
        q_const_out = None
        if not last:
            half = 2 ** (shift - 1) if shift else 0
            wc = int(math.ceil(req[li + 1] * 2 ** shift / q_const))
            assert 1 <= wc <= 127, wc
            while wc > 1 and (q_const * wc + half) >> shift > 255 and (q_const * (wc - 1) + half) >> shift >= req[li + 1]:
                wc -= 1
            full[cout - 1, cin - 1, 1, 1] = wc
            q_const_out = (q_const * wc + half) >> shift
            assert req[li + 1] <= q_const_out <= 255, (q_const_out, req[li + 1])
        # (oc, ic, ky, kx) -> [oc/8][ic/8][ky][kx][ic%8][oc%8]
        wts = full.reshape(cout // 8, 8, cin // 8, 8, 3, 3).transpose(0, 2, 4, 5, 3, 1).reshape(-1).astype(np.int8)
        layers.append(dict(cin=cin, cout=cout, shift=shift, n_out=n_out, s_out=s_ins[li] * s_w * 2 ** shift,
                           q_const_in=q_const, q_const_out=q_const_out, wts=wts))
        print(f"  layer {li}: {cin}->{cout} ch, shift {shift}, constant {q_const}"
              f"{' -> ' + str(q_const_out) if q_const_out is not None else ''}, "
              f"bias step {q_const / 2 ** shift:.3f} output levels")
        if q_const_out is not None:
            q_const = q_const_out
    layers[0]["q_in_const"] = req[0]
    return ch, layers


def run_integer(layers, lr, border="zero"):
    """lr: (H, W, 3) float in [0,1]. Returns the residual (3, 2H, 2W) and the
    uint8 output of the last layer."""
    H, W, _ = lr.shape
    q = np.zeros((8, H, W))
    q[:3] = np.clip(np.round(lr.transpose(2, 0, 1) * 255), 0, 255)
    q[7] = layers[0]["q_in_const"]
    for L in layers:
        q = conv2dk3_ref(q, L["wts"], L["cin"], L["cout"], L["shift"], border)
    last = layers[-1]
    real = (q[:12] - 128) * last["s_out"]
    return ub.pixel_shuffle(real[None])[0], q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("outdir")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--border", default="zero", choices=["zero", "replicate_lr"])
    ap.add_argument("--no-eval", action="store_true", help="skip the PSNR check; only write test vectors")
    ap.add_argument("--frame", type=int, nargs=2, metavar=("W", "H"),
                    help="also write a W x H LR frame (frame_rgb.bin, H*W*3 uint8) and the reference output for "
                         "all of it (frame_ref.bin, 16*H*W uint8, channel-planar)")
    a = ap.parse_args()
    ch, layers = export(a.weights)

    # Check the deployed network is still the trained one: PSNR on the test images.
    home = os.path.expanduser("~")
    tests = [p for p in [f"{home}/luxmark/scenes/wallpaper/reference.png", f"{home}/FastFlowLM/src/iceCream.jpg",
                         f"{home}/Janus/images/teaser.png"] if os.path.exists(p)]
    rows = []
    first_lr = None
    for p in (tests[:1] if a.no_eval else tests):
        img = ub.load_rgb(p)
        h, w = img.shape[:2]
        s = min(1024, h // 2 * 2, w // 2 * 2)
        hr, lr = ub.downsample2(img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s])
        first_lr = lr if first_lr is None else first_lr
        if a.no_eval:
            continue
        base = ub.resize(lr, (hr.shape[1], hr.shape[0]), "bilinear")
        res, _ = run_integer(layers, lr, a.border)
        rows.append(ub.psnr(base + res.transpose(1, 2, 0), hr))
    if rows:
        print("  deployed integer network PSNR: " + "  ".join(f"{x:.2f}" for x in rows) + f"   mean {np.mean(rows):.2f} dB")

    # Test content: the first test image, mirror-tiled up to whatever the strip
    # and the frame need. It only has to be image-like.
    need_h = max(a.height, a.frame[1] if a.frame else 0)
    need_w = max(a.width, a.frame[0] if a.frame else 0)
    tile = np.concatenate([first_lr, first_lr[::-1]], 0)
    tile = np.concatenate([tile, tile[:, ::-1]], 1)
    source = np.tile(tile, (math.ceil(need_h / tile.shape[0]), math.ceil(need_w / tile.shape[1]), 1))[:need_h, :need_w]

    # Device test vector: a strip through all four layers.
    os.makedirs(a.outdir, exist_ok=True)
    strip = source[:a.height, :a.width]
    _, out_q = run_integer(layers, strip, a.border)
    q_in = np.zeros((8, a.height, a.width))
    q_in[:3] = np.clip(np.round(strip.transpose(2, 0, 1) * 255), 0, 255)
    q_in[7] = layers[0]["q_in_const"]
    to_lines(q_in).tofile(os.path.join(a.outdir, "test_in.bin"))
    to_lines(out_q).tofile(os.path.join(a.outdir, "test_out.bin"))
    assert np.array_equal(from_lines(to_lines(out_q), 16, a.width), out_q), "line layout round trip"
    for L in layers:  # weight layout round trip against the reference's unpacking
        Wt = L["wts"].reshape(L["cout"] // 8, L["cin"] // 8, 3, 3, 8, 8).transpose(0, 5, 1, 4, 2, 3)
        repacked = Wt.reshape(L["cout"] // 8, 8, L["cin"] // 8, 8, 3, 3).transpose(0, 2, 4, 5, 3, 1).reshape(-1)
        assert np.array_equal(repacked, L["wts"]), "weight layout round trip"
    if a.frame:
        fw, fh = a.frame
        frame = source[:fh, :fw]
        rgb = np.clip(np.round(frame * 255), 0, 255).astype(np.uint8)
        _, fq = run_integer(layers, rgb.astype(np.float64) / 255, a.border)
        rgb.tofile(os.path.join(a.outdir, "frame_rgb.bin"))
        fq.astype(np.uint8).tofile(os.path.join(a.outdir, "frame_ref.bin"))
        # A second, mirrored frame with its own reference -- the network is not
        # mirror-symmetric, so alternating the two shows up stale data.
        rgb2 = np.ascontiguousarray(rgb[:, ::-1])
        _, fq2 = run_integer(layers, rgb2.astype(np.float64) / 255, a.border)
        rgb2.tofile(os.path.join(a.outdir, "frame_rgb2.bin"))
        fq2.astype(np.uint8).tofile(os.path.join(a.outdir, "frame_ref2.bin"))
        print(f"  wrote frame_rgb[2].bin and frame_ref[2].bin for a {fw}x{fh} frame and its mirror")
    meta = dict(channels=ch, width=a.width, height=a.height, border=a.border, psnr=rows,
                frame=a.frame, q_in_const=layers[0]["q_in_const"],
                layers=[{k: v for k, v in L.items() if k != "wts"} for L in layers])
    for i, L in enumerate(layers):
        L["wts"].tofile(os.path.join(a.outdir, f"L{i}_wts.bin"))
    with open(os.path.join(a.outdir, "net.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  wrote {a.outdir}: net.json, L0-3_wts.bin, test_in.bin ({a.width}x{a.height}x8), test_out.bin")


if __name__ == "__main__":
    main()
