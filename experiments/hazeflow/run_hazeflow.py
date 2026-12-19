"""HazeFlow (ICCV 2025) training-free dehazing on the full Haze-Removal fog set.

Runs inside /data/xyh/hazeflow (code + weights + images + outputs).
Reuses DehazeFormer MCT + AOD-Net weights from /data/xyh/dehazeformer (read-only).

Methods:
  Original, DCP, AOD-Net, DehazeFormer(MCT),
  HazeFlow, HazeFlow+T1(TTA), HazeFlow+T2(DCP-fusion), HazeFlow+T4(brightness/sky),
  HazeFlow+Final(TTA+T2+T4)

Metrics: brightness mean, contrast std, Laplacian variance, saturation, FADE-style fog density.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

np.seterr(divide="ignore", invalid="ignore")

BASE = "/data/xyh/hazeflow"
HZ = os.path.join(BASE, "HazeFlow")
sys.path.insert(0, HZ)

# Stub the StyleGAN2 'op' package (fused CUDA JIT kernels) with pure-PyTorch
# fallbacks. HazeFlow's inference config uses fir=False + swish activation, so
# the fused CUDA kernels are never actually called in the forward pass; we only
# need the module imports to succeed (avoids nvcc/ninja/pkg_resources).
import types as _types

_op_stub = _types.ModuleType("op")


def _fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    rest = [1] * (input.ndim - bias.ndim - 1)
    return F.leaky_relu(input + bias.view(1, bias.shape[0], *rest), negative_slope) * scale


class _FusedLeakyReLU(torch.nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return _fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def _upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    out = input
    if len(pad) == 2:
        pad = (pad[0], pad[1], pad[0], pad[1])
    if up > 1:
        out = out.reshape(out.shape[0], out.shape[1], out.shape[2], 1, out.shape[3], 1)
        out = F.pad(out, [0, up - 1, 0, 0, 0, up - 1])
        out = out.reshape(out.shape[0], out.shape[1], out.shape[2] * up, out.shape[3] * up)
    out = F.pad(out, [pad[0], pad[1], pad[2], pad[3]])
    k = kernel.to(input.dtype)
    if k.ndim == 1:
        k = torch.outer(k, k)
    k = k[None, None, :, :]
    out = F.conv2d(out, k.expand(out.shape[1], -1, -1, -1), groups=out.shape[1])
    if down > 1:
        out = out[:, :, ::down, ::down]
    return out


_op_stub.fused_leaky_relu = _fused_leaky_relu
_op_stub.FusedLeakyReLU = _FusedLeakyReLU
_op_stub.upfirdn2d = _upfirdn2d
sys.modules["op"] = _op_stub

from configs.rectified_flow.cifar10_rf_gaussian import get_config  # noqa: E402
from models.hazeflow import HazeFlow  # noqa: E402
from models.ema import ExponentialMovingAverage  # noqa: E402
from reflow.utils import get_dcp_t  # noqa: E402

CKPT = os.path.join(BASE, "weights", "hazeflow_slim.pth")
IMAGES = os.path.join(BASE, "images")
OUT = os.path.join(BASE, "output")

# DehazeFormer MCT (reuse)
DF_DEMO = "/data/xyh/dehazeformer/repo/Demo"
DF_WEIGHT = "/data/xyh/dehazeformer/weights/dehazeformer.pth"
AOD_WEIGHT = "/data/xyh/dehazeformer/weights/dehazer.pth"

FOGGY = [
    "FoggyKiss.jpg", "Foggy_Day_in_Brussels_by_BenHeine.jpg", "Haze.jpg",
    "fishers.jpg", "foggy-forest.jpg", "foggy-school-morning.jpg",
    "foggyHouse.jpg", "foggy_bench.jpg", "foggy_morning_bills.jpg",
    "foggy_oaks.jpg", "marin-headlands-bridge.jpg",
    "meadows-foggy-smokey-sunbeams.jpg", "tiananmen1.png", "trees.png",
    "trees_foggy.jpg", "wolf.jpg",
]


# --------------------------------------------------------------------------
# DCP (transmission + full dehaze), guided filter
# --------------------------------------------------------------------------
def guided_filter(i, p, radius=40, eps=1e-3):
    i = i.astype(np.float32)
    p = p.astype(np.float32)
    ksize = (radius * 2 + 1, radius * 2 + 1)
    mean_i = cv2.boxFilter(i, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_ii = cv2.boxFilter(i * i, -1, ksize)
    mean_ip = cv2.boxFilter(i * p, -1, ksize)
    var_i = mean_ii - mean_i * mean_i
    cov_ip = mean_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return mean_a * i + mean_b


def dcp_transmission(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = get_dcp_t(rgb, return_A=False, A1=False)
    return np.nan_to_num(t, nan=0.5, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def dcp_dehaze(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    A, t = get_dcp_t(rgb, return_A=True, A1=False)
    A = np.nan_to_num(A, nan=0.5, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    t = np.nan_to_num(t, nan=0.5, posinf=1.0, neginf=0.0).clip(0.1, 1.0)[..., None]
    J = (rgb - A[None, None, :]) / t + A[None, None, :]
    J = np.clip(J, 0, 1)
    return cv2.cvtColor((J * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# AOD-Net (tiny CNN)
# --------------------------------------------------------------------------
class AODnet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = torch.nn.ReLU(inplace=True)
        self.e_conv1 = torch.nn.Conv2d(3, 3, 1, 1, 0, bias=True)
        self.e_conv2 = torch.nn.Conv2d(3, 3, 3, 1, 1, bias=True)
        self.e_conv3 = torch.nn.Conv2d(6, 3, 5, 1, 2, bias=True)
        self.e_conv4 = torch.nn.Conv2d(6, 3, 7, 1, 3, bias=True)
        self.e_conv5 = torch.nn.Conv2d(12, 3, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(torch.cat((x1, x2), 1)))
        x4 = self.relu(self.e_conv4(torch.cat((x2, x3), 1)))
        x5 = self.relu(self.e_conv5(torch.cat((x1, x2, x3, x4), 1)))
        return self.relu((x5 * x) - x5 + 1)


def load_aodnet(device):
    net = AODnet().to(device)
    state = torch.load(AOD_WEIGHT, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
        net.load_state_dict(state, strict=False)
    net.eval()
    return net


def aodnet_dehaze(net, img_bgr, device):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = net(t).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# DehazeFormer MCT (reuse from /data/xyh/dehazeformer)
# --------------------------------------------------------------------------
def load_mct(device):
    # Load DehazeFormer MCT from the existing demo model file via importlib
    # (avoids the "models" package name colliding with HazeFlow's own models/).
    spec = importlib.util.spec_from_file_location(
        "dehazeformer_mct", os.path.join(DF_DEMO, "models", "dehazeformer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    MCT = mod.MCT

    def get_coord(self, x):
        B, _, H, W = x.size()
        dev = x.device
        ch, cw = torch.meshgrid(
            [torch.linspace(-1, 1, H, device=dev),
             torch.linspace(-1, 1, W, device=dev)], indexing="ij")
        ch = ch.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        cw = cw.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        return cw.detach(), ch.detach()

    MCT.get_coord = get_coord
    net = MCT()
    state = torch.load(DF_WEIGHT, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    net.load_state_dict(state)
    net.to(device).eval()
    return net


def mct_dehaze(net, img_bgr, device):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    x = x * 2.0 - 1.0
    with torch.no_grad():
        out = net(x)
    out = out.clamp(-1, 1).squeeze(0) * 0.5 + 0.5
    rgb = (out.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# HazeFlow
# --------------------------------------------------------------------------
def load_hazeflow(device):
    config = get_config()
    config.device = torch.device(device)
    config.world_size = 1
    model = HazeFlow(config).to(device)
    ema = ExponentialMovingAverage(model.parameters(), decay=config.model.ema_rate)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[HazeFlow] load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing keys:", missing[:8])
    ema.load_state_dict(ckpt["ema"])
    ema.copy_to(model.parameters())
    model.eval()
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[HazeFlow] params={nparam/1e6:.2f}M  step={ckpt.get('step')}")
    return model


def hazeflow_dehaze(model, img_bgr, device):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    h, w = x.shape[2], x.shape[3]
    H = ((h + 127) // 128) * 128
    W = ((w + 127) // 128) * 128
    x = F.pad(x, (0, W - w, 0, H - h), "reflect")
    big = (H * W) > (1600 * 1600)
    if big:
        x = F.interpolate(x, (H // 2, W // 2), mode="bilinear", align_corners=False)
    t = get_dcp_t(x.squeeze(0).permute(1, 2, 0).cpu().numpy(), A1=False)
    t = np.nan_to_num(t, nan=0.5, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    t = torch.from_numpy(t)[None, None, :, :].float().to(device)
    t = torch.ones(1, device=device) * t
    with torch.no_grad():
        pred, pred_t = model(x=x, time_cond=t * 999, use_refine=True)
    out = (x + pred * (1.0 - pred_t)).clamp(0.0, 1.0)
    if big:
        out = F.interpolate(out, (H, W), mode="bilinear", align_corners=False)
    out = out[:, :, :h, :w]
    out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((out_np * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def hazeflow_tta(model, img_bgr, device):
    h, w = img_bgr.shape[:2]
    outs = []
    for scale in (1.0, 0.75):
        if abs(scale - 1.0) < 1e-6:
            img = img_bgr
        else:
            img = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_LINEAR)
        for flip in (False, True):
            x = cv2.flip(img, 1) if flip else img
            o = hazeflow_dehaze(model, x, device)
            if flip:
                o = cv2.flip(o, 1)
            if img is not img_bgr:
                o = cv2.resize(o, (w, h), interpolation=cv2.INTER_LINEAR)
            outs.append(o.astype(np.float32))
    return np.clip(np.mean(outs, axis=0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Tricks
# --------------------------------------------------------------------------
def trick2_dcp_fusion(hf_bgr, img_bgr):
    dcp = dcp_dehaze(img_bgr)
    t = dcp_transmission(img_bgr)
    m = 1.0 - t  # haze density
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    m = guided_filter(gray, m, radius=40, eps=1e-3)
    m = np.clip(m, 0.0, 1.0)[..., None]
    fused = m * dcp.astype(np.float32) + (1.0 - m) * hf_bgr.astype(np.float32)
    return np.clip(fused, 0, 255).astype(np.uint8)


def trick4(out_bgr, inp_bgr, gain_clip=(0.75, 1.35), sky_keep=0.5):
    out = out_bgr.astype(np.float32) / 255.0
    inp = inp_bgr.astype(np.float32) / 255.0
    # 1) brightness / white-balance preservation: mild per-channel mean match
    in_mean = inp.reshape(-1, 3).mean(axis=0)
    out_mean = out.reshape(-1, 3).mean(axis=0)
    gain = np.clip(in_mean / (out_mean + 1e-6), gain_clip[0], gain_clip[1])
    out = out * gain[None, None, :]
    # 2) sky / bright-region protection
    hsv = cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    V = hsv[..., 2] / 255.0
    S = hsv[..., 1] / 255.0
    sky = ((V > 0.72) & (S < 0.4)).astype(np.float32)
    sky = cv2.GaussianBlur(sky, (0, 0), 15.0)
    out = out * (1.0 - sky * sky_keep)[..., None] + inp * (sky * sky_keep)[..., None]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    saturation = float(hsv[..., 1].mean())
    t = dcp_transmission(img_bgr)
    fade = float(np.clip(1.0 - t, 0, 1).mean())
    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "lap_var": round(lap_var, 2),
        "saturation": round(saturation, 2),
        "fade": round(fade, 4),
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _label(img, text, w=440):
    h0, w0 = img.shape[:2]
    rh = int(round(w * h0 / w0))
    img = cv2.resize(img, (w, rh), interpolation=cv2.INTER_AREA)
    bar = np.full((30, w, 3), 18, dtype=np.uint8)
    cv2.putText(bar, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def make_panel(panels, out_path, w=440, cols=3):
    labeled = [_label(img, t, w) for t, img in panels]
    rows = (len(labeled) + cols - 1) // cols
    while len(labeled) < rows * cols:
        labeled.append(np.full_like(labeled[0], 18))
    row_imgs = []
    for r in range(rows):
        row_imgs.append(np.hstack(labeled[r * cols:(r + 1) * cols]))
    fig = np.vstack(row_imgs)
    cv2.imwrite(out_path, fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="limit images (debug)")
    ap.add_argument("--skip-hazeflow", action="store_true")
    args = ap.parse_args()

    device = args.device
    if device == "cuda":
        assert torch.cuda.is_available(), "cuda not available"
    os.makedirs(OUT, exist_ok=True)

    names = FOGGY
    if args.limit:
        names = names[: args.limit]

    # --- load models ---
    print("loading HazeFlow ...")
    hf_model = load_hazeflow(device)
    print("loading DehazeFormer MCT ...")
    mct = load_mct(device)
    print("loading AOD-Net ...")
    aod = load_aodnet(device)

    # warmup
    dummy = np.zeros((256, 256, 3), dtype=np.uint8)
    with torch.no_grad():
        hazeflow_dehaze(hf_model, dummy, device)
        mct_dehaze(mct, dummy, device)
        aodnet_dehaze(aod, dummy, device)
    if device == "cuda":
        torch.cuda.synchronize()

    methods = [
        "original", "dcp", "aodnet", "dehazeformer",
        "hazeflow", "hazeflow_t1", "hazeflow_t2", "hazeflow_t4", "hazeflow_final",
    ]
    metrics_rows = []
    timing_rows = []
    panels_dir = os.path.join(OUT, "panels")
    per_dir = os.path.join(OUT, "per_method")
    os.makedirs(panels_dir, exist_ok=True)
    os.makedirs(per_dir, exist_ok=True)

    for name in names:
        stem = os.path.splitext(name)[0]
        path = os.path.join(IMAGES, name)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] cannot read {name}")
            continue
        print(f"== {name}  ({img.shape[1]}x{img.shape[0]}) ==")

        results = {}
        # baselines
        results["original"] = img.copy()
        t0 = time.time(); results["dcp"] = dcp_dehaze(img); t_dcp = time.time() - t0
        t0 = time.time(); results["aodnet"] = aodnet_dehaze(aod, img, device); t_aod = time.time() - t0
        if device == "cuda": torch.cuda.synchronize(); t_aod = time.time() - t0
        t0 = time.time(); results["dehazeformer"] = mct_dehaze(mct, img, device); t_df = time.time() - t0
        if device == "cuda": torch.cuda.synchronize(); t_df = time.time() - t0

        # HazeFlow + tricks
        t0 = time.time(); hf = hazeflow_dehaze(hf_model, img, device); t_hf = time.time() - t0
        if device == "cuda": torch.cuda.synchronize(); t_hf = time.time() - t0
        results["hazeflow"] = hf

        t0 = time.time(); hf_t1 = hazeflow_tta(hf_model, img, device); t_t1 = time.time() - t0
        if device == "cuda": torch.cuda.synchronize(); t_t1 = time.time() - t0
        results["hazeflow_t1"] = hf_t1

        t0 = time.time(); hf_t2 = trick2_dcp_fusion(hf, img); t_t2 = time.time() - t0
        results["hazeflow_t2"] = hf_t2

        t0 = time.time(); hf_t4 = trick4(hf, img); t_t4 = time.time() - t0
        results["hazeflow_t4"] = hf_t4

        t0 = time.time()
        final = trick2_dcp_fusion(hf_t1, img)
        final = trick4(final, img)
        t_final = time.time() - t0
        results["hazeflow_final"] = final

        # save per-method outputs
        for m, arr in results.items():
            cv2.imwrite(os.path.join(per_dir, f"{stem}_{m}.png"), arr)

        # metrics
        for m in methods:
            row = {"image": name, "method": m}
            row.update(metrics(results[m]))
            metrics_rows.append(row)

        # timing (per image)
        timing_rows.append([name, "DCP", f"{t_dcp:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "AOD-Net", f"{t_aod:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "DehazeFormer", f"{t_df:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "HazeFlow", f"{t_hf:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "HazeFlow+T1", f"{t_t1:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "HazeFlow+T2", f"{t_hf + t_t2:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "HazeFlow+T4", f"{t_hf + t_t4:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "HazeFlow+Final", f"{t_t1 + t_final:.3f}", f"{img.shape[1]}x{img.shape[0]}"])

        # per-image comparison panel
        panels = [
            ("Original", results["original"]),
            ("DCP", results["dcp"]),
            ("AOD-Net", results["aodnet"]),
            ("DehazeFormer", results["dehazeformer"]),
            ("HazeFlow", results["hazeflow"]),
            ("HazeFlow+T1", results["hazeflow_t1"]),
            ("HazeFlow+T2", results["hazeflow_t2"]),
            ("HazeFlow+T4", results["hazeflow_t4"]),
            ("HazeFlow+Final", results["hazeflow_final"]),
        ]
        make_panel(panels, os.path.join(panels_dir, f"{stem}_compare.png"))

    # --- overall montage: Original vs HazeFlow+Final for all 16 ---
    montage = []
    for name in names:
        stem = os.path.splitext(name)[0]
        orig = cv2.imread(os.path.join(per_dir, f"{stem}_original.png"))
        fin = cv2.imread(os.path.join(per_dir, f"{stem}_hazeflow_final.png"))
        pair = np.hstack([_label(orig, f"{stem} (orig)", 300),
                          _label(fin, f"{stem} (HazeFlow+Final)", 300)])
        montage.append(pair)
    montage_fig = np.vstack(montage)
    cv2.imwrite(os.path.join(OUT, "overview_montage.png"), montage_fig)

    # --- write CSVs ---
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "method", "brightness", "contrast",
                                          "lap_var", "saturation", "fade"])
        w.writeheader()
        w.writerows(metrics_rows)
    with open(os.path.join(OUT, "timing.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "method", "seconds", "resolution"])
        w.writerows(timing_rows)

    # summary: average metrics per method (majority-vote direction)
    agg = {}
    for r in metrics_rows:
        agg.setdefault(r["method"], {k: [] for k in
                     ["brightness", "contrast", "lap_var", "saturation", "fade"]})
        for k in agg[r["method"]]:
            agg[r["method"]][k].append(r[k])
    summary = {m: {k: round(float(np.mean(v)), 3) for k, v in d.items()}
               for m, d in agg.items()}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("=== SUMMARY (mean) ===")
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
