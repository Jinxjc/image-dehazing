"""DehazeFormer (MCT) dehazing pipeline: original / TTA / Trick C + DCP & AOD-Net baselines.

Runs entirely inside /data/xyh/dehazeformer. Produces per-method outputs, a
comparison figure and a timing/metric table.
"""
import os
import sys
import time
import argparse
import csv

import numpy as np
import cv2
import torch
import torch.nn.functional as F

BASE = "/data/xyh/dehazeformer"
REPO_DEMO = os.path.join(BASE, "repo", "Demo")
sys.path.insert(0, REPO_DEMO)
sys.path.insert(0, os.path.join(BASE, "scripts"))

from models.dehazeformer import MCT  # noqa: E402
from dcp import dark_channel_prior  # noqa: E402
from aodnet import load_aodnet, aodnet_dehaze  # noqa: E402

MCT_WEIGHT = os.path.join(BASE, "weights", "dehazeformer.pth")
AOD_WEIGHT = os.path.join(BASE, "weights", "dehazer.pth")


# ----------------------------------------------------------------------------
# guided filter (grayscale, float32) - for Trick C detail injection
# ----------------------------------------------------------------------------
def guided_filter(i, p, radius=8, eps=1e-4):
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


# ----------------------------------------------------------------------------
# MCT model (device-aware coord patch for GPU)
# ----------------------------------------------------------------------------
def _patch_mct_get_coord():
    def get_coord(self, x):
        B, _, H, W = x.size()
        dev = x.device
        coordh, coordw = torch.meshgrid(
            [torch.linspace(-1, 1, H, device=dev),
             torch.linspace(-1, 1, W, device=dev)],
            indexing="ij")
        coordh = coordh.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        coordw = coordw.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1)
        return coordw.detach(), coordh.detach()

    MCT.get_coord = get_coord


def load_mct(device):
    _patch_mct_get_coord()
    net = MCT()
    state = torch.load(MCT_WEIGHT, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    net.load_state_dict(state)
    net.to(device).eval()
    return net


def bgr_to_input(bgr, device):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    return x * 2.0 - 1.0


def output_to_bgr(out):
    out = out.clamp(-1, 1).squeeze(0) * 0.5 + 0.5
    rgb = (out.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def dehaze_original(net, x):
    with torch.no_grad():
        return net(x)


def dehaze_tta(net, x):
    _, _, H, W = x.shape
    outs = []
    with torch.no_grad():
        for scale in (1.0, 0.75):
            for flip in (False, True):
                x2 = x
                if scale != 1.0:
                    x2 = F.interpolate(x2, scale_factor=scale, mode="area")
                if flip:
                    x2 = torch.flip(x2, dims=[3])
                out = net(x2)
                if scale != 1.0:
                    out = F.interpolate(out, size=(H, W), mode="bicubic",
                                        align_corners=False)
                if flip:
                    out = torch.flip(out, dims=[3])
                outs.append(out)
    stacked = torch.stack(outs, dim=0)
    return stacked.median(dim=0).values


def trick_c(orig_bgr, dl_bgr, alpha=0.35, radius=8, eps=1e-4,
            gamma=0.98, wb_blend=0.5):
    """Guided-filter detail re-injection + light gray-world / gamma correction."""
    I = orig_bgr.astype(np.float32) / 255.0
    J = dl_bgr.astype(np.float32) / 255.0
    for c in range(3):
        guide = I[..., c]
        base = guided_filter(guide, guide, radius=radius, eps=eps)
        detail = guide - base
        J[..., c] = J[..., c] + alpha * detail
    # light gray-world white balance (blended to stay mild)
    means = J.reshape(-1, 3).mean(axis=0)
    g = float(means.mean())
    Jw = J * (g / (means + 1e-6))
    J = (1.0 - wb_blend) * J + wb_blend * Jw
    J = np.clip(J, 0.0, 1.0)
    J = np.power(J, gamma)
    J = np.clip(J, 0.0, 1.0)
    return (J * 255.0 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# comparison figure (cv2, English labels)
# ----------------------------------------------------------------------------
def _label(img, text, w=520):
    h0, w0 = img.shape[:2]
    rh = int(round(w * h0 / w0))
    img = cv2.resize(img, (w, rh), interpolation=cv2.INTER_AREA)
    bar = np.full((34, w, 3), 20, dtype=np.uint8)
    cv2.putText(bar, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def make_figure(panels, out_path, w=520):
    labeled = [_label(img, t, w) for t, img in panels]
    # 3 columns x ceil(n/3) rows
    cols = 3
    rows = (len(labeled) + cols - 1) // cols
    while len(labeled) < rows * cols:
        labeled.append(np.full_like(labeled[0], 20))
    row_imgs = []
    for r in range(rows):
        row_imgs.append(np.hstack(labeled[r * cols:(r + 1) * cols]))
    fig = np.vstack(row_imgs)
    cv2.imwrite(out_path, fig)
    return out_path


# ----------------------------------------------------------------------------
def psnr_ssim(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mse = np.mean((a - b) ** 2)
    psnr = 10.0 * np.log10(255.0 ** 2 / (mse + 1e-9))
    # SSIM (simple window)
    from scipy.ndimage import uniform_filter
    def _ssim_ch(x, y):
        ux = uniform_filter(x, 11)
        uy = uniform_filter(y, 11)
        uxx = uniform_filter(x * x, 11)
        uyy = uniform_filter(y * y, 11)
        uxy = uniform_filter(x * y, 11)
        vx = uxx - ux * ux
        vy = uyy - uy * uy
        vxy = uxy - ux * uy
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / \
            ((ux * ux + uy * uy + c1) * (vx + vy + c2))
        return s.mean()
    ch = [np.mean([_ssim_ch(a[..., i], b[..., i]) for i in range(3)])]
    return psnr, float(ch[0])


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--images", nargs="*",
                    default=[os.path.join(BASE, "input", "foggy_bench.jpg")])
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "cuda":
        torch.cuda.set_device(0)

    out_dir = os.path.join(BASE, "output")
    os.makedirs(out_dir, exist_ok=True)

    print("loading MCT (DehazeFormer) ...")
    net = load_mct(device)
    nparam = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"MCT params: {nparam:.2f} M")

    print("loading AOD-Net ...")
    aod_model, aod_device = load_aodnet(AOD_WEIGHT, device)

    print("warm-up ...")
    with torch.no_grad():
        net(torch.zeros(1, 3, 256, 256, device=device))
        aod_model(torch.zeros(1, 3, 256, 256, device=aod_device))
    if device == "cuda":
        torch.cuda.synchronize()

    timing_rows = []
    for img_path in args.images:
        name = os.path.splitext(os.path.basename(img_path))[0]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"skip missing {img_path}")
            continue
        print(f"== processing {name}  ({img.shape[1]}x{img.shape[0]}) ==")

        # 0) original (copy)
        orig = img.copy()

        # 1) DCP
        t0 = time.time()
        dcp_out = dark_channel_prior(img)
        t_dcp = time.time() - t0

        # 2) AOD-Net
        t0 = time.time()
        aod_out = aodnet_dehaze(img, model=aod_model, device=aod_device)
        t_aod = time.time() - t0

        # 3) DehazeFormer (original)
        x = bgr_to_input(img, device)
        t0 = time.time()
        out = dehaze_original(net, x)
        if device == "cuda":
            torch.cuda.synchronize()
        t_df = time.time() - t0
        df_out = output_to_bgr(out)

        # 4) Trick A: TTA
        t0 = time.time()
        out_tta = dehaze_tta(net, x)
        if device == "cuda":
            torch.cuda.synchronize()
        t_tta = time.time() - t0
        tta_out = output_to_bgr(out_tta)

        # 5) Trick C: guided-filter detail + color correction (on DehazeFormer)
        t0 = time.time()
        trickc_out = trick_c(img, df_out)
        t_tc = time.time() - t0

        # save panels
        cv2.imwrite(os.path.join(out_dir, f"{name}_original.png"), orig)
        cv2.imwrite(os.path.join(out_dir, f"{name}_dcp.png"), dcp_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_aodnet.png"), aod_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_dehazeformer.png"), df_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_tta.png"), tta_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_trickc.png"), trickc_out)

        timing_rows.append([name, "DCP", f"{t_dcp:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "AOD-Net", f"{t_aod:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "DehazeFormer", f"{t_df:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "DehazeFormer+TTA", f"{t_tta:.3f}", f"{img.shape[1]}x{img.shape[0]}"])
        timing_rows.append([name, "DehazeFormer+TrickC", f"{t_df + t_tc:.3f}", f"{img.shape[1]}x{img.shape[0]}"])

        # comparison figure
        panels = [
            ("Original", orig),
            ("DCP", dcp_out),
            ("AOD-Net", aod_out),
            ("DehazeFormer", df_out),
            ("DehazeFormer+TTA", tta_out),
            ("DehazeFormer+TrickC", trickc_out),
        ]
        make_figure(panels, os.path.join(out_dir, f"{name}_compare.png"))
        print(f"  DCP {t_dcp:.3f}s | AOD {t_aod:.3f}s | DF {t_df:.3f}s | TTA {t_tta:.3f}s | TrickC {t_tc:.3f}s")

    # timing table
    with open(os.path.join(out_dir, "timing.csv"), "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["image", "method", "seconds", "resolution"])
        wcsv.writerows(timing_rows)

    with open(os.path.join(out_dir, "timing.md"), "w") as f:
        f.write("| image | method | time (s) | resolution |\n|---|---|---|---|\n")
        for r in timing_rows:
            f.write("| " + " | ".join(r) + " |\n")

    print("DONE")


if __name__ == "__main__":
    main()
