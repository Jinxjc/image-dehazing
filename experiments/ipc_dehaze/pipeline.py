"""IPC-Dehaze pipeline: original (T=8) + tricks (T1 TTA / T3 / T4 / combined)
+ baselines (Original / DCP / AOD-Net / DehazeFormer-MCT if available).

Runs inside /data/xyh/ipc_dehaze on the server (CUDA_VISIBLE_DEVICES=2).
Produces per-method PNGs, per-image comparison figures, an overview collage,
a metrics table and a timing table.

Usage:
  cd /data/xyh/ipc_dehaze
  CUDA_VISIBLE_DEVICES=2 python scripts/pipeline.py --images input/* --device cuda
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

BASE = "/data/xyh/ipc_dehaze"
REPO = os.path.join(BASE, "repo")          # cloned IPC-Dehaze repo
SCRIPTS = os.path.join(BASE, "scripts")

for p in (REPO, SCRIPTS, BASE):
    if os.path.isdir(p):
        sys.path.insert(0, p)

import torch  # noqa: E402

from tricks import (  # noqa: E402
    tta_dehaze, trick_t3, trick_t4, all_metrics, dcp_transmission,
)
from ipc_infer import load_dehazer  # noqa: E402
from dcp import dark_channel_prior  # noqa: E402
from aodnet import load_aodnet, aodnet_dehaze  # noqa: E402

PREDICTOR = os.path.join(BASE, "pretrained_models", "predictor.pth")
CRITIC = os.path.join(BASE, "pretrained_models", "critic.pth")
AOD_WEIGHT = os.path.join(BASE, "weights", "dehazer.pth")

# DehazeFormer MCT (reuse prior worker's dir if present)
DEHAZEFORMER_DIR = "/data/xyh/dehazeformer"
DEHAZEFORMER_REPO_DEMO = os.path.join(DEHAZEFORMER_DIR, "repo", "Demo")
DEHAZEFORMER_WEIGHT = os.path.join(DEHAZEFORMER_DIR, "weights", "dehazeformer.pth")


# --------------------------------------------------------------------------
# comparison figure helpers (cv2, English labels)
# --------------------------------------------------------------------------
def _label(img, text, w=520):
    h0, w0 = img.shape[:2]
    rh = int(round(w * h0 / w0))
    img = cv2.resize(img, (w, rh), interpolation=cv2.INTER_AREA)
    bar = np.full((34, w, 3), 20, dtype=np.uint8)
    cv2.putText(bar, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def make_figure(panels, out_path, w=520, cols=3):
    labeled = [_label(img, t, w) for t, img in panels]
    rows = (len(labeled) + cols - 1) // cols
    while len(labeled) < rows * cols:
        labeled.append(np.full_like(labeled[0], 20))
    row_imgs = []
    for r in range(rows):
        row_imgs.append(np.hstack(labeled[r * cols:(r + 1) * cols]))
    fig = np.vstack(row_imgs)
    cv2.imwrite(out_path, fig)
    return out_path


# --------------------------------------------------------------------------
# DehazeFormer MCT loader (only if available; mirrors prior worker's pipeline)
# --------------------------------------------------------------------------
def load_dehazeformer_or_none(device):
    if not (os.path.isfile(DEHAZEFORMER_WEIGHT) and os.path.isdir(DEHAZEFORMER_REPO_DEMO)):
        return None, None
    sys.path.insert(0, DEHAZEFORMER_REPO_DEMO)
    try:
        from models.dehazeformer import MCT

        def _patch_get_coord():
            def get_coord(self, x):
                B, _, H, W = x.size()
                dev = x.device
                coordh, coordw = torch.meshgrid(
                    [torch.linspace(-1, 1, H, device=dev),
                     torch.linspace(-1, 1, W, device=dev)], indexing="ij")
                return (coordw.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1).detach(),
                        coordh.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1).detach())
            MCT.get_coord = get_coord
        _patch_get_coord()
        net = MCT()
        state = torch.load(DEHAZEFORMER_WEIGHT, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        net.load_state_dict(state)
        net.to(device).eval()

        def dehaze(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            x = x * 2.0 - 1.0
            with torch.no_grad():
                out = net(x)
            out = out.clamp(-1, 1).squeeze(0) * 0.5 + 0.5
            rgb_out = (out.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            return cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)
        return net, dehaze
    except Exception as e:  # noqa: BLE001
        print(f"[dehazeformer] unavailable: {e}")
        return None, None


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_iter", type=int, default=8)
    ap.add_argument("--max_size", type=int, default=1500)
    ap.add_argument("--images", nargs="*",
                    default=sorted([os.path.join(BASE, "input", f) for f in
                                    os.listdir(os.path.join(BASE, "input"))]))
    ap.add_argument("--out", default=os.path.join(BASE, "output"))
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "cuda":
        torch.cuda.set_device(0)  # CUDA_VISIBLE_DEVICES already narrowed to one card

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    print("=== loading IPC-Dehaze (predictor + critic) ===")
    ipc, dehaze = load_dehazer(PREDICTOR, CRITIC, device=device,
                               num_iter=args.num_iter, max_size=args.max_size)
    print(f"IPC params: {ipc.nparam / 1e6:.2f} M")

    print("=== loading AOD-Net ===")
    aod_model, aod_device = load_aodnet(AOD_WEIGHT, device)

    print("=== checking DehazeFormer MCT ===")
    dehazeformer_ok = os.path.isfile(DEHAZEFORMER_WEIGHT)
    dformer_net, dformer_dehaze = load_dehazeformer_or_none(device)
    print(f"DehazeFormer available: {dformer_dehaze is not None}")

    # warm-up
    with torch.no_grad():
        aod_model(torch.zeros(1, 3, 256, 256, device=aod_device))
    dehaze(cv2.resize(np.zeros((256, 256, 3), np.uint8), (256, 256)))
    if device == "cuda":
        torch.cuda.synchronize()

    timing_rows = []
    metric_rows = []
    all_panels = []  # for overview collage (one Fig per image, thumbnails)

    for img_path in args.images:
        if not os.path.isfile(img_path):
            print(f"skip missing {img_path}")
            continue
        name = os.path.splitext(os.path.basename(img_path))[0]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"skip unreadable {img_path}")
            continue
        H, W = img.shape[:2]
        print(f"== {name}  ({W}x{H}) ==")

        orig = img.copy()

        # 1) IPC original (T=8)
        t0 = time.time()
        ipc_out = dehaze(orig)
        if device == "cuda":
            torch.cuda.synchronize()
        t_ipc = time.time() - t0

        # 2) T1 TTA
        t0 = time.time()
        tta_out = tta_dehaze(dehaze, orig)
        if device == "cuda":
            torch.cuda.synchronize()
        t_tta = time.time() - t0

        # 3) DCP baseline (also used by T3)
        t0 = time.time()
        dcp_out = dark_channel_prior(orig)
        t_dcp = time.time() - t0

        # 4) AOD-Net
        t0 = time.time()
        aod_out = aodnet_dehaze(orig, model=aod_model, device=aod_device)
        if device == "cuda":
            torch.cuda.synchronize()
        t_aod = time.time() - t0

        # 5) T3: guided detail + transmission-gated DCP fusion (on IPC original)
        t3_out = trick_t3(orig, ipc_out, dcp_out)

        # 6) T4: color correction (on IPC original)
        t4_out = trick_t4(ipc_out)

        # 7) combined: TTA + T3 + T4
        combined_out = trick_t4(trick_t3(orig, tta_out, dcp_out))

        # 8) DehazeFormer MCT (optional)
        df_out = None
        t_df = 0.0
        if dformer_dehaze is not None:
            t0 = time.time()
            df_out = dformer_dehaze(orig)
            if device == "cuda":
                torch.cuda.synchronize()
            t_df = time.time() - t0

        # save per-method outputs
        cv2.imwrite(os.path.join(out_dir, f"{name}_original.png"), orig)
        cv2.imwrite(os.path.join(out_dir, f"{name}_dcp.png"), dcp_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_aodnet.png"), aod_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_ipc.png"), ipc_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_ipc_tta.png"), tta_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_ipc_t3.png"), t3_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_ipc_t4.png"), t4_out)
        cv2.imwrite(os.path.join(out_dir, f"{name}_ipc_comb.png"), combined_out)
        if df_out is not None:
            cv2.imwrite(os.path.join(out_dir, f"{name}_dehazeformer.png"), df_out)

        # timing
        timing_rows.append([name, "IPC-Original", f"{t_ipc:.3f}", f"{W}x{H}"])
        timing_rows.append([name, "IPC-TTA", f"{t_tta:.3f}", f"{W}x{H}"])
        timing_rows.append([name, "DCP", f"{t_dcp:.3f}", f"{W}x{H}"])
        timing_rows.append([name, "AOD-Net", f"{t_aod:.3f}", f"{W}x{H}"])
        if df_out is not None:
            timing_rows.append([name, "DehazeFormer", f"{t_df:.3f}", f"{W}x{H}"])

        # metrics (no-reference)
        variants = {
            "Original": orig, "DCP": dcp_out, "AOD-Net": aod_out,
            "IPC-Original": ipc_out, "IPC-TTA": tta_out,
            "IPC-T3": t3_out, "IPC-T4": t4_out, "IPC-Comb": combined_out,
        }
        if df_out is not None:
            variants["DehazeFormer"] = df_out
        for vname, vimg in variants.items():
            m = all_metrics(vimg)
            metric_rows.append([name, vname, m["haze_density"], m["brightness"],
                                m["contrast"], m["laplacian_var"], m["saturation"]])

        # per-image comparison figure
        panels = [("Original", orig), ("DCP", dcp_out), ("AOD-Net", aod_out),
                  ("IPC-Original", ipc_out), ("IPC-TTA", tta_out),
                  ("IPC-T3", t3_out), ("IPC-T4", t4_out), ("IPC-Comb", combined_out)]
        if df_out is not None:
            panels.append(("DehazeFormer", df_out))
        make_figure(panels, os.path.join(out_dir, f"{name}_compare.png"))

        # thumbnail for overview collage (use combined; fixed size for grid compat)
        thumb = cv2.resize(combined_out, (240, 180), interpolation=cv2.INTER_AREA)
        all_panels.append((name, thumb))

        print(f"  IPC {t_ipc:.3f}s | TTA {t_tta:.3f}s | DCP {t_dcp:.3f}s | "
              f"AOD {t_aod:.3f}s | DF {t_df:.3f}s")

    # overview collage
    if all_panels:
        make_figure(all_panels, os.path.join(out_dir, "overview_collage.png"),
                    w=240, cols=4)

    # timing table
    with open(os.path.join(out_dir, "timing.csv"), "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["image", "method", "seconds", "resolution"])
        wcsv.writerows(timing_rows)

    # metrics table
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["image", "method", "haze_density", "brightness",
                       "contrast", "laplacian_var", "saturation"])
        for r in metric_rows:
            wcsv.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.2f}",
                           f"{r[4]:.2f}", f"{r[5]:.2f}", f"{r[6]:.2f}"])

    # summary json
    summary = {
        "num_iter": args.num_iter,
        "max_size": args.max_size,
        "device": device,
        "dehazeformer_available": dehazeformer_ok,
        "n_images": len(timing_rows) and len({r[0] for r in timing_rows}),
        "predictor": os.path.basename(PREDICTOR) if os.path.isfile(PREDICTOR) else "MISSING",
        "critic": os.path.basename(CRITIC) if os.path.isfile(CRITIC) else "MISSING",
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("DONE")


if __name__ == "__main__":
    main()