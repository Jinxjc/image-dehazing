"""Self-synthesized hazy/GT pairs -> PSNR/SSIM ablation across methods.

Uses atmospheric scattering model I = J*t + A*(1-t) on clean images.
"""
import os
import sys
import csv

import numpy as np
import cv2
import torch

BASE = "/data/xyh/dehazeformer"
sys.path.insert(0, os.path.join(BASE, "scripts"))
import pipeline as P  # noqa: E402


def synth_haze(clean_bgr, A, t):
    J = clean_bgr.astype(np.float32) / 255.0
    I = J * t + A * (1.0 - t)
    return (np.clip(I, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_device(0)

    net = P.load_mct(device)
    aod_model, aod_device = P.load_aodnet(P.AOD_WEIGHT, device)

    # warm-up
    with torch.no_grad():
        net(torch.zeros(1, 3, 256, 256, device=device))
        aod_model(torch.zeros(1, 3, 256, 256, device=aod_device))
    if device == "cuda":
        torch.cuda.synchronize()

    clean_dir = os.path.join(BASE, "input", "clean")
    out_dir = os.path.join(BASE, "output", "synthetic")
    os.makedirs(out_dir, exist_ok=True)

    levels = [("heavy", 0.9, 0.55), ("light", 0.75, 0.8)]

    rows = []
    for fn in sorted(os.listdir(clean_dir)):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        clean = cv2.imread(os.path.join(clean_dir, fn), cv2.IMREAD_COLOR)
        if clean is None:
            continue
        stem = os.path.splitext(fn)[0]
        for lname, A, t in levels:
            hazy = synth_haze(clean, A, t)
            cv2.imwrite(os.path.join(out_dir, f"{stem}_{lname}_hazy.png"), hazy)
            cv2.imwrite(os.path.join(out_dir, f"{stem}_{lname}_gt.png"), clean)

            dcp = P.dark_channel_prior(hazy)
            aod = P.aodnet_dehaze(hazy, model=aod_model, device=aod_device)
            x = P.bgr_to_input(hazy, device)
            df = P.output_to_bgr(P.dehaze_original(net, x))
            tta = P.output_to_bgr(P.dehaze_tta(net, x))
            tc = P.trick_c(hazy, df)

            outs = [("DCP", dcp), ("AOD-Net", aod), ("DehazeFormer", df),
                    ("DehazeFormer+TTA", tta), ("DehazeFormer+TrickC", tc)]
            for name, o in outs:
                psnr, ssim = P.psnr_ssim(o, clean)
                rows.append([stem, lname, f"{A:.2f}", f"{t:.2f}", name,
                             f"{psnr:.3f}", f"{ssim:.4f}"])
                cv2.imwrite(os.path.join(out_dir, f"{stem}_{lname}_{name.replace('+', 'plus').replace(' ', '_')}.png"), o)

    with open(os.path.join(out_dir, "psnr_ssim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "level", "A", "t", "method", "PSNR", "SSIM"])
        w.writerows(rows)

    # averaged per method
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r[4]].append((float(r[5]), float(r[6])))
    print("\n=== average PSNR / SSIM per method ===")
    for m, vals in sorted(agg.items()):
        p = np.mean([v[0] for v in vals])
        s = np.mean([v[1] for v in vals])
        print(f"{m:22s} PSNR {p:6.3f}  SSIM {s:.4f}")

    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("| method | avg PSNR | avg SSIM |\n|---|---|---|\n")
        for m, vals in sorted(agg.items()):
            p = np.mean([v[0] for v in vals])
            s = np.mean([v[1] for v in vals])
            f.write(f"| {m} | {p:.3f} | {s:.4f} |\n")
    print("DONE")


if __name__ == "__main__":
    main()
