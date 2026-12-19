import os, sys
sys.path.insert(0, "/data/xyh/dehazeformer/scripts")
import numpy as np, cv2, torch
import pipeline as P

device = "cuda"
torch.cuda.set_device(0)
net = P.load_mct(device)

def flip_tta(net, x):
    outs = []
    with torch.no_grad():
        for flip in (False, True):
            x2 = torch.flip(x, [3]) if flip else x
            out = net(x2)
            if flip:
                out = torch.flip(out, [3])
            outs.append(out)
    return torch.stack(outs).mean(0)

with torch.no_grad():
    net(torch.zeros(1, 3, 256, 256, device=device))
torch.cuda.synchronize()

clean_dir = "/data/xyh/dehazeformer/input/clean"
levels = [("heavy", 0.9, 0.55), ("light", 0.75, 0.8)]
rows = []
for fn in ["baboon.jpg", "fruits.jpg", "lena.jpg"]:
    clean = cv2.imread(os.path.join(clean_dir, fn))
    for lname, A, t in levels:
        J = clean.astype(np.float32) / 255.
        hazy = (np.clip(J * t + A * (1 - t), 0, 1) * 255 + 0.5).astype(np.uint8)
        x = P.bgr_to_input(hazy, device)
        df = P.output_to_bgr(P.dehaze_original(net, x))
        ft = P.output_to_bgr(flip_tta(net, x))
        pb, sb = P.psnr_ssim(df, clean)
        pf, sf = P.psnr_ssim(ft, clean)
        rows.append((fn, lname, pb, pf, sb, sf))
        print(f"{fn:12s} {lname:6s} base {pb:6.3f}/{sb:.4f}  flipTTA {pf:6.3f}/{sf:.4f}")

print("\n=== avg (PSNR base / flipTTA) ===")
print(f"base {np.mean([r[2] for r in rows]):.3f}   flipTTA {np.mean([r[3] for r in rows]):.3f}")
print(f"SSIM base {np.mean([r[4] for r in rows]):.4f}   flipTTA {np.mean([r[5] for r in rows]):.4f}")
