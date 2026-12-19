"""IPC-Dehaze inference wrapper (training-free), faithful to the official `inference.py`.

Loads the released `predictor.pth` (DehazeTokenNet, which embeds the VQGAN
generator + codebook) and `critic.pth`, then exposes `dehaze(bgr_uint8)`.

Expected to run on the server inside /data/xyh/ipc_dehaze with the cloned
`IPC-Dehaze` repo on sys.path.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


def load_ipc(predictor_path, critic_path, device="cuda"):
    from basicsr.archs.dehazeToken_arch import DehazeTokenNet, Critic
    from basicsr.utils import parallel_decode  # noqa: F401 (used via helpers)

    device = torch.device(device)

    net_g = DehazeTokenNet(codebook_params=[64, 1024, 256], blk_depth=16,
                           LQ_stage=True, predictor_name="swinLayer").to(device)
    net_g.load_state_dict(torch.load(predictor_path, map_location="cpu")["params"],
                          strict=True)
    net_g.eval()

    net_critic = Critic().to(device)
    net_critic.load_state_dict(torch.load(critic_path, map_location="cpu")["params"],
                               strict=True)
    net_critic.eval()

    def tokens_to_logits(seq, h=0, w=0, critic=False):
        if critic:
            return net_critic(seq, h, w)
        return net_g.transformer(seq, critic)

    def tokens_to_feats(seq):
        return net_g.vqgan.quantize.get_codebook_entry(seq.long())

    nparam = sum(p.numel() for p in net_g.parameters()) + \
        sum(p.numel() for p in net_critic.parameters())

    class _IPC(object):
        def __init__(self):
            self.net_g = net_g
            self.net_critic = net_critic
            self.tokens_to_logits = tokens_to_logits
            self.tokens_to_feats = tokens_to_feats
            self.device = device
            self.nparam = nparam

    return _IPC()


def make_dehaze(ipc, num_iter=8, max_size=1500):
    """Return callable  dehaze(bgr_uint8) -> bgr_uint8  (same logic as inference.py)."""
    from basicsr.utils import img2tensor, tensor2img
    from basicsr.utils import parallel_decode

    net_g = ipc.net_g
    tokens_to_logits = ipc.tokens_to_logits
    tokens_to_feats = ipc.tokens_to_feats
    device = ipc.device

    def dehaze(image_bgr):
        img = image_bgr.astype(np.float32) / 255.0
        img = img2tensor(img)  # (C,H,W) float32 [0,1], BGR->RGB inside
        img = img.unsqueeze(0).to(device)

        with torch.no_grad():
            _, _, origin_h, origin_w = img.shape
            if origin_h * origin_w >= max_size ** 2:
                scale = max_size / max(origin_h, origin_w)
                img = torch.nn.UpsamplingBilinear2d(scale_factor=scale)(img)

            wsz = 32
            _, _, h_old, w_old = img.shape
            h_pad = (h_old // wsz + 1) * wsz - h_old
            w_pad = (w_old // wsz + 1) * wsz - w_old
            img = torch.cat([img, torch.flip(img, [2])], 2)[:, :, :h_old + h_pad, :]
            img = torch.cat([img, torch.flip(img, [3])], 3)[:, :, :, :w_old + w_pad]

            enc_feats = net_g.vqgan.multiscale_encoder(img.detach())
            enc_feats = enc_feats[::-1]

            x = enc_feats[0]
            b, c, h, w = x.shape
            feat_to_quant = net_g.vqgan.before_quant(x)
            _, _, lq_tokens = net_g.vqgan.encode(img)

            mask_tokens = -1 * torch.ones(b, h * w).to(device).long()

            output_tokens, mask_tokens = parallel_decode.decode_critic(
                mask_tokens, feat_to_quant, tokens_to_logits,
                tokens_to_feats, num_iter=num_iter)

            quant_feats = tokens_to_feats(
                output_tokens[:, -1, :].reshape(b, 1, h, w))

            after_quant_feat = net_g.vqgan.after_quant(quant_feats)
            x = after_quant_feat
            for i in range(net_g.max_depth):
                cur_res = net_g.gt_res // 2 ** net_g.max_depth * 2 ** i
                x = net_g.fuse_convs_dict[str(cur_res)](enc_feats[i].detach(), x, 1)
                x = net_g.vqgan.decoder_group[i](x)

            output_img = net_g.vqgan.out_conv(x)
            output_img = output_img[..., :h_old, :w_old]

            if origin_h * origin_w >= max_size ** 2:
                output_img = torch.nn.UpsamplingBilinear2d((origin_h, origin_w))(output_img)

        out = tensor2img(output_img, rgb2bgr=True)
        return out

    return dehaze


def load_dehazer(predictor_path, critic_path, device="cuda", num_iter=8, max_size=1500):
    ipc = load_ipc(predictor_path, critic_path, device=device)
    return ipc, make_dehaze(ipc, num_iter=num_iter, max_size=max_size)