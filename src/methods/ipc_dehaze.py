"""IPC-Dehaze 官方训练无关推理封装。

加载作者发布的 ``predictor.pth``（内嵌 VQGAN/codebook）与 ``critic.pth``，
按官方迭代预测—评价流程解码，并与作者 ``inference.py`` 保持相同预处理。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "src" / "third_party" / "ipc_dehaze"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

DEFAULT_PREDICTOR_PATH = ROOT / "weights" / "ipc_predictor.pth"
DEFAULT_CRITIC_PATH = ROOT / "weights" / "ipc_critic.pth"


class IPCDehazer:
    """已加载的 IPC predictor/critic 及官方解码函数。"""

    def __init__(self, predictor_path: str | Path, critic_path: str | Path, device: str | None = None):
        from basicsr.archs.dehazeToken_arch import Critic, DehazeTokenNet
        from basicsr.utils import parallel_decode

        predictor_path = Path(predictor_path)
        critic_path = Path(critic_path)
        for path in (predictor_path, critic_path):
            if not path.is_file():
                raise FileNotFoundError(f"缺少 IPC-Dehaze 权重: {path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net_g = DehazeTokenNet(
            codebook_params=[64, 1024, 256],
            blk_depth=16,
            LQ_stage=True,
            predictor_name="swinLayer",
        ).to(self.device)
        predictor_state = torch.load(predictor_path, map_location="cpu", weights_only=False)["params"]
        self.net_g.load_state_dict(predictor_state, strict=True)
        self.net_g.eval()
        self.net_critic = Critic().to(self.device)
        critic_state = torch.load(critic_path, map_location="cpu", weights_only=False)["params"]
        self.net_critic.load_state_dict(critic_state, strict=True)
        self.net_critic.eval()
        self._parallel_decode = parallel_decode

    def _tokens_to_logits(self, sequence, height=0, width=0, critic=False):
        if critic:
            return self.net_critic(sequence, height, width)
        return self.net_g.transformer(sequence, critic)

    def _tokens_to_features(self, sequence):
        return self.net_g.vqgan.quantize.get_codebook_entry(sequence.long())

    def dehaze(self, image_bgr: np.ndarray, num_iter: int = 8, max_size: int = 1500, seed: int = 42) -> np.ndarray:
        """对 uint8 BGR 图像迭代推理，候选在最终上采样回原图宽高。"""
        from basicsr.utils import img2tensor, tensor2img

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        image = img2tensor(image_bgr.astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, _, origin_h, origin_w = image.shape
            if origin_h * origin_w >= max_size**2:
                scale = max_size / max(origin_h, origin_w)
                image = torch.nn.UpsamplingBilinear2d(scale_factor=scale)(image)
            _, _, height, width = image.shape
            window = 32
            pad_h = (height // window + 1) * window - height
            pad_w = (width // window + 1) * window - width
            image = torch.cat([image, torch.flip(image, [2])], 2)[:, :, : height + pad_h, :]
            image = torch.cat([image, torch.flip(image, [3])], 3)[:, :, :, : width + pad_w]

            encoder_features = self.net_g.vqgan.multiscale_encoder(image.detach())[::-1]
            first = encoder_features[0]
            batch, _, feat_h, feat_w = first.shape
            features = self.net_g.vqgan.before_quant(first)
            mask_tokens = -torch.ones(batch, feat_h * feat_w, dtype=torch.long, device=self.device)
            output_tokens, _ = self._parallel_decode.decode_critic(
                mask_tokens,
                features,
                self._tokens_to_logits,
                self._tokens_to_features,
                num_iter=num_iter,
            )
            quantized = self._tokens_to_features(output_tokens[:, -1, :].reshape(batch, 1, feat_h, feat_w))
            decoded = self.net_g.vqgan.after_quant(quantized)
            for index in range(self.net_g.max_depth):
                resolution = self.net_g.gt_res // 2**self.net_g.max_depth * 2**index
                decoded = self.net_g.fuse_convs_dict[str(resolution)](
                    encoder_features[index].detach(), decoded, 1
                )
                decoded = self.net_g.vqgan.decoder_group[index](decoded)
            output = self.net_g.vqgan.out_conv(decoded)[..., :height, :width]
            if origin_h * origin_w >= max_size**2:
                output = torch.nn.UpsamplingBilinear2d((origin_h, origin_w))(output)
        return tensor2img(output, rgb2bgr=True)


def load_ipc_dehaze(
    predictor_path: str | Path = DEFAULT_PREDICTOR_PATH,
    critic_path: str | Path = DEFAULT_CRITIC_PATH,
    device: str | None = None,
) -> IPCDehazer:
    return IPCDehazer(predictor_path, critic_path, device)


def ipc_dehaze(
    image_bgr: np.ndarray,
    predictor_path: str | Path = DEFAULT_PREDICTOR_PATH,
    critic_path: str | Path = DEFAULT_CRITIC_PATH,
    model: IPCDehazer | None = None,
    device: str | None = None,
    num_iter: int = 8,
    max_size: int = 1500,
) -> np.ndarray:
    if model is None:
        model = load_ipc_dehaze(predictor_path, critic_path, device)
    return model.dehaze(image_bgr, num_iter=num_iter, max_size=max_size)
