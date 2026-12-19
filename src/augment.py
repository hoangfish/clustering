"""GPU-batched data augmentations (SimCLR-style) used to build positive pairs.

The five augmentations of the paper are implemented on whole batches with per-sample random
parameters: ResizedCrop, HorizontalFlip, ColorJitter (brightness/contrast/saturation),
Grayscale and GaussianBlur. Running on GPU avoids the CPU data-loader bottleneck.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Channel-wise normalisation of a float image batch in [0, 1]."""
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def plain_view(x_uint8: torch.Tensor, img_size: int) -> torch.Tensor:
    """Un-augmented view: resize to `img_size` and normalise.

    Args:
        x_uint8: (B, 3, H, W) uint8 batch on any device.
        img_size: output side length.

    Returns:
        Float tensor (B, 3, img_size, img_size).
    """
    x = x_uint8.float() / 255.0
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return normalize(x)


def _gray(x: torch.Tensor) -> torch.Tensor:
    """ITU-R 601 luma, shape (B,1,H,W)."""
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


class GPUAugment:
    """Random augmentation pipeline applied independently to each image of a batch.

    Args:
        img_size: output resolution (crop is resized to it).
        scale: (min, max) fraction of the image area for ResizedCrop.
        jitter: strength of brightness/contrast/saturation jitter.
        p_jitter, p_gray, p_blur: probabilities of ColorJitter / Grayscale / GaussianBlur.
        use_blur: whether GaussianBlur is used at all (paper: off for small images).
    """

    def __init__(self, img_size=224, scale=(0.08, 1.0), jitter=0.4, p_jitter=0.8,
                 p_gray=0.2, p_blur=0.5, use_blur=False):
        self.img_size, self.scale, self.jitter = img_size, scale, jitter
        self.p_jitter, self.p_gray, self.p_blur, self.use_blur = p_jitter, p_gray, p_blur, use_blur

    def _resized_crop(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dev = x.device
        area = torch.empty(b, device=dev).uniform_(*self.scale) * h * w
        logr = torch.empty(b, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3))
        ratio = torch.exp(logr)
        cw = torch.sqrt(area * ratio).clamp(1, w)
        ch = torch.sqrt(area / ratio).clamp(1, h)
        x0 = torch.rand(b, device=dev) * (w - cw)
        y0 = torch.rand(b, device=dev) * (h - ch)
        boxes = torch.stack([torch.arange(b, device=dev, dtype=x.dtype), x0, y0, x0 + cw, y0 + ch], 1)
        return roi_align(x, boxes, (self.img_size, self.img_size), 1.0, 2, True)

    def _color_jitter(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        on = (torch.rand(b, device=dev) < self.p_jitter).float().view(b, 1, 1, 1)

        def factor():  # 1 (identity) where jitter is off
            f = torch.empty(b, device=dev).uniform_(1 - self.jitter, 1 + self.jitter).view(b, 1, 1, 1)
            return on * f + (1 - on)

        x = (x * factor()).clamp(0, 1)  # brightness
        m = _gray(x).mean(dim=(1, 2, 3), keepdim=True)  # contrast
        x = ((x - m) * factor() + m).clamp(0, 1)
        g = _gray(x)  # saturation
        return ((x - g) * factor() + g).clamp(0, 1)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        dev = x.device
        k = max(3, int(0.1 * self.img_size) // 2 * 2 + 1)
        sigma = torch.empty(b, device=dev).uniform_(0.1, 2.0)
        t = torch.arange(k, device=dev).float() - k // 2
        ker = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None] ** 2))
        ker = ker / ker.sum(1, keepdim=True)
        delta = torch.zeros_like(ker)
        delta[:, k // 2] = 1.0
        on = (torch.rand(b, device=dev) < self.p_blur).float()[:, None]
        ker = on * ker + (1 - on) * delta
        ker = ker.repeat_interleave(c, 0)  # (b*c, k)
        xx = x.reshape(1, b * c, h, w)
        xx = F.conv2d(F.pad(xx, (k // 2, k // 2, 0, 0), mode="reflect"), ker.view(b * c, 1, 1, k), groups=b * c)
        xx = F.conv2d(F.pad(xx, (0, 0, k // 2, k // 2), mode="reflect"), ker.view(b * c, 1, k, 1), groups=b * c)
        return xx.view(b, c, h, w)

    @torch.no_grad()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """Augment a batch.

        Args:
            x_uint8: (B, 3, H, W) uint8 batch already on the target device.

        Returns:
            Normalised float tensor (B, 3, img_size, img_size).
        """
        x = x_uint8.float() / 255.0
        b, dev = x.shape[0], x.device
        x = self._resized_crop(x)
        flip = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
        x = torch.where(flip, x.flip(3), x)
        x = self._color_jitter(x)
        gray = (torch.rand(b, device=dev) < self.p_gray).view(b, 1, 1, 1)
        x = torch.where(gray, _gray(x).expand(-1, 3, -1, -1), x)
        if self.use_blur:
            x = self._blur(x)
        return normalize(x)
