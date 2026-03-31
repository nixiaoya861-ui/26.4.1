#!/usr/bin/env python3
"""Zero-DCE++ inference helper used for low-light image enhancement.

The upstream project referenced by the user request is:
https://github.com/Li-Chongyi/Zero-DCE_extension

Its README states the code is for academic / non-commercial use. We keep this
helper as an optional runtime integration that requires the user to supply the
pretrained checkpoint path explicitly or place the checkpoint at a known local
path. No upstream weights are embedded here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None
    nn = type('_MissingTorchNN', (), {'Module': object})
    F = None


def torch_is_available() -> bool:
    return torch is not None and nn is not None and F is not None


class _DepthwisePointwiseConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_channels,
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEPP(nn.Module):
    def __init__(self, scale_factor: int = 12, features: int = 32) -> None:
        super().__init__()
        self.scale_factor = max(1, int(scale_factor))
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = _DepthwisePointwiseConv(3, features)
        self.e_conv2 = _DepthwisePointwiseConv(features, features)
        self.e_conv3 = _DepthwisePointwiseConv(features, features)
        self.e_conv4 = _DepthwisePointwiseConv(features, features)
        self.e_conv5 = _DepthwisePointwiseConv(features * 2, features)
        self.e_conv6 = _DepthwisePointwiseConv(features * 2, features)
        self.e_conv7 = _DepthwisePointwiseConv(features * 2, 3)

    @staticmethod
    def _apply_curve(x, curve):
        for _ in range(8):
            x = x + curve * (torch.pow(x, 2) - x)
        return x

    def forward(self, x):
        if self.scale_factor > 1:
            down = F.interpolate(
                x,
                scale_factor=1.0 / float(self.scale_factor),
                mode='bilinear',
                align_corners=False,
                recompute_scale_factor=False,
            )
        else:
            down = x

        x1 = self.relu(self.e_conv1(down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat((x3, x4), dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat((x2, x5), dim=1)))
        curve = torch.tanh(self.e_conv7(torch.cat((x1, x6), dim=1)))

        if curve.shape[-2:] != x.shape[-2:]:
            curve = F.interpolate(curve, size=x.shape[-2:], mode='bilinear', align_corners=False)

        enhanced = self._apply_curve(x, curve)
        return enhanced, curve


def _strip_prefix_if_needed(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict
    if not any(isinstance(key, str) and key.startswith('module.') for key in state_dict.keys()):
        return state_dict
    return {
        key[len('module.'):] if isinstance(key, str) and key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }


def resolve_default_weights_path() -> str:
    candidates = [
        Path(__file__).resolve().parents[1] / 'models' / 'zerodce' / 'Epoch99.pth',
        Path(__file__).resolve().parents[4] / 'models' / 'zerodce' / 'Epoch99.pth',
        Path.home() / '.cache' / 'zerodce' / 'Epoch99.pth',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ''


class ZeroDCEEnhancer:
    def __init__(
        self,
        weights_path: str,
        device: str = 'auto',
        scale_factor: int = 12,
        blend_alpha: float = 1.0,
    ) -> None:
        if not torch_is_available():
            raise RuntimeError('PyTorch is not available. Install torch/torchvision first.')

        if not weights_path:
            raise RuntimeError('Zero-DCE++ weights path is empty.')

        weights = Path(weights_path).expanduser().resolve()
        if not weights.is_file():
            raise RuntimeError(f'Zero-DCE++ weights not found: {weights}')

        requested_device = str(device).strip().lower()
        if requested_device in ('', 'auto'):
            resolved_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif requested_device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested for Zero-DCE++, but torch.cuda.is_available() is false.')
        else:
            resolved_device = requested_device

        self.device = torch.device(resolved_device)
        self.weights_path = str(weights)
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.model = ZeroDCEPP(scale_factor=scale_factor)

        checkpoint = torch.load(self.weights_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
        checkpoint = _strip_prefix_if_needed(checkpoint)
        self.model.load_state_dict(checkpoint, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def enhance_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError('Zero-DCE++ expects an 8-bit BGR image.')

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0)
        tensor = tensor.to(self.device) / 255.0

        with torch.inference_mode():
            enhanced, _ = self.model(tensor)

        enhanced = enhanced.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        enhanced = np.clip(enhanced, 0.0, 1.0)
        enhanced_rgb = (enhanced * 255.0 + 0.5).astype(np.uint8)
        enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)

        if self.blend_alpha < 1.0:
            return cv2.addWeighted(
                enhanced_bgr,
                self.blend_alpha,
                frame_bgr,
                1.0 - self.blend_alpha,
                0.0,
            )
        return enhanced_bgr

    def describe(self) -> str:
        return (
            f'device={self.device.type}, weights="{self.weights_path}", '
            f'blend_alpha={self.blend_alpha:.2f}'
        )
