# Source: author experiment implementation, derived from Ultralytics (AGPL-3.0).
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv

class _WBFPNBase(nn.Module):
    """Lightweight weighted feature-pyramid fusion for one Detect input level."""

    eps = 1e-4

    def __init__(self, channels: list[int] | tuple[int, ...], target_index: int, residual_scale: float = 0.10):
        """Initialize channel alignment and normalized non-negative fusion weights."""
        super().__init__()
        if target_index < 0 or target_index >= len(channels):
            raise ValueError(f"WBFPN target_index {target_index} is invalid for channels={channels}")
        self.channels = [int(channel) for channel in channels]
        self.target_index = int(target_index)
        self.target_channels = self.channels[self.target_index]
        self.residual_scale = float(residual_scale)
        self.align = nn.ModuleList(
            nn.Identity() if channel == self.target_channels else Conv(channel, self.target_channels, 1, 1)
            for channel in self.channels
        )
        self.weights = nn.Parameter(torch.ones(len(self.channels), dtype=torch.float32))

    def aligned_features(self, inputs: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        """Align all inputs to target channels and target spatial resolution."""
        if len(inputs) != len(self.channels):
            raise ValueError(f"WBFPN expects {len(self.channels)} tensors, received {len(inputs)}")
        target_size = inputs[self.target_index].shape[-2:]
        aligned: list[torch.Tensor] = []
        for feature, projection in zip(inputs, self.align):
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="nearest")
            aligned.append(projection(feature))
        return aligned

    def normalized_weights(self) -> torch.Tensor:
        """Return non-negative normalized scale weights."""
        weights = F.relu(self.weights)
        return weights / (weights.sum() + self.eps)

    def forward(self, inputs: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Fuse aligned features and preserve the target Detect input shape."""
        aligned = self.aligned_features(inputs)
        weights = self.normalized_weights()
        fused = sum(weight * feature for weight, feature in zip(weights, aligned))
        target = aligned[self.target_index]
        return target + self.residual_scale * (fused - target)


class WBFPNP3(_WBFPNBase):
    """WB-FPN-lite output for the P3 Detect input using P3 and P4 context."""

    def __init__(self, channels: list[int] | tuple[int, int], residual_scale: float = 0.10):
        """Initialize P3-targeted weighted fusion."""
        if len(channels) != 2:
            raise ValueError(f"WBFPNP3 expects two input channels, received {channels}")
        super().__init__(channels, target_index=0, residual_scale=residual_scale)


class WBFPNP4(_WBFPNBase):
    """WB-FPN-lite output for the P4 Detect input using P3, P4, and P5 context."""

    def __init__(self, channels: list[int] | tuple[int, int, int], residual_scale: float = 0.10):
        """Initialize P4-targeted weighted fusion."""
        if len(channels) != 3:
            raise ValueError(f"WBFPNP4 expects three input channels, received {channels}")
        super().__init__(channels, target_index=1, residual_scale=residual_scale)
