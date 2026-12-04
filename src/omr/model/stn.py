"""Person 2: affine spatial transformer for 128px staff strips."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpatialTransformer(nn.Module):
    """Rectify a batch of variable-width staff tensors with an affine grid.

    ``forward`` expects a float tensor of shape ``(B, 1, 128, W)`` with
    ``W >= 4`` and values left as the caller scaled them. The result is a
    float tensor of the same shape.
    """

    def __init__(self) -> None:
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 16)),
        )
        self.fc1 = nn.Linear(2048, 64)
        self.fc_loc = nn.Linear(64, 6)
        self._init_identity_head()

    def _init_identity_head(self) -> None:
        nn.init.zeros_(self.fc_loc.weight)
        with torch.no_grad():
            self.fc_loc.bias.copy_(
                torch.tensor(
                    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    dtype=self.fc_loc.bias.dtype,
                    device=self.fc_loc.bias.device,
                )
            )

    def _validate(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(
                f"expected a rank-4 tensor (B, 1, 128, W), got rank {x.ndim}"
            )
        channels, height, width = int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        if channels != 1:
            raise ValueError(f"expected 1 channel, got {channels}")
        if height != 128:
            raise ValueError(f"expected height 128, got {height}")
        if not x.is_floating_point():
            raise ValueError(f"expected a float tensor, got {x.dtype}")
        if width < 4:
            raise ValueError(f"expected width >= 4, got {width}")

    def localization_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Return the ``(B, 2, 3)`` affine matrix predicted for ``x``."""
        self._validate(x)
        features = self.localization(x).flatten(1)
        hidden = F.relu(self.fc1(features))
        theta = self.fc_loc(hidden)
        return theta.view(-1, 2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta = self.localization_matrix(x)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )


def identity_param_group(module: SpatialTransformer, base_lr: float) -> dict[str, object]:
    """Optimizer group for the identity head at one tenth of ``base_lr``.

    Other parameters are left for the caller to place at ``base_lr``.
    """
    return {
        "params": list(module.fc_loc.parameters()),
        "lr": 0.1 * base_lr,
    }
