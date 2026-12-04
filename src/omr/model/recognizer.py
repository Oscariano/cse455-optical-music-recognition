"""Person 2: STN front-end followed by the CRNN classifier."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from omr.model.crnn import CRNN, CRNNOutput
from omr.model.stn import SpatialTransformer, identity_param_group


class StaffRecognizer(nn.Module):
    """Rectify each staff strip, then emit CTC log-probabilities.

    ``num_classes`` counts the blank at index 0 plus one id per semantic token.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.stn = SpatialTransformer()
        self.crnn = CRNN(num_classes)

    def forward(
        self,
        x: torch.Tensor,
        widths: torch.Tensor | Sequence[int] | None = None,
    ) -> CRNNOutput:
        return self.crnn(self.stn(x), widths=widths)


def recognizer_param_groups(model: StaffRecognizer, base_lr: float) -> list[dict[str, object]]:
    """Full learning rate for the recognizer, and 0.1x on the STN identity head."""
    head_ids = {id(param) for param in model.stn.fc_loc.parameters()}
    rest = [param for param in model.parameters() if id(param) not in head_ids]
    return [
        {"params": rest, "lr": base_lr},
        identity_param_group(model.stn, base_lr),
    ]
