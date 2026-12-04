"""Person 2: CRNN backbone, CTC loss, and CTC decoders.

The convolutional stack turns a ``(B, 1, 128, W)`` staff tensor into a
sequence whose height is 1 and whose length is ``W // 8``. A two-layer
bidirectional GRU reads that sequence. Class 0 is the CTC blank, and the
remaining classes are semantic token ids, so ``num_classes`` is the
vocabulary size plus one.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import NamedTuple, Sequence

import torch
from torch import nn

BLANK_INDEX = 0
MIN_WIDTH = 8
_NEG_INF = float("-inf")

_ctc_loss = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)


class CRNNOutput(NamedTuple):
    """Log-probabilities and the valid timestep count for each batch row.

    ``log_probs`` has shape ``(T, B, num_classes)``. ``input_lengths`` has
    shape ``(B,)``.
    """

    log_probs: torch.Tensor
    input_lengths: torch.Tensor


def output_length(width: int) -> int:
    """Timesteps produced by three stride-2 width pools."""
    return width // 8


def _conv_block(
    in_channels: int,
    out_channels: int,
    pool_kernel: tuple[int, int],
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.01),
        nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel),
    )


class CRNN(nn.Module):
    """CNN feature extractor plus a bidirectional GRU and a token classifier.

    Five blocks collapse height 128 to 1. Three of them also halve the width,
    so a strip of width ``W`` becomes ``W // 8`` timesteps. ``W`` must be at
    least 8. Convolution bias is omitted because batch norm follows each conv.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(
                f"num_classes must include the blank plus one token, got {num_classes}"
            )
        self.num_classes = num_classes
        self.cnn = nn.Sequential(
            _conv_block(1, 32, (2, 2)),
            _conv_block(32, 64, (2, 2)),
            _conv_block(64, 128, (2, 2)),
            _conv_block(128, 128, (4, 1)),
            _conv_block(128, 256, (4, 1)),
        )
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            dropout=0.2,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        widths: torch.Tensor | Sequence[int] | None = None,
    ) -> CRNNOutput:
        """Return CTC log-probabilities for a batch of staff strips.

        ``widths`` is the unpadded width of each strip when ``x`` has been
        padded on the right. Omit it when every column of ``x`` is real ink.
        """
        self._validate(x)
        features = self.cnn(x)
        if int(features.shape[2]) != 1:
            raise RuntimeError(
                f"CNN height collapsed to {int(features.shape[2])}, expected 1"
            )
        batch, _channels, _height, time_steps = features.shape
        lengths = self._input_lengths(widths, batch, int(x.shape[3]), int(time_steps), x.device)
        sequence = features.squeeze(2).transpose(1, 2).contiguous()
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _hidden = self.gru(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=False)
        log_probs = self.classifier(unpacked).log_softmax(dim=-1)
        return CRNNOutput(log_probs, lengths)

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
        if width < MIN_WIDTH:
            raise ValueError(f"expected width >= {MIN_WIDTH}, got {width}")

    def _input_lengths(
        self,
        widths: torch.Tensor | Sequence[int] | None,
        batch: int,
        padded_width: int,
        time_steps: int,
        device: torch.device,
    ) -> torch.Tensor:
        if widths is None:
            return torch.full((batch,), time_steps, dtype=torch.long, device=device)
        if not torch.is_tensor(widths):
            widths = torch.tensor(list(widths), dtype=torch.long, device=device)
        else:
            widths = widths.to(device=device, dtype=torch.long)
        if widths.ndim != 1 or int(widths.shape[0]) != batch:
            raise ValueError(
                f"expected widths of shape ({batch},), got {tuple(widths.shape)}"
            )
        if int(widths.min()) < MIN_WIDTH or int(widths.max()) > padded_width:
            raise ValueError(
                f"widths must lie in [{MIN_WIDTH}, {padded_width}], got {widths.tolist()}"
            )
        return torch.div(widths, 8, rounding_mode="floor")


def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """CTC loss with blank index 0. Impossible alignments become zero."""
    return _ctc_loss(log_probs, targets, input_lengths, target_lengths)


def greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
) -> list[list[int]]:
    """Collapse repeats with ``groupby`` and drop the blank token."""
    time_steps, batch, _classes = _sequence_shape(log_probs)
    chosen = log_probs.argmax(dim=-1)
    decoded: list[list[int]] = []
    for index in range(batch):
        limit = _row_limit(input_lengths, index, time_steps, batch)
        collapsed = [token for token, _group in itertools.groupby(chosen[:limit, index].tolist())]
        decoded.append([token for token in collapsed if token != BLANK_INDEX])
    return decoded


def prefix_beam_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
    beam_width: int = 8,
) -> list[list[int]]:
    """Prefix beam search over one staff sequence at a time."""
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    time_steps, batch, classes = _sequence_shape(log_probs)
    decoded: list[list[int]] = []
    for index in range(batch):
        limit = _row_limit(input_lengths, index, time_steps, batch)
        decoded.append(_beam_one(log_probs[:limit, index, :], classes, beam_width))
    return decoded


def _logaddexp(left: float, right: float) -> float:
    if left == _NEG_INF:
        return right
    if right == _NEG_INF:
        return left
    if left > right:
        left, right = right, left
    return right + math.log1p(math.exp(left - right))


def _beam_one(log_probs: torch.Tensor, classes: int, beam_width: int) -> list[int]:
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    for step in range(int(log_probs.shape[0])):
        frame = log_probs[step]
        expanded: dict[tuple[int, ...], list[float]] = defaultdict(
            lambda: [_NEG_INF, _NEG_INF]
        )
        for prefix, (blank_log, label_log) in _prune(beam, beam_width).items():
            total = _logaddexp(blank_log, label_log)
            for class_index in range(classes):
                observed = float(frame[class_index])
                if class_index == BLANK_INDEX:
                    entry = expanded[prefix]
                    entry[0] = _logaddexp(entry[0], total + observed)
                    continue
                if prefix and class_index == prefix[-1]:
                    stay = expanded[prefix]
                    stay[1] = _logaddexp(stay[1], label_log + observed)
                    extended = expanded[prefix + (class_index,)]
                    extended[1] = _logaddexp(extended[1], blank_log + observed)
                    continue
                extended = expanded[prefix + (class_index,)]
                extended[1] = _logaddexp(extended[1], total + observed)
        beam = {prefix: (scores[0], scores[1]) for prefix, scores in expanded.items()}
        if not beam:
            beam = {(): (0.0, _NEG_INF)}
    best = max(beam.items(), key=lambda item: _logaddexp(item[1][0], item[1][1]))
    return list(best[0])


def _prune(
    beam: dict[tuple[int, ...], tuple[float, float]],
    beam_width: int,
) -> dict[tuple[int, ...], tuple[float, float]]:
    ranked = sorted(
        beam.items(),
        key=lambda item: _logaddexp(item[1][0], item[1][1]),
        reverse=True,
    )
    return dict(ranked[:beam_width])


def _sequence_shape(log_probs: torch.Tensor) -> tuple[int, int, int]:
    if log_probs.ndim != 3:
        raise ValueError(f"expected log_probs of shape (T, B, C), got rank {log_probs.ndim}")
    return int(log_probs.shape[0]), int(log_probs.shape[1]), int(log_probs.shape[2])


def _row_limit(
    input_lengths: torch.Tensor | None,
    index: int,
    time_steps: int,
    batch: int,
) -> int:
    if input_lengths is None:
        return time_steps
    if input_lengths.ndim != 1 or int(input_lengths.shape[0]) != batch:
        raise ValueError(
            f"expected input_lengths of shape ({batch},), got {tuple(input_lengths.shape)}"
        )
    limit = int(input_lengths[index])
    if limit < 0 or limit > time_steps:
        raise ValueError(f"input_lengths[{index}] must lie in [0, {time_steps}], got {limit}")
    return limit
