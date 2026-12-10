"""Person 2: symbol error rate, checkpointing, and the CTC training loop.

The epoch loop accepts any ``Dataset`` and a collate. It does not import
Person 3's loader. ``python -m omr.model.train`` is the only entry point that
calls ``build_vocab``, ``CameraPrimusDataset``, and ``collate_fn``.

A batch mapping carries:

- ``images``: ``(B, 1, 128, W)`` or ``(B, 128, W)``, uint8 or float in 0–255 or ``[0, 1]``
- ``widths``: unpadded pixel widths (aliases ``pixel_widths`` and ``input_lengths``)
- ``targets``: concatenated token ids, blank excluded
- ``target_lengths``: one length per staff

Uint8 values, and float strips with any value above 1, are divided by 255.
Floats already in ``[0, 1]`` stay unchanged. Each unpadded strip is augmented,
the batch is padded with white again, and those pixel widths go into the CRNN
so CTC time lengths stay ``width // 8``. Set ``shift_targets`` when Person 3's
ids start at 0 so blank can stay at index 0. ``num_classes`` is the vocabulary
size plus one.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, Dataset

from omr.model.augment import WebcamAugment
from omr.model.crnn import ctc_loss, greedy_decode
from omr.model.recognizer import StaffRecognizer, recognizer_param_groups

DEFAULT_CHECKPOINT = "checkpoints/staff_recognizer.pt"
BLANK_TOKEN = ""
BASE_LR = 1e-3
_BLANK_LABELS = {"", "<blank>", "<ctc>", "blank"}
_WIDTH_KEYS = ("widths", "pixel_widths", "input_lengths")
_ITOS_KEYS = ("itos", "id_to_token", "int_to_token", "i2t")
_STOI_KEYS = ("stoi", "token_to_id", "token_to_int", "t2i")


class EpochMetrics(NamedTuple):
    """Mean CTC loss and symbol error rate for one epoch."""

    loss: float
    ser: float


def symbol_error_rate(
    references: Sequence[Sequence[object]],
    hypotheses: Sequence[Sequence[object]],
) -> float:
    """Total Levenshtein edits divided by the total number of reference tokens.

    Decoders have already removed blanks. Identical sequences score 0. An empty
    reference paired with an empty hypothesis scores 0; any non-empty
    hypothesis against an empty reference corpus scores 1.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"expected one hypothesis per reference, got {len(hypotheses)} for {len(references)}"
        )
    reference_total = sum(len(reference) for reference in references)
    if reference_total == 0:
        return 0.0 if all(len(hypothesis) == 0 for hypothesis in hypotheses) else 1.0
    edits = sum(
        _edit_distance(reference, hypothesis)
        for reference, hypothesis in zip(references, hypotheses, strict=True)
    )
    return edits / reference_total


def vocabulary_to_itos(vocab: dict) -> tuple[list[str], bool]:
    """Build a blank-prefixed ``itos`` and report whether targets need ``+ 1``.

    Accepts Person 3's token-to-int and int-to-token maps. Ids that already
    start at 1 are kept. Ids that start at 0 are shifted so index 0 stays blank.
    The returned flag is the ``shift_targets`` value for :func:`run_epoch`.
    """
    if not isinstance(vocab, dict):
        raise TypeError(f"vocab must be a dict, got {type(vocab).__name__}")
    itos_value = _first_present(vocab, _ITOS_KEYS)
    stoi_value = _first_present(vocab, _STOI_KEYS)
    if isinstance(itos_value, list):
        return _itos_from_list(itos_value)
    if isinstance(itos_value, dict):
        pairs = [(int(index), str(token)) for index, token in itos_value.items()]
    elif isinstance(stoi_value, dict):
        pairs = [(int(index), str(token)) for token, index in stoi_value.items()]
    else:
        keys = ", ".join(str(key) for key in vocab)
        raise ValueError(f"vocab is missing token-to-int and int-to-token maps; keys are {keys}")
    return _itos_from_pairs(pairs)


def save_checkpoint(path: str | Path, model: StaffRecognizer, itos: Sequence[str]) -> None:
    """Write ``state_dict``, ``num_classes``, and ``itos`` with blank at index 0."""
    tokens = [str(token) for token in itos]
    num_classes = int(model.crnn.num_classes)
    if len(tokens) != num_classes:
        raise ValueError(f"itos has {len(tokens)} entries, num_classes is {num_classes}")
    if not tokens or not _is_blank(tokens[0]):
        label = tokens[0] if tokens else None
        raise ValueError(f"itos[0] must be the CTC blank, got {label!r}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    torch.save(
        {"state_dict": model.state_dict(), "num_classes": num_classes, "itos": tokens},
        temporary,
    )
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[StaffRecognizer, list[str]]:
    """Rebuild a ``StaffRecognizer`` from :func:`save_checkpoint`."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(str(source))
    if device is None:
        device = torch.device("cpu")
    blob = torch.load(source, map_location="cpu", weights_only=True)
    missing = [key for key in ("state_dict", "num_classes", "itos") if key not in blob]
    if missing:
        raise KeyError(f"checkpoint is missing {missing}")
    itos = [str(token) for token in blob["itos"]]
    num_classes = int(blob["num_classes"])
    if len(itos) != num_classes:
        raise ValueError(f"checkpoint itos has {len(itos)} entries, num_classes is {num_classes}")
    if not itos or not _is_blank(itos[0]):
        label = itos[0] if itos else None
        raise ValueError(f"checkpoint itos[0] must be the CTC blank, got {label!r}")
    model = StaffRecognizer(num_classes)
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    return model, itos


def prepare_batch(
    batch: dict,
    augment: WebcamAugment | None = None,
    device: str | torch.device | None = None,
    shift_targets: bool = False,
) -> dict[str, torch.Tensor]:
    """Scale, augment unpadded strips, and pad the batch with white."""
    if device is None:
        torch_device = torch.device("cpu")
    else:
        torch_device = torch.device(device)
    images = _as_image_batch(_require_batch_value(batch, ("images",)))
    widths = _as_long(_require_batch_value(batch, _WIDTH_KEYS))
    targets = _as_long(_require_batch_value(batch, ("targets",)))
    target_lengths = _as_long(_require_batch_value(batch, ("target_lengths",)))
    if targets.ndim != 1:
        raise ValueError(f"expected concatenated targets of rank 1, got {tuple(targets.shape)}")
    batch_size = int(images.shape[0])
    padded_width = int(images.shape[-1])
    if int(widths.shape[0]) != batch_size:
        raise ValueError(f"expected {batch_size} widths, got {int(widths.shape[0])}")
    if int(target_lengths.shape[0]) != batch_size:
        raise ValueError(
            f"expected {batch_size} target_lengths, got {int(target_lengths.shape[0])}"
        )
    if int(target_lengths.sum()) != int(targets.numel()):
        raise ValueError(
            f"target_lengths sum to {int(target_lengths.sum())}, targets has {int(targets.numel())} ids"
        )
    if batch_size == 0:
        raise ValueError("batch contains no staves")

    strips: list[torch.Tensor] = []
    new_widths: list[int] = []
    for index, width in enumerate(int(item) for item in widths.tolist()):
        if width < 1 or width > padded_width:
            raise ValueError(f"widths must lie in [1, {padded_width}], got {width}")
        strip = _to_unit_float(images[index, :, :, :width])
        if augment is not None and augment.enabled:
            strip = augment(strip)
        if strip.ndim != 3 or int(strip.shape[0]) != 1 or int(strip.shape[1]) != 128:
            raise ValueError(f"augmented staff must have shape (1, 128, W), got {tuple(strip.shape)}")
        new_width = int(strip.shape[2])
        if new_width < 8:
            raise ValueError(f"staff width must be >= 8 after augmentation, got {new_width}")
        strips.append(strip)
        new_widths.append(new_width)

    max_width = max(new_widths)
    padded = strips[0].new_ones((batch_size, 1, 128, max_width))
    for index, strip in enumerate(strips):
        padded[index, :, :, : strip.shape[-1]] = strip
    if shift_targets:
        targets = targets + 1
    return {
        "images": padded.to(device=torch_device),
        "widths": torch.tensor(new_widths, dtype=torch.long, device=torch_device),
        "targets": targets.to(device=torch_device, dtype=torch.long),
        "target_lengths": target_lengths.to(device=torch_device, dtype=torch.long),
    }


def build_optimizer(model: StaffRecognizer, base_lr: float = BASE_LR) -> torch.optim.Optimizer:
    """Adam on :func:`recognizer_param_groups`. The identity head stays at ``0.1 * base_lr``."""
    return torch.optim.Adam(recognizer_param_groups(model, base_lr))


def run_epoch(
    model: StaffRecognizer,
    dataset: Dataset,
    collate_fn: Callable,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    augment: WebcamAugment | None = None,
    device: str | torch.device | None = None,
    batch_size: int = 8,
    shift_targets: bool = False,
    num_workers: int = 0,
) -> EpochMetrics:
    """Run one epoch. Pass an optimizer to train; omit it to evaluate.

    ``dataset`` is any map-style dataset. ``collate_fn`` produces the batch
    contract documented on this module. Validation decodes with greedy CTC.
    Augmentation runs only while training. ``num_workers`` is forwarded to the
    loader; the default keeps image decoding on the training process.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    training = optimizer is not None
    if device is None:
        torch_device = next(model.parameters()).device
    else:
        torch_device = torch.device(device)
    model.to(torch_device)
    model.train(training)
    loader_kwargs: dict = {}
    if num_workers > 0:
        # Spawn avoids OpenCV and CUDA deadlocks after the parent has imported both.
        loader_kwargs["multiprocessing_context"] = "spawn"
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["worker_init_fn"] = _loader_worker_init
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch_device.type == "cuda",
        **loader_kwargs,
    )
    loss_total = 0.0
    sample_total = 0
    references: list[list[int]] = []
    hypotheses: list[list[int]] = []
    step = 0
    for batch in loader:
        step += 1
        prepared = prepare_batch(
            batch,
            augment=augment if training else None,
            device=torch_device,
            shift_targets=shift_targets,
        )
        images = prepared["images"].to(dtype=next(model.parameters()).dtype)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            output = model(images, widths=prepared["widths"])
            loss = ctc_loss(
                output.log_probs,
                prepared["targets"],
                output.input_lengths,
                prepared["target_lengths"],
            )
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                output = model(images, widths=prepared["widths"])
                loss = ctc_loss(
                    output.log_probs,
                    prepared["targets"],
                    output.input_lengths,
                    prepared["target_lengths"],
                )
        loss_value = float(loss.detach())
        count = int(images.shape[0])
        loss_total += loss_value * count
        sample_total += count
        references.extend(_split_targets(prepared["targets"], prepared["target_lengths"]))
        hypotheses.extend(greedy_decode(output.log_probs.detach(), output.input_lengths.detach()))
        if step % 250 == 0:
            phase = "train" if training else "eval"
            print(f"  {phase} step {step} loss={loss_value:.4f}", flush=True)
    mean_loss = loss_total / sample_total if sample_total else 0.0
    return EpochMetrics(mean_loss, symbol_error_rate(references, hypotheses))


def main(argv: list[str] | None = None) -> None:
    """Train, validate, and test through Person 3's Camera-PrIMuS loader."""
    args = _parse_args(argv)
    # Person 3 owns these names. The import stays inside the CLI so epoch
    # tests never touch the unimplemented loader.
    from omr.data.dataset import CameraPrimusDataset, build_vocab, collate_fn

    semantic_dir = args.root if args.semantic_dir is None else args.semantic_dir
    vocab = build_vocab(semantic_dir)
    itos, shift_targets = vocabulary_to_itos(vocab)
    device = torch.device(args.device)
    model = StaffRecognizer(len(itos)).to(device)
    optimizer = build_optimizer(model, args.lr)
    augment = WebcamAugment(enabled=True)
    datasets = {
        split: CameraPrimusDataset(args.root, vocab, split=split)
        for split in ("train", "val", "test")
    }
    print(
        f"device={device} epochs={args.epochs} batch_size={args.batch_size} "
        f"workers={args.workers} classes={len(itos)} "
        f"train={len(datasets['train'])} val={len(datasets['val'])} test={len(datasets['test'])}",
        flush=True,
    )
    best_val_ser = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            datasets["train"],
            collate_fn,
            optimizer,
            augment=augment,
            device=device,
            batch_size=args.batch_size,
            shift_targets=shift_targets,
            num_workers=args.workers,
        )
        val_metrics = run_epoch(
            model,
            datasets["val"],
            collate_fn,
            device=device,
            batch_size=args.batch_size,
            shift_targets=shift_targets,
            num_workers=args.workers,
        )
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_metrics.loss:.4f} train_ser={train_metrics.ser:.4f} "
            f"val_loss={val_metrics.loss:.4f} val_ser={val_metrics.ser:.4f}",
            flush=True,
        )
        if val_metrics.ser < best_val_ser:
            best_val_ser = val_metrics.ser
            save_checkpoint(args.checkpoint, model, itos)
    model, itos = load_checkpoint(args.checkpoint, device=device)
    test_metrics = run_epoch(
        model,
        datasets["test"],
        collate_fn,
        device=device,
        batch_size=args.batch_size,
        shift_targets=shift_targets,
        num_workers=args.workers,
    )
    print(
        f"test_loss={test_metrics.loss:.4f} test_ser={test_metrics.ser:.4f} "
        f"best_val_ser={best_val_ser:.4f} checkpoint={args.checkpoint}",
        flush=True,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the staff recognizer on Camera-PrIMuS.")
    parser.add_argument(
        "--root",
        default="data/camera-primus",
        help="dataset root passed to CameraPrimusDataset",
    )
    parser.add_argument(
        "--semantic-dir",
        default=None,
        help="directory of .semantic files for build_vocab (default: root)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default: 0, decode on the training process)",
    )
    parser.add_argument("--lr", type=float, default=BASE_LR)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error(f"epochs must be >= 1, got {args.epochs}")
    if args.batch_size < 1:
        parser.error(f"batch_size must be >= 1, got {args.batch_size}")
    if args.workers < 0:
        parser.error(f"workers must be >= 0, got {args.workers}")
    if args.lr <= 0:
        parser.error(f"lr must be positive, got {args.lr}")
    return args


def _edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    if reference == hypothesis:
        return 0
    ref_len = len(reference)
    hyp_len = len(hypothesis)
    if ref_len == 0:
        return hyp_len
    if hyp_len == 0:
        return ref_len
    previous = list(range(hyp_len + 1))
    for ref_index in range(1, ref_len + 1):
        current = [ref_index]
        ref_token = reference[ref_index - 1]
        for hyp_index in range(1, hyp_len + 1):
            cost = 0 if ref_token == hypothesis[hyp_index - 1] else 1
            current.append(
                min(
                    current[hyp_index - 1] + 1,
                    previous[hyp_index] + 1,
                    previous[hyp_index - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def _is_blank(token: str) -> bool:
    return token.casefold() in _BLANK_LABELS


def _first_present(mapping: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _itos_from_list(tokens: list) -> tuple[list[str], bool]:
    converted = [str(token) for token in tokens]
    if converted and _is_blank(converted[0]):
        return _dense(list(enumerate(converted))), False
    shifted = [(index + 1, token) for index, token in enumerate(converted)]
    shifted.insert(0, (0, BLANK_TOKEN))
    return _dense(shifted), True


def _itos_from_pairs(pairs: list[tuple[int, str]]) -> tuple[list[str], bool]:
    if not pairs:
        raise ValueError("vocabulary is empty")
    ordered = sorted((int(index), str(token)) for index, token in pairs)
    min_id, min_token = ordered[0]
    if min_id == 0 and _is_blank(min_token):
        return _dense(ordered), False
    if min_id == 0:
        shifted = [(index + 1, token) for index, token in ordered]
        shifted.insert(0, (0, BLANK_TOKEN))
        return _dense(shifted), True
    if min_id < 0:
        raise ValueError(f"negative vocabulary id {min_id}")
    return _dense([(0, BLANK_TOKEN)] + ordered), False


def _dense(pairs: list[tuple[int, str]]) -> list[str]:
    max_id = max(index for index, _token in pairs)
    itos = [BLANK_TOKEN] * (max_id + 1)
    seen: set[int] = set()
    for index, token in pairs:
        if index in seen:
            raise ValueError(f"duplicate vocabulary id {index}")
        if index < 0 or index > max_id:
            raise ValueError(f"vocabulary id {index} is out of range")
        seen.add(index)
        itos[index] = token
    missing = [index for index in range(max_id + 1) if index not in seen]
    if missing:
        raise ValueError(f"vocabulary is missing ids {missing}")
    for index, token in enumerate(itos):
        if index != 0 and _is_blank(token):
            raise ValueError(f"blank token is only valid at index 0, found {token!r} at {index}")
    return itos


def _split_targets(targets: torch.Tensor, target_lengths: torch.Tensor) -> list[list[int]]:
    sequences: list[list[int]] = []
    offset = 0
    flat = targets.detach().cpu().tolist()
    for length in target_lengths.detach().cpu().tolist():
        length = int(length)
        sequences.append([int(token) for token in flat[offset : offset + length]])
        offset += length
    return sequences


def _require_batch_value(batch: dict, names: tuple[str, ...]):
    for name in names:
        if name in batch and batch[name] is not None:
            return batch[name]
    found = ", ".join(str(key) for key in batch)
    label = " or ".join(names)
    raise KeyError(f"batch is missing {label}; keys are {found}")


def _as_long(value) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    return tensor.to(dtype=torch.long)


def _as_image_batch(images) -> torch.Tensor:
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim == 3:
        if int(images.shape[1]) != 128:
            raise ValueError(f"expected images of shape (B, 128, W), got {tuple(images.shape)}")
        return images.unsqueeze(1)
    if images.ndim == 4:
        if int(images.shape[1]) != 1 or int(images.shape[2]) != 128:
            raise ValueError(f"expected images of shape (B, 1, 128, W), got {tuple(images.shape)}")
        return images
    raise ValueError(f"expected a batch of staff images, got rank {images.ndim}")


def _loader_worker_init(_worker_id: int) -> None:
    """Keep OpenCV from starting a thread pool inside each DataLoader worker."""
    import cv2

    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def _to_unit_float(strip: torch.Tensor) -> torch.Tensor:
    floated = strip.detach().to(dtype=torch.float32, copy=True)
    # Person 3's collate is float32 in 0–255 (white pad 255). Unit-interval
    # floats, including the 0.25 fixture, must stay unchanged.
    if not strip.is_floating_point() or bool(floated.max() > 1):
        floated.div_(255)
    return floated


if __name__ == "__main__":
    main()
