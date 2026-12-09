"""Person 3: Camera-PrIMuS images, vocabulary, and the CTC batch hook."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

_STAFF_HEIGHT = 128
_WHITE = 255


class CameraPrimusDataset(Dataset):
    """Staff images paired with Camera-PrIMuS semantic token ids.

    ``root`` is the Camera-PrIMuS corpus. Each incipit lives in its own folder
    and has a ``.semantic`` file plus ``_distorted.jpg`` (or a ``.png``).
    ``split`` is ``train``, ``val`` (``valid`` is accepted), or ``test``.
    The split is a stable 80/10/10 cut of the sample id, so it does not change
    between runs.
    """

    def __init__(self, root: str, vocab: dict, split: str = "train") -> None:
        self.root = Path(root)
        self.token_to_int: dict[str, int] = vocab["token_to_int"]
        wanted = "val" if split == "valid" else split
        if wanted not in {"train", "val", "test"}:
            raise ValueError(f"split must be train, val, or test, not {split}")
        samples = []
        for semantic in sorted(self.root.rglob("*.semantic")):
            if semantic.name == "vocab.json":
                continue
            image = _image_for(semantic)
            if image is None:
                continue
            if _split_of(semantic.stem) != wanted:
                continue
            samples.append((semantic, image))
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        semantic, image_path = self.samples[index]
        image = _load_staff(image_path)
        ids = [
            self.token_to_int[token]
            for token in _read_tokens(semantic)
            if token in self.token_to_int
        ]
        if not ids:
            ids = [next(iter(self.token_to_int.values()))]
        targets = torch.tensor(ids, dtype=torch.long)
        tensor = torch.from_numpy(image).unsqueeze(0)
        return {
            "image": tensor,
            "targets": targets,
            "input_length": int(image.shape[1]),
            "target_length": int(targets.shape[0]),
        }


def build_vocab(semantic_dir: str) -> dict:
    """Vocabulary hook: token-to-int and int-to-token maps for semantic strings.

    Index 0 is the CTC blank and is not a symbol in the files. Every other
    symbol is numbered from 1 in sorted order. The map is also written to
    ``vocab.json`` inside ``semantic_dir``.
    """
    tokens: set[str] = set()
    root = Path(semantic_dir)
    for path in sorted(root.rglob("*.semantic")):
        tokens.update(_read_tokens(path))
    ordered = sorted(tokens)
    token_to_int = {token: index + 1 for index, token in enumerate(ordered)}
    int_to_token = {str(index): token for token, index in token_to_int.items()}
    vocab = {"blank": 0, "token_to_int": token_to_int, "int_to_token": int_to_token}
    (root / "vocab.json").write_text(json.dumps(vocab, indent=2) + "\n", encoding="utf-8")
    return vocab


def collate_fn(batch: list) -> dict:
    """Pad variable-width staff images to the batch max width with white (255).

    ``input_lengths`` are those widths in pixels, before padding. The CRNN
    divides them by its width stride to get the CTC input length.
    ``target_lengths`` count token ids. ``targets`` is the concatenated id list
    CTC loss expects.
    """
    widths = [int(item["input_length"]) for item in batch]
    max_width = max(widths)
    images = torch.full((len(batch), 1, _STAFF_HEIGHT, max_width), _WHITE, dtype=torch.float32)
    pieces = []
    target_lengths = []
    for index, item in enumerate(batch):
        width = widths[index]
        images[index, :, :, :width] = item["image"].to(dtype=torch.float32)
        pieces.append(item["targets"])
        target_lengths.append(int(item["target_length"]))
    targets = torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.long)
    return {
        "images": images,
        "targets": targets,
        "input_lengths": torch.tensor(widths, dtype=torch.long),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
    }


def _split_of(sample_id: str) -> str:
    bucket = zlib.crc32(sample_id.encode("utf-8")) % 10
    if bucket <= 7:
        return "train"
    if bucket == 8:
        return "val"
    return "test"


def _image_for(semantic: Path) -> Path | None:
    stem = semantic.stem
    folder = semantic.parent
    for name in (f"{stem}_distorted.jpg", f"{stem}.png", f"{stem}.jpg", f"{stem}.jpeg"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def _read_tokens(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return text.split()


def _load_staff(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    height, width = image.shape[:2]
    if height == _STAFF_HEIGHT:
        return image
    new_width = max(1, int(round(width * (_STAFF_HEIGHT / height))))
    interpolation = cv2.INTER_AREA if height > _STAFF_HEIGHT else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, _STAFF_HEIGHT), interpolation=interpolation)
