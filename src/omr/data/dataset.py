"""Person 3: Camera-PrIMuS images, vocabulary, and the CTC batch hook."""

from __future__ import annotations

from torch.utils.data import Dataset


class CameraPrimusDataset(Dataset):
    """Staff images paired with Camera-PrIMuS semantic token ids."""

    def __init__(self, root: str, vocab: dict, split: str = "train") -> None:
        raise NotImplementedError("Person 3: CameraPrimusDataset is not implemented")

    def __len__(self) -> int:
        raise NotImplementedError("Person 3: CameraPrimusDataset is not implemented")

    def __getitem__(self, index: int):
        raise NotImplementedError("Person 3: CameraPrimusDataset is not implemented")


def build_vocab(semantic_dir: str) -> dict:
    """Vocabulary hook: token-to-int and int-to-token maps for semantic strings."""
    raise NotImplementedError("Person 3: build_vocab is not implemented")


def collate_fn(batch: list) -> dict:
    """Pad variable-width staff images to the batch max width with white (255).

    The batch also carries ``input_lengths`` and ``target_lengths`` for CTC loss.
    """
    raise NotImplementedError("Person 3: collate_fn is not implemented")
