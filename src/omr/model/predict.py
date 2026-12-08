"""Person 2: recognize Camera-PrIMuS semantic tokens from a PageSlices manifest."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import torch

from omr.contracts import StaffTokens, TokenSequence
from omr.model.crnn import greedy_decode, prefix_beam_decode


def predict_staves(
    manifest_path: str,
    *,
    checkpoint_path: str | Path = "checkpoints/staff_recognizer.pt",
    device: str | torch.device | None = None,
    beam_width: int | None = None,
) -> TokenSequence:
    """Read a PageSlices manifest and return one token list per staff.

    ``manifest_path`` points at PageSlices JSON. Staff strips are variable-width
    grayscale images of height 128. Image paths are resolved from the working
    directory, then from the manifest directory. ``beam_width=None`` decodes
    greedily. A missing checkpoint raises ``FileNotFoundError``.
    """
    # Imported lazily so ``python -m omr.model.train`` is not loaded twice.
    from omr.model.train import load_checkpoint

    torch_device = torch.device("cpu" if device is None else device)
    model, itos = load_checkpoint(checkpoint_path, device=torch_device)
    model.eval()
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("PageSlices manifest must be a JSON object")
    staves_json = manifest["staves"]
    if not isinstance(staves_json, list) or not staves_json:
        raise ValueError("PageSlices manifest must contain at least one staff")
    staves: list[StaffTokens] = []
    with torch.no_grad():
        for staff in staves_json:
            image_path = _resolve_image(str(staff["image_path"]), manifest_file)
            tokens = _recognize_staff(model, itos, image_path, torch_device, beam_width)
            staves.append(StaffTokens(staff_index=int(staff["staff_index"]), tokens=tokens))
    return TokenSequence(page_id=str(manifest["page_id"]), staves=staves)


def _resolve_image(image_path: str, manifest_path: Path) -> Path:
    direct = Path(image_path)
    if direct.is_file():
        return direct
    beside_manifest = manifest_path.parent / image_path
    if beside_manifest.is_file():
        return beside_manifest
    raise FileNotFoundError(image_path)


def _load_staff(path: Path) -> torch.Tensor:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    if gray.ndim != 2 or int(gray.shape[0]) != 128:
        raise ValueError(f"expected a grayscale staff of height 128, got shape {gray.shape} from {path}")
    width = int(gray.shape[1])
    if width < 8:
        raise ValueError(f"expected width >= 8, got {width} from {path}")
    scaled = torch.from_numpy(gray).to(dtype=torch.float32).div_(255)
    return scaled.reshape(1, 1, 128, width)


def _recognize_staff(
    model,
    itos: list[str],
    path: Path,
    device: torch.device,
    beam_width: int | None,
) -> list[str]:
    image = _load_staff(path).to(device)
    output = model(image)
    if beam_width is None:
        token_ids = greedy_decode(output.log_probs, output.input_lengths)[0]
    else:
        token_ids = prefix_beam_decode(
            output.log_probs,
            output.input_lengths,
            beam_width=beam_width,
        )[0]
    tokens: list[str] = []
    for token_id in token_ids:
        if int(token_id) == 0:
            continue
        try:
            token = itos[int(token_id)]
        except IndexError as exc:
            raise ValueError(f"decoded id {token_id} is outside the checkpoint vocabulary") from exc
        tokens.append(token)
    return tokens
