#!/usr/bin/env python3
"""Report figures: preprocessing, staff boxes, and the spatial transformer.

Usage:
    uv run python scripts/demo_report_figures.py
    uv run python scripts/demo_report_figures.py --input test.jpg --output-dir report/figures

The spatial transformer is ``StaffRecognizer.stn`` (see ``omr.model.stn``).
It is not a separate checkpoint. ``load_checkpoint`` rebuilds the recognizer
from ``checkpoints/staff_recognizer.pt``, and this script runs only ``model.stn``.

Each staff tensor follows ``omr.model.predict._load_staff``: the 128px strip
from ``slice_staves``, divided by 255 into ``[0, 1]``, shaped ``(1, 1, 128, W)``
with ``W >= 4``. The saved STN image is that float output scaled back to uint8.
Compare images are the input strip on top and the rectified strip below.

``test.jpg`` is a photograph, not a webcam ``RawFrame`` at 1280x720 or
1920x1080, so the script calls the slicer functions directly (as
``tune_slicer.py`` does) and skips the resolution contract. Sharpness is
printed. A frame under the blur gate is still processed, so a screen photo
can still produce figures.

Staff boxes are the tight extent of each five-line group (``StaffBox.x0``,
``x1``, and ``line_rows``), padded by a fraction of a staff space so the
stroke does not cover the lines. A staff found at its own angle stores those
coordinates in the rotated frame; the corners are mapped back with the
inverse of ``slicer._rotation`` before drawing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from omr.cv.slicer import (
    BACKGROUND_KERNEL,
    BLUR_THRESHOLD,
    _rotation,
    deskew,
    estimate_background,
    find_staves,
    line_mask,
    normalize_illumination,
    sharpness,
    slice_staves,
)

ROOT = Path(__file__).resolve().parents[1]
# Tight padding around the five staff lines, in staff spaces. The crop used
# by the recognizer is larger (VERTICAL_PAD_SPACES); these boxes mark the
# detected staff itself.
BOX_VERTICAL_PAD_SPACES = 0.55
BOX_HORIZONTAL_PAD_SPACES = 0.4
# Angles below this are already in the cleaned frame (see slice_staves).
LEVEL_ANGLE_DEG = 0.05


def _write(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or image.size == 0:
        raise ValueError(f"refusing to write an empty image to {path}")
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def morphological_close(gray: np.ndarray) -> np.ndarray:
    """Closing step inside ``estimate_background``, before the Gaussian blur."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BACKGROUND_KERNEL, BACKGROUND_KERNEL))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def _rotate_bgr(image: np.ndarray, angle: float) -> np.ndarray:
    """Same canvas and white border as ``rotate_white``, for a color frame."""
    return cv2.merge([rotate_channel(channel, angle) for channel in cv2.split(image)])


def rotate_channel(channel: np.ndarray, angle: float) -> np.ndarray:
    from omr.cv.slicer import rotate_white

    return rotate_white(channel, angle)


def _box_corners(image_shape: tuple[int, int], box) -> np.ndarray:
    """Four corners of a tight staff box, in the cleaned image."""
    space = float(box.space)
    top = float(box.top) - BOX_VERTICAL_PAD_SPACES * space
    bottom = float(box.bottom) + BOX_VERTICAL_PAD_SPACES * space
    left = float(box.x0) - BOX_HORIZONTAL_PAD_SPACES * space
    right = float(box.x1) + BOX_HORIZONTAL_PAD_SPACES * space
    corners = np.array(
        [[left, top], [right, top], [right, bottom], [left, bottom]],
        dtype=np.float32,
    )
    if abs(float(box.angle)) < LEVEL_ANGLE_DEG:
        return corners
    matrix, _, _ = _rotation(image_shape, float(box.angle))
    full = np.eye(3, dtype=np.float64)
    full[:2] = matrix
    inverse = np.linalg.inv(full)[:2].astype(np.float32)
    return cv2.transform(corners.reshape(-1, 1, 2), inverse).reshape(-1, 2)


def draw_staff_boxes(image: np.ndarray, boxes, image_shape: tuple[int, int]) -> np.ndarray:
    """Draw one tight box per detected staff. ``image_shape`` is the gray frame."""
    canvas = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = canvas.copy()
    short_side = min(canvas.shape[:2])
    thickness = max(3, int(round(short_side / 280)))
    font_scale = max(0.7, short_side / 900)
    text_thickness = max(1, thickness // 2)
    for index, box in enumerate(boxes):
        corners = _box_corners(image_shape, box)
        pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas,
            [pts],
            isClosed=True,
            color=(0, 0, 255),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        x = int(round(float(corners[:, 0].min())))
        y = int(round(float(corners[:, 1].min())))
        cv2.putText(
            canvas,
            f"staff {index}",
            (max(0, x), max(int(28 * font_scale), y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            text_thickness,
            cv2.LINE_AA,
        )
    return canvas


def _stack_pair(top: np.ndarray, bottom: np.ndarray, gap: int = 8) -> np.ndarray:
    width = max(top.shape[1], bottom.shape[1])

    def _pad(image: np.ndarray) -> np.ndarray:
        if image.shape[1] == width:
            return image
        canvas = np.full((image.shape[0], width), 255, dtype=np.uint8)
        canvas[:, : image.shape[1]] = image
        return canvas

    spacer = np.full((gap, width), 180, dtype=np.uint8)
    return np.vstack([_pad(top), spacer, _pad(bottom)])


def save_stn_figures(strips: list[np.ndarray], checkpoint: Path, out_dir: Path) -> bool:
    """Run the trained STN on each 128px strip. Return False if it cannot run."""
    if not strips:
        print("STN did not run: no staff strips to rectify.")
        return False
    try:
        import torch
        from omr.model.train import load_checkpoint
    except Exception as exc:
        print(f"STN did not run: could not import the recognizer ({exc}).")
        return False
    if not checkpoint.is_file():
        print(f"STN did not run: checkpoint not found at {checkpoint}")
        return False

    try:
        model, _itos = load_checkpoint(checkpoint, device="cpu")
    except Exception as exc:
        print(f"STN did not run: failed to load {checkpoint} ({exc}).")
        return False

    model.eval()
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    compares: list[np.ndarray] = []
    print(f"STN checkpoint: {checkpoint}")
    with torch.no_grad():
        for index, strip in enumerate(strips):
            if strip.ndim != 2 or int(strip.shape[0]) != 128 or int(strip.shape[1]) < 4:
                print(
                    f"  staff {index}: skipped, STN expects (128, W>=4), got {tuple(strip.shape)}"
                )
                continue
            tensor = torch.from_numpy(strip).to(dtype=torch.float32).div(255).reshape(
                1, 1, 128, int(strip.shape[1])
            )
            rectified = model.stn(tensor)
            theta = model.stn.localization_matrix(tensor).reshape(-1).cpu()
            delta = float((theta - identity).abs().max())
            output = rectified[0, 0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
            diff = cv2.absdiff(strip, output)
            _write(out_dir / f"staff_{index:02d}_stn.png", output)
            _write(out_dir / f"staff_{index:02d}_stn_absdiff.png", diff)
            compares.append(_stack_pair(strip, output))
            printable = ", ".join(f"{float(value):+.4f}" for value in theta.tolist())
            print(
                f"  staff {index}: theta [{printable}]  "
                f"max |theta-I|={delta:.4f}  max |pixel delta|={int(diff.max())}"
            )

    if not compares:
        print("STN did not run: every strip was the wrong shape.")
        return False
    width = max(image.shape[1] for image in compares)
    gapped: list[np.ndarray] = []
    for index, image in enumerate(compares):
        if image.shape[1] != width:
            canvas = np.full((image.shape[0], width), 255, dtype=np.uint8)
            canvas[:, : image.shape[1]] = image
            image = canvas
        if index:
            gapped.append(np.full((16, width), 255, dtype=np.uint8))
        gapped.append(image)
    _write(out_dir / "staves_stn_compare.png", np.vstack(gapped))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "test.jpg")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "staff_recognizer.pt",
    )
    args = parser.parse_args()

    color = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    gray = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if color is None or gray is None:
        sys.exit(f"could not read {args.input}")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    score = sharpness(gray)
    gate = "pass" if score >= BLUR_THRESHOLD else "below blur gate (still processed)"
    print(f"input: {args.input}  {gray.shape[1]}x{gray.shape[0]}  sharpness {score:.1f}  {gate}")

    closed = morphological_close(gray)
    background = estimate_background(gray)
    flat = normalize_illumination(gray)
    level, angle = deskew(flat)
    mask = line_mask(level)
    boxes = find_staves(level)
    strips = [strip for strip in slice_staves(level, boxes) if strip.shape[1] >= 8]

    _write(out_dir / "01_original.png", color)
    _write(out_dir / "02_morphological_close.png", closed)
    _write(out_dir / "03_background_blur.png", background)
    _write(out_dir / "04_illumination_normalized.png", flat)
    _write(out_dir / "05_deskewed.png", level)
    _write(out_dir / "06_staff_line_mask.png", mask * 255)

    boxed_source = _rotate_bgr(color, angle) if angle != 0.0 else color
    _write(out_dir / "07_staves_boxed.png", draw_staff_boxes(boxed_source, boxes, level.shape))
    for index, strip in enumerate(strips):
        _write(out_dir / f"staff_{index:02d}_strip.png", strip)

    print(f"deskew: {angle:.2f} deg  staves: {len(boxes)}  strips: {len(strips)}")
    for index, box in enumerate(boxes):
        rows = ", ".join(f"{row:.1f}" for row in box.line_rows)
        print(
            f"  staff {index}: rows [{rows}]  x={box.x0}:{box.x1}  "
            f"space={box.space:.1f}px  angle={box.angle:.2f} deg"
        )
    if len(strips) != len(boxes):
        print(f"  note: {len(boxes) - len(strips)} staff crop(s) were narrower than 8px and dropped")

    ran = save_stn_figures(strips, args.checkpoint, out_dir)
    written = sorted(path for path in out_dir.glob("*.png") if path.stat().st_size > 0)
    print(f"\n{len(written)} png(s) in {out_dir}/")
    for path in written:
        print(f"  {path.name:<32} {path.stat().st_size:>10} bytes")
    if not ran:
        sys.exit(1)


if __name__ == "__main__":
    main()
