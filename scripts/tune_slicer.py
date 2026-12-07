#!/usr/bin/env python3
"""
Daniel Fanaru (Person 1)
Run slicer on a folder of real webcam photos and show what it did.
 
Usage:
    uv run python scripts/tune_slicer.py PHOTO_DIR [--out output/tune]
        [--blur-threshold 80] [--mirror]
 
For each photo this prints its sharpness score, whether the blur gate would
reject it, the rotation applied, and how many staves were found. It writes,
under --out:
 
    {name}_debug.png      the cleaned, levelled frame with each detected staff
                          line in green and each crop box in red
    {name}_staff_{i}.png  the 128px strips, exactly as process_frame saves them
 
Photos below the blur threshold are still sliced (marked REJECT) so you can
see whether the threshold is too strict. Use the sharpness column to choose
BLUR_THRESHOLD: it should sit between your sharpest blurry frame and your
blurriest usable one.
 
Use --mirror if your camera app saved the photos flipped (e.g. Photo Booth),
so the treble clefs face the right way.
"""
 
from __future__ import annotations
 
import argparse
import sys
from pathlib import Path
 
import cv2
import numpy as np
 
from omr.cv.slicer import (
    BLUR_THRESHOLD,
    HORIZONTAL_PAD_SPACES,
    VERTICAL_PAD_SPACES,
    deskew,
    find_staves,
    normalize_illumination,
    sharpness,
    slice_staves,
)
 
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
 
 
def draw_debug(gray: np.ndarray, boxes) -> np.ndarray:
    debug = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for index, box in enumerate(boxes):
        for row in box.line_rows:
            y = int(round(row))
            cv2.line(debug, (box.x0, y), (box.x1, y), (0, 200, 0), 1)
        top = int(box.top - VERTICAL_PAD_SPACES * box.space)
        bottom = int(box.bottom + VERTICAL_PAD_SPACES * box.space)
        left = int(box.x0 - HORIZONTAL_PAD_SPACES * box.space)
        right = int(box.x1 + HORIZONTAL_PAD_SPACES * box.space)
        cv2.rectangle(debug, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.putText(
            debug, f"staff {index}  space={box.space:.1f}px", (left, max(15, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
        )
    return debug
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/tune"))
    parser.add_argument("--blur-threshold", type=float, default=BLUR_THRESHOLD)
    parser.add_argument("--mirror", action="store_true", help="flip photos left-right first")
    args = parser.parse_args()
 
    photos = sorted(p for p in args.photo_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not photos:
        sys.exit(f"no photos in {args.photo_dir}")
    args.out.mkdir(parents=True, exist_ok=True)
 
    print(f"{'photo':<28} {'size':>10} {'sharpness':>10} {'gate':>7} {'rotated':>8} {'staves':>7}  strip widths")
    scores = []
    for photo in photos:
        gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{photo.name:<28} could not read")
            continue
        if args.mirror:
            gray = cv2.flip(gray, 1)
        score = sharpness(gray)
        scores.append((score, photo.name))
        gate = "pass" if score >= args.blur_threshold else "REJECT"
 
        level, angle = deskew(normalize_illumination(gray))
        boxes = find_staves(level)
        strips = slice_staves(level, boxes)
 
        cv2.imwrite(str(args.out / f"{photo.stem}_debug.png"), draw_debug(level, boxes))
        for index, strip in enumerate(strips):
            cv2.imwrite(str(args.out / f"{photo.stem}_staff_{index}.png"), strip)
 
        size = f"{gray.shape[1]}x{gray.shape[0]}"
        widths = ", ".join(str(s.shape[1]) for s in strips) or "-"
        print(f"{photo.name:<28} {size:>10} {score:>10.1f} {gate:>7} {angle:>7.1f}° {len(boxes):>7}  {widths}")
 
    print(f"\nBlur threshold: {args.blur_threshold}. Sharpness, lowest first:")
    for score, name in sorted(scores):
        marker = "  <- below threshold" if score < args.blur_threshold else ""
        print(f"  {score:>9.1f}  {name}{marker}")
    print(f"\nDebug images and strips are in {args.out}/")
 
 
if __name__ == "__main__":
    main()
 