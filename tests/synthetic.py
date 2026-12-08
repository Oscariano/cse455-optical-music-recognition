"""Draw fake webcam frames of printed staves for the slicer tests.
 
These are harder than ``mocks/sample_webcam.png``: noteheads above and below
the staff with ledger lines, stems, beams, a title line, adjustable staff
spacing, and optional glare, tilt, blur, and sensor noise.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass, field
 
import cv2
import numpy as np
 
 
@dataclass
class Page:
    image: np.ndarray
    # Five line rows per staff, top to bottom, before any tilt is applied.
    staff_lines: list[list[int]] = field(default_factory=list)
    # (x, y) of noteheads drawn above or below each staff.
    outside_notes: list[list[tuple[int, int]]] = field(default_factory=list)
 
 
def draw_page(
    width: int = 1280,
    height: int = 720,
    staff_tops: tuple[int, ...] = (200, 450),
    space: int = 16,
    left: int = 90,
    right: int = 1190,
    title: bool = True,
    seed: int = 0,
) -> Page:
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 255, dtype=np.uint8)
    thickness = max(1, space // 8)
    page = Page(image=image)
 
    if title:
        cv2.putText(
            image, "Etude No. 3", (width // 2 - 150, max(40, staff_tops[0] - 6 * space)),
            cv2.FONT_HERSHEY_SIMPLEX, space / 12, 0, 2, cv2.LINE_AA,
        )
 
    for top in staff_tops:
        lines = [top + i * space for i in range(5)]
        page.staff_lines.append(lines)
        for y in lines:
            cv2.line(image, (left, y), (right, y), 0, thickness, cv2.LINE_AA)
        cv2.line(image, (left, lines[0]), (left, lines[-1]), 0, thickness)
        cv2.line(image, (right, lines[0]), (right, lines[-1]), 0, thickness)
        # Treble-clef stand-in: a tall stroke and loop near the start.
        cv2.ellipse(image, (left + space * 2, lines[3]), (space // 1, int(space * 1.2)), 0, 0, 360, 0, thickness + 1)
        cv2.line(image, (left + space * 2, lines[0] - space), (left + space * 2, lines[-1] + space), 0, thickness + 1)
 
        outside: list[tuple[int, int]] = []
        x = left + space * 6
        step = space * 4
        index = 0
        while x < right - space * 3:
            if index % 7 == 3:
                # Two ledger lines above: note on the second ledger line.
                y = lines[0] - 2 * space
                for ledger in (lines[0] - space, lines[0] - 2 * space):
                    cv2.line(image, (x - space, ledger), (x + space, ledger), 0, thickness)
                outside.append((x, y))
            elif index % 7 == 5:
                # Two ledger lines below.
                y = lines[-1] + 2 * space
                for ledger in (lines[-1] + space, lines[-1] + 2 * space):
                    cv2.line(image, (x - space, ledger), (x + space, ledger), 0, thickness)
                outside.append((x, y))
            else:
                y = lines[0] + int(rng.integers(0, 9)) * space // 2
            cv2.ellipse(image, (x, y), (int(space * 0.65), int(space * 0.48)), -20, 0, 360, 0, -1, cv2.LINE_AA)
            stem_up = y > lines[2]
            if stem_up:
                cv2.line(image, (x + int(space * 0.6), y), (x + int(space * 0.6), y - int(space * 3.5)), 0, thickness)
            else:
                cv2.line(image, (x - int(space * 0.6), y), (x - int(space * 0.6), y + int(space * 3.5)), 0, thickness)
            if index % 7 == 0 and x + step < right - space * 3:
                # Beam joining this note's stem to the next one.
                y_beam = lines[0] - space if stem_up else lines[-1] + space
                cv2.line(image, (x, y_beam), (x + step, y_beam), 0, max(3, space // 2))
            if index % 4 == 3:
                cv2.line(image, (x + step // 2, lines[0]), (x + step // 2, lines[-1]), 0, thickness)
            x += step
            index += 1
        page.outside_notes.append(outside)
    return page
 
 
def tilt(gray: np.ndarray, angle: float) -> np.ndarray:
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=255)
 
 
def glare(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    yy, xx = np.mgrid[0:height, 0:width]
    light = 0.45 + 0.55 * np.exp(
        -((xx - 0.7 * width) ** 2 + (yy - 0.28 * height) ** 2) / (2 * (0.23 * width) ** 2)
    )
    return (gray * light).clip(0, 255).astype(np.uint8)
 
 
def webcam(gray: np.ndarray, seed: int = 0) -> np.ndarray:
    """Soften and add noise like a 720p webcam: slight blur, sensor noise, and JPEG."""
    rng = np.random.default_rng(seed)
    soft = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    noisy = (soft + rng.normal(0, 6, soft.shape)).clip(0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
 
 
def shrink(gray: np.ndarray, factor: float) -> np.ndarray:
    """Downscale like a small screenshot or a page far from the camera."""
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
 
 
def bend(gray: np.ndarray, drop: float) -> np.ndarray:
    """Curve the page: rows sag by up to ``drop`` pixels toward the right edge."""
    height, width = gray.shape
    xs = np.arange(width, dtype=np.float32)
    offset = drop * (xs / width) ** 2
    map_x = np.tile(xs, (height, 1))
    map_y = np.arange(height, dtype=np.float32)[:, None] - offset[None, :]
    return cv2.remap(gray, map_x, map_y, cv2.INTER_CUBIC, borderValue=255)
 