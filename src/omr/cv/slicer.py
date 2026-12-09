"""Daniel Fanaru (P1): turn one unmirrored webcam frame into 128px staff strips.
 
The pipeline has four steps. Steps 1-3 live here as separate functions so
each one can be tested and tuned on its own:
 
1. ``load_frame`` and ``check_sharpness``: read the capture, confirm it matches
   its ``RawFrame``, and reject blurry frames.
2. ``normalize_illumination``: flatten uneven lighting and glare so the paper
   is white and the ink is dark, without binarizing.
3. ``estimate_skew`` and ``deskew``: level a page held at a slight tilt.
4. ``find_staves`` and ``crop_staff``: locate each 5-line staff with a
   horizontal projection profile and cut it into a 128px-tall strip.
 
``clean_frame`` runs steps 1-3. ``process_frame`` runs all four, writes the
strips and the PageSlices JSON, and returns the PageSlices.
"""
 
from __future__ import annotations
 
import json
from dataclasses import asdict, dataclass
from pathlib import Path
 
import cv2
import numpy as np
 
from omr.contracts import PageSlices, RawFrame, StaffSlice
 
# Step 1. Variance of the Laplacian below this means the frame is too blurry.
# 80 is a starting point; tune it on real webcam captures.
BLUR_THRESHOLD = 80.0
 
# Step 2. The closing kernel must be wider than the thickest ink (noteheads,
# beams) so that closing erases the ink and leaves only the background light.
BACKGROUND_KERNEL = 35
CLAHE_CLIP_LIMIT = 1.5
CLAHE_TILE_GRID = (8, 8)
 
# Step 3. Only correct tilts in this range. Below the minimum the rotation
# would just blur the image; above the maximum the user is holding the page
# wrong and the guide box should catch it.
MIN_SKEW_DEG = 0.5
MAX_SKEW_DEG = 15.0
SKEW_COARSE_STEP = 1.0
SKEW_FINE_STEP = 0.1
SKEW_WORK_WIDTH = 640
 
# Step 4. Distances are in staff spaces (the gap between two staff lines), so
# they scale with how close the page is held to the camera.
STRIP_HEIGHT = 128
# Staves are found on a copy resized so the staff space is about this many
# pixels, so the fixed pixel settings below work at any distance or
# resolution. The resize factor is kept within [MIN_SCALE, MAX_SCALE].
TARGET_SPACE = 16.0
MIN_SCALE = 0.25
MAX_SCALE = 4.0
# Each staff is levelled on its own after cropping, for pages that bend.
LOCAL_SKEW_MAX_DEG = 3.0
LOCAL_SKEW_MIN_DEG = 0.2
# Horizontal opening kernel, as a fraction of frame width. Keeps long
# horizontal runs (staff lines) and removes noteheads, stems, and text.
LINE_KERNEL_FRACTION = 1 / 25
# A row counts as a staff line if its line-pixel count is at least this
# fraction of the strongest row.
LINE_PEAK_FRACTION = 0.35
# Smoothing for the row profile, at the TARGET_SPACE scale. Merges a line
# that is spread over a few rows (slight tilt or bend) into one peak.
PROFILE_SIGMA = 2.0
MIN_LINE_GAP = 4
# Pixels darker than this count as possible staff-line ink. Higher than
# Otsu so faint or anti-aliased lines in small images are not lost; the long
# horizontal opening still removes noise and everything that is not a line.
LINE_INK_THRESHOLD = 200
# Each of the four gaps inside a staff must be within this fraction of their median.
GAP_TOLERANCE = 0.35
# Room kept above the top line and below the bottom line. 2.5 spaces fits two
# ledger lines plus stems and matches the Day 1 mock strips (about 36px of
# padding around a 57px staff at height 128).
VERTICAL_PAD_SPACES = 2.5
HORIZONTAL_PAD_SPACES = 1.5
# Ignore "staves" shorter than this, which are usually beams or text.
MIN_STAFF_WIDTH_SPACES = 10
# Person 2's CRNN rejects strips narrower than 8px.
MIN_STRIP_WIDTH = 8
# This brightness percentile of a strip is taken as the paper level and
# scaled up to 255, so noisy or dim strips still have a white background.
PAPER_PERCENTILE = 75
 
 
class BlurryFrameError(ValueError):
    """The capture is too blurry to slice. Person 4 should ask the user to hold still."""
 
    def __init__(self, sharpness: float, threshold: float) -> None:
        super().__init__(
            f"frame sharpness {sharpness:.1f} is below the threshold {threshold:.1f}"
        )
        self.sharpness = sharpness
        self.threshold = threshold
 
 
class NoStavesFoundError(ValueError):
    """No 5-line staff was found. Person 4 should ask the user to hold 1-2 staves inside the guide box."""
 
 
@dataclass
class CleanFrame:
    """Result of steps 1-3, ready for staff slicing.
 
    ``image`` is grayscale uint8 with a white background and dark ink.
    ``rotation_deg`` is the rotation that was applied (0.0 if none), using
    OpenCV's convention: positive is counter-clockwise.
    """
 
    capture_id: str
    image: np.ndarray
    sharpness: float
    rotation_deg: float
 
 
# --------------------------------------------------------------------------
# Step 1: load the frame and reject blurry captures
# --------------------------------------------------------------------------
 
 
def load_frame(raw: RawFrame) -> np.ndarray:
    """Read ``raw.frame_path`` as grayscale uint8 and check it against the contract."""
    if raw.is_mirrored:
        raise ValueError(
            f"{raw.capture_id}: frame is mirrored; Person 4 must flip it before Person 1 runs"
        )
    image = cv2.imread(raw.frame_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not read frame {raw.frame_path}")
    height, width = image.shape
    if [width, height] != list(raw.resolution):
        raise ValueError(
            f"{raw.frame_path} is {width}x{height} but RawFrame says {raw.resolution}"
        )
    return image
 
 
def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian. Higher means sharper edges."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
 
 
def check_sharpness(gray: np.ndarray, threshold: float = BLUR_THRESHOLD) -> float:
    """Return the frame's sharpness, or raise ``BlurryFrameError`` if it is too low."""
    score = sharpness(gray)
    if score < threshold:
        raise BlurryFrameError(score, threshold)
    return score
 
 
# --------------------------------------------------------------------------
# Step 2: illumination and glare removal
# --------------------------------------------------------------------------
 
 
def estimate_background(gray: np.ndarray, kernel_size: int = BACKGROUND_KERNEL) -> np.ndarray:
    """Estimate the paper's lighting by closing away the dark ink."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # Smooth out the blocky edges the closing leaves behind.
    return cv2.GaussianBlur(background, (0, 0), sigmaX=kernel_size / 3)
 
 
def normalize_illumination(
    gray: np.ndarray,
    kernel_size: int = BACKGROUND_KERNEL,
    clip_limit: float = CLAHE_CLIP_LIMIT,
) -> np.ndarray:
    """Flatten lighting so the paper is close to 255 and the ink stays dark.
 
    Divides the frame by its estimated background, then applies mild CLAHE
    to restore ink contrast. The result stays grayscale (not binarized), so
    the soft edges match Camera-PrIMuS.
    """
    background = estimate_background(gray, kernel_size)
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(flat)
 
 
# --------------------------------------------------------------------------
# Step 3: coarse deskew
# --------------------------------------------------------------------------
 
 
def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Float mask with 1 on ink pixels. Used only to measure tilt, never output."""
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(np.float32)
 
 
def _profile_score(mask: np.ndarray, angle: float) -> float:
    """How sharply the row sums peak after rotating by ``angle``.
 
    Level staff lines put all their ink into a few rows, which gives large
    jumps between neighbouring row sums. Any tilt spreads that ink out.
    """
    height, width = mask.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
    profile = rotated.sum(axis=1)
    return float(np.sum(np.diff(profile) ** 2))
 
 
def estimate_skew(gray: np.ndarray, max_deg: float = MAX_SKEW_DEG) -> float:
    """Return the rotation (degrees, positive counter-clockwise) that levels the staves.
 
    Searches for the angle that makes the horizontal projection profile
    sharpest: first in ``SKEW_COARSE_STEP`` steps over ``[-max_deg, max_deg]``,
    then in ``SKEW_FINE_STEP`` steps around the best coarse angle. This uses the
    staff lines themselves, which are the longest straight lines on the page.
    """
    scale = min(1.0, SKEW_WORK_WIDTH / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = _ink_mask(small)
    if mask.sum() == 0:
        return 0.0
 
    coarse = np.arange(-max_deg, max_deg + SKEW_COARSE_STEP / 2, SKEW_COARSE_STEP)
    best = max(coarse, key=lambda angle: _profile_score(mask, angle))
 
    fine = np.arange(
        best - SKEW_COARSE_STEP, best + SKEW_COARSE_STEP + SKEW_FINE_STEP / 2, SKEW_FINE_STEP
    )
    best = max(fine, key=lambda angle: _profile_score(mask, angle))
    return round(float(best), 2)
 
 
def rotate_white(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate by ``angle`` degrees (counter-clockwise), growing the canvas so no
    corner is cut off and filling the new area with white."""
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = int(np.ceil(height * sin + width * cos))
    new_height = int(np.ceil(height * cos + width * sin))
    matrix[0, 2] += new_width / 2 - width / 2
    matrix[1, 2] += new_height / 2 - height / 2
    return cv2.warpAffine(
        gray,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
 
 
def deskew(
    gray: np.ndarray,
    min_deg: float = MIN_SKEW_DEG,
    max_deg: float = MAX_SKEW_DEG,
) -> tuple[np.ndarray, float]:
    """Level the page if its tilt is between ``min_deg`` and ``max_deg``.
 
    Returns the (possibly rotated) image and the rotation applied, which is
    0.0 when the tilt was too small to bother with.
    """
    angle = estimate_skew(gray, max_deg)
    if not min_deg <= abs(angle) <= max_deg:
        return gray, 0.0
    return rotate_white(gray, angle), angle
 
 
# --------------------------------------------------------------------------
# Steps 1-3 together, and the public entry point
# --------------------------------------------------------------------------
 
 
def clean_frame(raw: RawFrame, blur_threshold: float = BLUR_THRESHOLD) -> CleanFrame:
    """Run steps 1-3: load, reject blur, normalize lighting, and deskew."""
    gray = load_frame(raw)
    score = check_sharpness(gray, blur_threshold)
    flat = normalize_illumination(gray)
    level, angle = deskew(flat)
    return CleanFrame(capture_id=raw.capture_id, image=level, sharpness=score, rotation_deg=angle)
 
 
# --------------------------------------------------------------------------
# Step 4: find staves with a horizontal projection profile and slice them
# --------------------------------------------------------------------------
 
 
@dataclass
class StaffBox:
    """Where one staff sits in the cleaned frame.
 
    ``line_rows`` are the five staff-line centres, top to bottom. ``x0`` and
    ``x1`` are the leftmost and rightmost columns the lines cover.
    """
 
    line_rows: list[float]
    x0: int
    x1: int
 
    @property
    def top(self) -> float:
        return self.line_rows[0]
 
    @property
    def bottom(self) -> float:
        return self.line_rows[-1]
 
    @property
    def space(self) -> float:
        """Average distance between neighbouring staff lines."""
        return (self.bottom - self.top) / 4
 
 
def line_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask (0/1) of long horizontal strokes, which are mostly staff lines."""
    otsu, _ = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    level = max(otsu, LINE_INK_THRESHOLD)
    ink = (gray < level).astype(np.uint8)
    length = max(15, int(gray.shape[1] * LINE_KERNEL_FRACTION))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
 
 
def projection_profile(mask: np.ndarray, sigma: float = PROFILE_SIGMA) -> np.ndarray:
    """Row-wise count of line pixels, smoothed with a 1D Gaussian."""
    profile = mask.sum(axis=1).astype(np.float32).reshape(-1, 1)
    if sigma > 0:
        profile = cv2.GaussianBlur(profile, (1, 0), sigmaX=0, sigmaY=sigma)
    return profile.ravel()
 
 
def find_line_rows(profile: np.ndarray, peak_fraction: float = LINE_PEAK_FRACTION) -> list[float]:
    """Return the centre row of each staff-line peak in the profile."""
    if profile.max() <= 0:
        return []
    above = profile >= profile.max() * peak_fraction
    rows: list[float] = []
    y = 0
    while y < len(profile):
        if not above[y]:
            y += 1
            continue
        start = y
        while y < len(profile) and above[y]:
            y += 1
        run = np.arange(start, y)
        weights = profile[start:y]
        rows.append(float(np.average(run, weights=weights)))
    return rows
 
 
def group_staves(line_rows: list[float]) -> list[list[float]]:
    """Group line centres into staves of five evenly spaced lines.
 
    Scans top to bottom. A window of five lines is a staff if its four gaps
    are each within ``GAP_TOLERANCE`` of their median. Otherwise the window
    slides down one line, so a stray beam or text line is skipped.
    """
    staves: list[list[float]] = []
    i = 0
    while i + 5 <= len(line_rows):
        window = line_rows[i : i + 5]
        gaps = np.diff(window)
        median = float(np.median(gaps))
        if median >= MIN_LINE_GAP and np.all(np.abs(gaps - median) <= GAP_TOLERANCE * median):
            staves.append(window)
            i += 5
        else:
            i += 1
    return staves
 
 
def staff_extent(mask: np.ndarray, line_rows: list[float]) -> tuple[int, int] | None:
    """Leftmost and rightmost columns that cross at least three staff lines.
 
    Lines are counted anywhere within half a space of the staff, not just at
    their average row, so a staff whose lines drift up or down across a bent
    page keeps its full width.
    """
    space = (line_rows[-1] - line_rows[0]) / 4
    lo = max(0, int(np.floor(line_rows[0] - space / 2)))
    hi = min(mask.shape[0], int(np.ceil(line_rows[-1] + space / 2)) + 1)
    band = mask[lo:hi].astype(bool)
    if band.shape[0] == 0:
        return None
    # Count separate line crossings per column (starts of runs of line pixels).
    crossings = band[0].astype(np.int32) + (band[1:] & ~band[:-1]).sum(axis=0)
    columns = np.flatnonzero(crossings >= 3)
    if columns.size == 0:
        return None
    return int(columns[0]), int(columns[-1])
 
 
def estimate_staff_space(gray: np.ndarray, samples: int = 200) -> float | None:
    """Estimate the staff space (line-to-line distance) in pixels.
 
    Looks down a few hundred columns of the line mask and takes the most
    common distance between neighbouring line crossings. Returns None if
    there are too few lines to tell.
    """
    mask = line_mask(gray).astype(bool)
    height, width = mask.shape
    gaps: list[np.ndarray] = []
    for x in np.linspace(0, width - 1, num=min(samples, width)).astype(int):
        column = mask[:, x]
        starts = np.flatnonzero(column[1:] & ~column[:-1]) + 1
        ends = np.flatnonzero(column[:-1] & ~column[1:])
        if column[0]:
            starts = np.r_[0, starts]
        if column[-1]:
            ends = np.r_[ends, height - 1]
        if starts.size < 2:
            continue
        centres = (starts + ends) / 2
        gaps.append(np.diff(centres))
    if not gaps:
        return None
    all_gaps = np.concatenate(gaps)
    all_gaps = all_gaps[(all_gaps >= 2) & (all_gaps <= height / 8)]
    if all_gaps.size < 20:
        return None
    mode = np.bincount(np.round(all_gaps).astype(int)).argmax()
    near = all_gaps[np.abs(all_gaps - mode) <= 1]
    return float(near.mean())
 
 
def _find_staves_at_scale(gray: np.ndarray) -> list[StaffBox]:
    mask = line_mask(gray)
    rows = find_line_rows(projection_profile(mask))
    boxes: list[StaffBox] = []
    for lines in group_staves(rows):
        extent = staff_extent(mask, lines)
        if extent is None:
            continue
        box = StaffBox(line_rows=lines, x0=extent[0], x1=extent[1])
        if box.x1 - box.x0 < MIN_STAFF_WIDTH_SPACES * box.space:
            continue
        boxes.append(box)
    return boxes
 
 
def find_staves(gray: np.ndarray) -> list[StaffBox]:
    """Locate every 5-line staff in a cleaned, level frame, top to bottom.
 
    Detection runs on a copy resized so the staff space is ``TARGET_SPACE``
    pixels. The returned boxes are in the original image's coordinates.
    """
    space = estimate_staff_space(gray)
    scale = 1.0 if space is None else float(np.clip(TARGET_SPACE / space, MIN_SCALE, MAX_SCALE))
    if abs(scale - 1.0) < 0.05:
        return _find_staves_at_scale(gray)
 
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)
    return [
        StaffBox(
            line_rows=[row / scale for row in box.line_rows],
            x0=int(round(box.x0 / scale)),
            x1=int(round(box.x1 / scale)),
        )
        for box in _find_staves_at_scale(work)
    ]
 
 
def level_staff(canvas: np.ndarray, max_deg: float = LOCAL_SKEW_MAX_DEG) -> np.ndarray:
    """Rotate one cropped staff level if it is still slightly tilted.
 
    Keeps the canvas size so the staff stays centred, filling with white.
    """
    angle = estimate_skew(canvas, max_deg)
    if abs(angle) < LOCAL_SKEW_MIN_DEG:
        return canvas
    height, width = canvas.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        canvas, matrix, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )
 
 
def crop_staff(
    gray: np.ndarray,
    box: StaffBox,
    keep_top: float,
    keep_bottom: float,
    vertical_pad: float = VERTICAL_PAD_SPACES,
    horizontal_pad: float = HORIZONTAL_PAD_SPACES,
) -> np.ndarray:
    """Cut one staff out with padding and resize it to ``STRIP_HEIGHT`` rows.
 
    The crop always spans ``vertical_pad`` staff spaces above and below the
    staff, so every staff lands at the same height in its strip. Rows outside
    ``[keep_top, keep_bottom]`` (the halfway points to the neighbouring
    staves) and anything past the frame edge are filled with white, so ink
    from a neighbouring staff never leaks in.
    """
    space = box.space
    top = int(np.floor(box.top - vertical_pad * space))
    bottom = int(np.ceil(box.bottom + vertical_pad * space)) + 1
    left = int(np.floor(box.x0 - horizontal_pad * space))
    right = int(np.ceil(box.x1 + horizontal_pad * space)) + 1
 
    height, width = gray.shape
    canvas = np.full((bottom - top, right - left), 255, dtype=np.uint8)
    src_top = max(top, 0)
    if np.isfinite(keep_top):
        src_top = max(src_top, int(np.ceil(keep_top)))
    src_bottom = min(bottom, height)
    if np.isfinite(keep_bottom):
        src_bottom = min(src_bottom, int(np.floor(keep_bottom)) + 1)
    src_left, src_right = max(left, 0), min(right, width)
    if src_top < src_bottom and src_left < src_right:
        canvas[src_top - top : src_bottom - top, src_left - left : src_right - left] = gray[
            src_top:src_bottom, src_left:src_right
        ]
 
    canvas = level_staff(canvas)
 
    scale = STRIP_HEIGHT / canvas.shape[0]
    new_width = max(1, int(round(canvas.shape[1] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    strip = cv2.resize(canvas, (new_width, STRIP_HEIGHT), interpolation=interpolation)
    return whiten_paper(strip)
 
 
def whiten_paper(strip: np.ndarray, paper_percentile: float = PAPER_PERCENTILE) -> np.ndarray:
    """Scale brightness so the paper is 255, leaving the ink dark.
 
    Most of a strip is paper, so its ``paper_percentile`` brightness is the
    paper level. A clean strip is unchanged.
    """
    paper = float(np.percentile(strip, paper_percentile))
    if paper <= 0 or paper >= 255:
        return strip
    return np.clip(strip.astype(np.float32) * (255.0 / paper), 0, 255).astype(np.uint8)
 
 
def slice_staves(gray: np.ndarray, boxes: list[StaffBox]) -> list[np.ndarray]:
    """Crop every staff, keeping each one away from its neighbours' ink."""
    strips = []
    for index, box in enumerate(boxes):
        keep_top = (boxes[index - 1].bottom + box.top) / 2 if index > 0 else -np.inf
        keep_bottom = (
            (box.bottom + boxes[index + 1].top) / 2 if index + 1 < len(boxes) else np.inf
        )
        strips.append(crop_staff(gray, box, keep_top, keep_bottom))
    return strips
 
 
def manifest_path(capture_id: str, out_dir: str | Path = "slices") -> Path:
    """Where ``process_frame`` writes the PageSlices JSON for a capture."""
    return Path(out_dir) / f"{capture_id}.json"
 
 
def process_frame(
    raw: RawFrame,
    out_dir: str | Path = "slices",
    blur_threshold: float = BLUR_THRESHOLD,
) -> PageSlices:
    """Clean a webcam frame and slice it into grayscale staff strips.
 
    ``raw.is_mirrored`` is false before this runs. ``page_id`` on the result
    is a copy of ``raw.capture_id``. Strips are height 128, white background
    (255) and dark ink (0), ordered top to bottom.
 
    Writes ``{out_dir}/{capture_id}_staff_{i}.png`` for each staff and the
    PageSlices JSON at ``manifest_path(capture_id, out_dir)``, which is the
    file Person 2's ``predict_staves`` reads.
 
    Raises ``BlurryFrameError`` if the capture is too blurry and
    ``NoStavesFoundError`` if no staff is found.
    """
    clean = clean_frame(raw, blur_threshold)
    boxes = find_staves(clean.image)
    strips = [
        strip for strip in slice_staves(clean.image, boxes) if strip.shape[1] >= MIN_STRIP_WIDTH
    ]
    if not strips:
        raise NoStavesFoundError(f"{raw.capture_id}: no 5-line staff found in {raw.frame_path}")
 
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    staves = []
    for index, strip in enumerate(strips):
        path = out / f"{raw.capture_id}_staff_{index}.png"
        if not cv2.imwrite(str(path), strip):
            raise OSError(f"could not write {path}")
        staves.append(
            StaffSlice(
                staff_index=index,
                image_path=str(path),
                width=int(strip.shape[1]),
                height=int(strip.shape[0]),
            )
        )
 
    pages = PageSlices(page_id=raw.capture_id, staves=staves)
    manifest_path(raw.capture_id, out).write_text(json.dumps(asdict(pages), indent=2) + "\n")
    return pages
 