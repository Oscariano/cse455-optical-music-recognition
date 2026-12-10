"""Tests for Daniel (P1): blur gate, illumination, deskew, and staff slicing."""
 
from __future__ import annotations
 
import json
import sys
import tempfile
import unittest
from pathlib import Path
 
import cv2
import numpy as np
from jsonschema import Draft202012Validator
 
from omr.contracts import RawFrame
from omr.cv.slicer import (
    STRIP_HEIGHT,
    BlurryFrameError,
    NoStavesFoundError,
    check_sharpness,
    clean_frame,
    crop_staff,
    deskew,
    estimate_skew,
    estimate_staff_space,
    find_staves,
    load_frame,
    manifest_path,
    normalize_illumination,
    process_frame,
)
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402
 
ROOT = Path(__file__).resolve().parents[1]
MOCK_FRAME = ROOT / "mocks" / "sample_webcam.png"
PAGE_SLICES_SCHEMA = json.loads((ROOT / "schemas" / "page_slices.schema.json").read_text())
 
 
def dark_line_rows(strip: np.ndarray) -> list[int]:
    """Rows where more than half the strip is dark, i.e. staff-line rows."""
    return [y for y in range(strip.shape[0]) if (strip[y] < 128).sum() > strip.shape[1] * 0.5]
 
 
def raw_for(path: Path, capture_id: str = "test") -> RawFrame:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return RawFrame(
        capture_id=capture_id,
        frame_path=str(path),
        resolution=[image.shape[1], image.shape[0]],
        is_mirrored=False,
    )
 
 
def mock_raw(frame_path: Path = MOCK_FRAME) -> RawFrame:
    return RawFrame(
        capture_id="cam_01",
        frame_path=str(frame_path),
        resolution=[1280, 720],
        is_mirrored=False,
    )
 
 
def mock_gray() -> np.ndarray:
    return cv2.imread(str(MOCK_FRAME), cv2.IMREAD_GRAYSCALE)
 
 
def rotate_same_size(gray: np.ndarray, angle: float) -> np.ndarray:
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=255
    )
 
 
def add_glare(gray: np.ndarray) -> np.ndarray:
    """Dim the frame toward the edges, like a desk lamp off to one side."""
    height, width = gray.shape
    yy, xx = np.mgrid[0:height, 0:width]
    light = 0.45 + 0.55 * np.exp(-((xx - 900) ** 2 + (yy - 200) ** 2) / (2 * 300**2))
    return (gray * light).clip(0, 255).astype(np.uint8)
 
 
class LoadFrameTest(unittest.TestCase):
    def test_reads_mock_as_grayscale(self) -> None:
        gray = load_frame(mock_raw())
        self.assertEqual(gray.shape, (720, 1280))
        self.assertEqual(gray.dtype, np.uint8)
 
    def test_rejects_resolution_mismatch(self) -> None:
        raw = mock_raw()
        raw.resolution = [1920, 1080]
        with self.assertRaises(ValueError):
            load_frame(raw)
 
    def test_rejects_mirrored_frame(self) -> None:
        raw = mock_raw()
        raw.is_mirrored = True
        with self.assertRaises(ValueError):
            load_frame(raw)
 
    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_frame(mock_raw(ROOT / "mocks" / "does_not_exist.png"))
 
 
class SharpnessTest(unittest.TestCase):
    def test_sharp_mock_passes(self) -> None:
        self.assertGreater(check_sharpness(mock_gray()), 80.0)
 
    def test_heavy_blur_is_rejected(self) -> None:
        blurry = cv2.GaussianBlur(mock_gray(), (15, 15), 0)
        with self.assertRaises(BlurryFrameError) as caught:
            check_sharpness(blurry)
        self.assertLess(caught.exception.sharpness, 80.0)
 
    def test_blurry_file_is_rejected_by_process_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blurry.png"
            cv2.imwrite(str(path), cv2.GaussianBlur(mock_gray(), (15, 15), 0))
            with self.assertRaises(BlurryFrameError):
                process_frame(mock_raw(path), out_dir=tmp)
 
 
class IlluminationTest(unittest.TestCase):
    def test_glare_is_flattened(self) -> None:
        clean = mock_gray()
        paper = clean > 200
        ink = clean < 60
        lit = add_glare(clean)
        self.assertLess(lit[paper].min(), 130)
 
        flat = normalize_illumination(lit)
        self.assertEqual(flat.dtype, np.uint8)
        self.assertEqual(flat.shape, clean.shape)
        self.assertGreater(np.percentile(flat[paper], 1), 230)
        self.assertLess(flat[ink].mean(), 30)
 
    def test_output_is_not_binarized(self) -> None:
        soft = cv2.GaussianBlur(mock_gray(), (3, 3), 0)
        flat = normalize_illumination(soft)
        self.assertGreater(len(np.unique(flat)), 2)
 
 
class DeskewTest(unittest.TestCase):
    def test_estimates_known_tilts(self) -> None:
        gray = mock_gray()
        for tilt in (-12.0, -5.0, -2.0, 3.7, 8.0, 14.0):
            with self.subTest(tilt=tilt):
                correction = estimate_skew(rotate_same_size(gray, tilt))
                self.assertAlmostEqual(correction, -tilt, delta=0.3)
 
    def test_level_page_is_left_alone(self) -> None:
        gray = mock_gray()
        image, angle = deskew(gray)
        self.assertEqual(angle, 0.0)
        self.assertIs(image, gray)
 
    def test_rotation_keeps_white_border_and_whole_page(self) -> None:
        tilted = rotate_same_size(mock_gray(), 6.0)
        image, angle = deskew(tilted)
        self.assertAlmostEqual(angle, -6.0, delta=0.3)
        self.assertGreater(image.shape[0], tilted.shape[0])
        self.assertGreater(image.shape[1], tilted.shape[1])
        corners = [image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]]
        self.assertTrue(all(value == 255 for value in corners))
 
 
class CleanFrameTest(unittest.TestCase):
    def test_mock_frame_end_to_end(self) -> None:
        result = clean_frame(mock_raw())
        self.assertEqual(result.capture_id, "cam_01")
        self.assertEqual(result.rotation_deg, 0.0)
        self.assertEqual(result.image.shape, (720, 1280))
        self.assertGreater(np.median(result.image), 240)
 
    def test_glare_and_tilt_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messy.png"
            cv2.imwrite(str(path), add_glare(rotate_same_size(mock_gray(), -4.0)))
            result = clean_frame(mock_raw(path))
        self.assertAlmostEqual(result.rotation_deg, 4.0, delta=0.3)
        self.assertGreater(np.median(result.image), 240)
 
 
if __name__ == "__main__":
    unittest.main()
 
 
class FindStavesTest(unittest.TestCase):
    def test_mock_frame_lines(self) -> None:
        boxes = find_staves(mock_gray())
        self.assertEqual(len(boxes), 2)
        self.assertEqual([round(r) for r in boxes[0].line_rows], [180, 196, 212, 228, 244])
        self.assertEqual([round(r) for r in boxes[1].line_rows], [460, 476, 492, 508, 524])
        for box in boxes:
            self.assertAlmostEqual(box.x0, 90, delta=2)
            self.assertAlmostEqual(box.x1, 1190, delta=2)
 
    def test_title_beams_and_ledger_lines_are_not_staves(self) -> None:
        page = synthetic.draw_page()
        boxes = find_staves(page.image)
        self.assertEqual(len(boxes), 2)
        for box, lines in zip(boxes, page.staff_lines, strict=True):
            np.testing.assert_allclose(box.line_rows, lines, atol=1.0)
 
    def test_finds_four_small_staves(self) -> None:
        page = synthetic.draw_page(staff_tops=(120, 260, 400, 540), space=10)
        boxes = find_staves(page.image)
        self.assertEqual(len(boxes), 4)
        tops = [box.top for box in boxes]
        self.assertEqual(tops, sorted(tops))
 
    def test_estimates_staff_space(self) -> None:
        self.assertAlmostEqual(estimate_staff_space(mock_gray()), 16.0, delta=0.5)
        small = synthetic.shrink(synthetic.draw_page(space=16).image, 0.25)
        self.assertAlmostEqual(estimate_staff_space(small), 4.0, delta=0.5)
 
    def test_tiny_page_with_4px_staff_space(self) -> None:
        """Regression: a 4px staff space used to be rejected as too small."""
        page = synthetic.draw_page(staff_tops=(120, 260, 400, 540), space=16)
        small = synthetic.shrink(page.image, 0.25)
        boxes = find_staves(small)
        self.assertEqual(len(boxes), 4)
        for box, lines in zip(boxes, page.staff_lines, strict=True):
            np.testing.assert_allclose(box.line_rows, np.array(lines) / 4, atol=1.0)
 
    def test_bent_page_keeps_full_staff_width(self) -> None:
        """Regression: lines drifting a few px across a bent page cut the staff short."""
        page = synthetic.draw_page(staff_tops=(150, 350, 550), space=12)
        bent = synthetic.bend(page.image, drop=8)
        boxes = find_staves(bent)
        self.assertEqual(len(boxes), 3)
        for box in boxes:
            self.assertLess(box.x0, 100)
            self.assertGreater(box.x1, 1170)
 
    def test_blank_page_has_no_staves(self) -> None:
        blank = np.full((720, 1280), 255, dtype=np.uint8)
        self.assertEqual(find_staves(blank), [])

    def test_perspective_page_keeps_every_staff(self) -> None:
        """Staff lines that fan out still come back as separate staves, top to bottom.

        A horizontal projection of this warp finds nothing, because no staff is level.
        """
        page = synthetic.draw_page(staff_tops=(100, 240, 380, 520), space=14, left=90, right=1180)
        height, width = page.image.shape
        source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        dest = np.float32([[40, 10], [width - 40, 70], [width - 20, height - 10], [20, height - 40]])
        warped = cv2.warpPerspective(
            page.image,
            cv2.getPerspectiveTransform(source, dest),
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderValue=255,
        )
        boxes = find_staves(warped)
        self.assertGreaterEqual(len(boxes), 3)
        self.assertLessEqual(len(boxes), 4)
        tops = [box.reading_top() for box in boxes]
        self.assertEqual(tops, sorted(tops))
        self.assertTrue(any(abs(box.angle) > 1 for box in boxes))
 
 
class CropStaffTest(unittest.TestCase):
    def test_strip_matches_mock_layout(self) -> None:
        """The mock strips put the staff lines at rows 36-93 of 128."""
        gray = mock_gray()
        box = find_staves(gray)[0]
        strip = crop_staff(gray, box, -np.inf, np.inf)
        self.assertEqual(strip.shape[0], STRIP_HEIGHT)
        rows = dark_line_rows(strip)
        self.assertAlmostEqual(rows[0], 36, delta=2)
        self.assertAlmostEqual(rows[-1], 93, delta=2)
        self.assertAlmostEqual(strip.shape[1], 1024, delta=30)
 
    def test_ledger_notes_are_kept(self) -> None:
        page = synthetic.draw_page()
        box = find_staves(page.image)[0]
        strip = crop_staff(page.image, box, -np.inf, np.inf)
        rows = dark_line_rows(strip)
        top_line, bottom_line = rows[0], rows[-1]
        # Notes on the second ledger line sit 2 spaces past the staff. Their
        # noteheads (and the ledger line itself) must be inside the strip.
        space = (bottom_line - top_line) / 4
        second_ledger_above = int(round(top_line - 2 * space))
        second_ledger_below = int(round(bottom_line + 2 * space))
        self.assertGreaterEqual(second_ledger_above, 1)
        self.assertLessEqual(second_ledger_below, STRIP_HEIGHT - 2)
        band_above = strip[second_ledger_above - 1 : second_ledger_above + 2]
        band_below = strip[second_ledger_below - 1 : second_ledger_below + 2]
        self.assertGreater((band_above < 128).sum(), 0)
        self.assertGreater((band_below < 128).sum(), 0)
 
    def test_neighbour_staff_lines_never_leak_in(self) -> None:
        page = synthetic.draw_page(staff_tops=(200, 340))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "close.png"
            cv2.imwrite(str(path), page.image)
            pages = process_frame(raw_for(path), out_dir=tmp)
            for staff in pages.staves:
                strip = cv2.imread(staff.image_path, cv2.IMREAD_GRAYSCALE)
                rows = dark_line_rows(strip)
                line_groups = [r for i, r in enumerate(rows) if i == 0 or r - rows[i - 1] > 2]
                self.assertEqual(len(line_groups), 5, f"staff {staff.staff_index} has {line_groups}")
 
 
class ProcessFrameTest(unittest.TestCase):
    def check_contract(self, pages, out_dir: str, expected_staves: int, capture_id: str) -> None:
        self.assertEqual(pages.page_id, capture_id)
        self.assertEqual(len(pages.staves), expected_staves)
        self.assertEqual([s.staff_index for s in pages.staves], list(range(expected_staves)))
 
        manifest = json.loads(manifest_path(capture_id, out_dir).read_text())
        errors = list(Draft202012Validator(PAGE_SLICES_SCHEMA).iter_errors(manifest))
        self.assertEqual(errors, [], errors[0].message if errors else "")
 
        for staff in pages.staves:
            strip = cv2.imread(staff.image_path, cv2.IMREAD_UNCHANGED)
            self.assertEqual(strip.ndim, 2, "strip must be single-channel grayscale")
            self.assertEqual(strip.shape, (128, staff.width))
            self.assertGreaterEqual(staff.width, 8)
            self.assertGreater(np.median(strip), 230, "background must be white")
            self.assertLess(strip.min(), 60, "ink must be dark")
            self.assertEqual(len(np.unique(strip)) > 2, True, "strip must not be binarized")
 
    def test_mock_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pages = process_frame(mock_raw(), out_dir=tmp)
            self.check_contract(pages, tmp, 2, "cam_01")
            self.assertEqual(
                [Path(s.image_path).name for s in pages.staves],
                ["cam_01_staff_0.png", "cam_01_staff_1.png"],
            )
 
    def test_messy_webcam_frames(self) -> None:
        cases = {
            "720p": (synthetic.draw_page(), 2),
            "1080p": (
                synthetic.draw_page(1920, 1080, staff_tops=(300, 650), space=24, left=130, right=1790),
                2,
            ),
            "four_small": (synthetic.draw_page(staff_tops=(120, 260, 400, 540), space=10), 4),
            "bent": (synthetic.Page(image=synthetic.bend(synthetic.draw_page().image, drop=10)), 2),
        }
        for name, (page, count) in cases.items():
            for angle in (-5.0, 3.0):
                with self.subTest(case=name, angle=angle), tempfile.TemporaryDirectory() as tmp:
                    frame = synthetic.webcam(synthetic.glare(synthetic.tilt(page.image, angle)))
                    path = Path(tmp) / f"{name}.png"
                    cv2.imwrite(str(path), frame)
                    pages = process_frame(raw_for(path, name), out_dir=tmp)
                    self.check_contract(pages, tmp, count, name)
 
    def test_blank_frame_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.png"
            noisy_blank = synthetic.webcam(np.full((720, 1280), 230, dtype=np.uint8))
            noisy_blank = cv2.putText(noisy_blank, "no music here", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 3)
            cv2.imwrite(str(path), noisy_blank)
            with self.assertRaises(NoStavesFoundError):
                process_frame(raw_for(path), out_dir=tmp)
 