"""Person 4: capture one unmirrored webcam frame and write RawFrame."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from omr.contracts import RawFrame

WINDOW = "OMR capture"
ALLOWED_RESOLUTIONS = ((1280, 720), (1920, 1080))
# Auto-capture fires once the picture has stayed still this long.
STABLE_SEC = 1.5
# Mean absolute grayscale difference between frames (0-255) that counts as "still".
STABLE_DIFF = 2.5

_KEY_ESC = 27
_KEY_SPACE = 32


class CaptureCancelled(Exception):
    """The user closed the capture window (q or Esc)."""


def open_camera(device_index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open a webcam and ask for 1280x720 so five staff lines do not blur together."""
    cap = cv2.VideoCapture(device_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"could not open webcam {device_index}. On macOS, allow camera access for your terminal "
            "in System Settings > Privacy & Security > Camera, then restart the terminal."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def to_contract_size(frame: np.ndarray) -> np.ndarray:
    """Return a frame at an allowed RawFrame resolution (1280x720 or 1920x1080).

    Most laptop cameras honor the 1280x720 request. If one does not, the frame
    is resized to 1280x720 so Person 1 always gets a contract-sized image.
    """
    height, width = frame.shape[:2]
    if (width, height) in ALLOWED_RESOLUTIONS:
        return frame
    return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)


def guide_box(width: int, height: int) -> tuple[int, int, int, int]:
    """The alignment box (x0, y0, x1, y1): wide and short, sized for 1-2 staves."""
    box_w = int(width * 0.84)
    box_h = int(height * 0.46)
    x0 = (width - box_w) // 2
    y0 = (height - box_h) // 2
    return x0, y0, x0 + box_w, y0 + box_h


def draw_guide(frame: np.ndarray, status: str = "", progress: float = 0.0) -> np.ndarray:
    """Draw the semi-transparent alignment box, staff reference lines and help text."""
    view = frame.copy()
    height, width = view.shape[:2]
    x0, y0, x1, y1 = guide_box(width, height)

    # Dim everything outside the box so the target area stands out.
    shade = view.copy()
    shade[:] = (shade * 0.45).astype(np.uint8)
    shade[y0:y1, x0:x1] = view[y0:y1, x0:x1]
    view = cv2.addWeighted(shade, 0.85, view, 0.15, 0)

    color = (80, 220, 80) if progress >= 1.0 else (0, 200, 255)
    cv2.rectangle(view, (x0, y0), (x1, y1), color, 2)

    # Two faint 5-line staff guides showing roughly how big a staff should look.
    overlay = view.copy()
    box_h = y1 - y0
    for staff in range(2):
        top = y0 + int(box_h * (0.18 + staff * 0.45))
        gap = max(4, int(box_h * 0.035))
        for line in range(5):
            y = top + line * gap
            cv2.line(overlay, (x0 + 20, y), (x1 - 20, y), (255, 255, 255), 1, cv2.LINE_AA)
    view = cv2.addWeighted(overlay, 0.35, view, 0.65, 0)

    if progress > 0:
        bar_w = int((x1 - x0) * min(progress, 1.0))
        cv2.rectangle(view, (x0, y1 + 8), (x0 + bar_w, y1 + 14), color, -1)

    _text(view, "Hold 1-2 staves inside the box, fill its width", (x0, y0 - 14))
    _text(view, "SPACE capture | A auto-capture | F flip | Q quit", (16, height - 16), scale=0.55)
    if status:
        _text(view, status, (16, 32), color=(0, 200, 255))
    return view


def _text(img: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.7,
          color: tuple[int, int, int] = (255, 255, 255)) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = origin
    cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + base + 4), (20, 20, 20), -1)
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)


def next_capture_id(out_dir: str | Path = "captures") -> str:
    """``cam_01``, ``cam_02``, ... based on what is already in ``out_dir``."""
    used = [
        int(match.group(1))
        for path in Path(out_dir).glob("cam_*.png")
        if (match := re.fullmatch(r"cam_(\d+)", path.stem))
    ]
    return f"cam_{max(used, default=0) + 1:02d}"


def save_raw_frame(frame: np.ndarray, capture_id: str, out_dir: str | Path = "captures") -> RawFrame:
    """Write ``{out_dir}/{capture_id}.png`` plus its RawFrame JSON and return the RawFrame."""
    frame = to_contract_size(frame)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame_path = out / f"{capture_id}.png"
    if not cv2.imwrite(str(frame_path), frame):
        raise OSError(f"could not write {frame_path}")
    height, width = frame.shape[:2]
    raw = RawFrame(
        capture_id=capture_id,
        frame_path=frame_path.as_posix(),
        resolution=[int(width), int(height)],
        is_mirrored=False,
    )
    (out / f"{capture_id}.json").write_text(json.dumps(asdict(raw), indent=2) + "\n")
    return raw


def capture_webcam_frame(
    device_index: int = 0,
    *,
    cap: cv2.VideoCapture | None = None,
    out_dir: str | Path = "captures",
    capture_id: str | None = None,
    flip: bool = False,
    auto_capture: bool = False,
    status: str = "",
) -> RawFrame:
    """Open a local webcam at 1280x720 or 1920x1080 and save an unmirrored frame.

    Shows a live preview with an alignment box. SPACE captures, A toggles
    auto-capture (fires after the picture is still for 1.5 s), F flips the feed
    horizontally if it looks mirrored (treble clefs should curl to the right),
    and Q or Esc raises ``CaptureCancelled``. The saved frame is always the
    unmirrored image, so the returned ``is_mirrored`` flag is false. Capture
    stays on this machine. Pass ``cap`` to reuse an open camera.
    """
    owned = cap is None
    camera = open_camera(device_index) if owned else cap
    previous: np.ndarray | None = None
    still_since: float | None = None
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("webcam stopped returning frames")
            if flip:
                frame = cv2.flip(frame, 1)

            progress = 0.0
            if auto_capture:
                thumb = _thumb(frame)
                diff = float("inf") if previous is None else float(np.mean(cv2.absdiff(thumb, previous)))
                previous = thumb
                now = time.perf_counter()
                if diff < STABLE_DIFF:
                    still_since = still_since or now
                    progress = (now - still_since) / STABLE_SEC
                else:
                    still_since = None
            label = status or ("Auto-capture on: hold still" if auto_capture else "")
            cv2.imshow(WINDOW, draw_guide(frame, label, progress))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), _KEY_ESC):
                raise CaptureCancelled
            if key == ord("f"):
                flip = not flip
            elif key == ord("a"):
                auto_capture = not auto_capture
                still_since, previous = None, None
            if key == _KEY_SPACE or progress >= 1.0:
                return save_raw_frame(frame, capture_id or next_capture_id(out_dir), out_dir)
    finally:
        if owned:
            camera.release()
            cv2.destroyWindow(WINDOW)
