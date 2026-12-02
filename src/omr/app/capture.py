"""Person 4: capture one unmirrored webcam frame and write RawFrame."""

from __future__ import annotations

from omr.contracts import RawFrame


def capture_webcam_frame(device_index: int = 0) -> RawFrame:
    """Open a local webcam at 1280x720 or 1920x1080 and save an unmirrored frame.

    The returned ``is_mirrored`` flag is false. Capture stays on this machine.
    """
    raise NotImplementedError("Person 4: capture_webcam_frame is not implemented")
