"""Person 1: turn one unmirrored webcam frame into 128px staff strips."""

from __future__ import annotations

from omr.contracts import PageSlices, RawFrame


def process_frame(raw: RawFrame) -> PageSlices:
    """Clean a webcam frame and slice it into grayscale staff strips.

    ``raw.is_mirrored`` is false before this runs. ``page_id`` on the result
    is a copy of ``raw.capture_id``. Strips are height 128, white background
    (255) and dark ink (0), ordered top to bottom.
    """
    raise NotImplementedError("Person 1: process_frame is not implemented")
