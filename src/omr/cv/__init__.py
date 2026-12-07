"""Daniel Fanaru (P1): webcam frame cleanup and staff slicing."""
 
from omr.cv.slicer import (
    BlurryFrameError,
    CleanFrame,
    NoStavesFoundError,
    StaffBox,
    check_sharpness,
    clean_frame,
    crop_staff,
    deskew,
    estimate_skew,
    find_staves,
    manifest_path,
    normalize_illumination,
    process_frame,
    slice_staves,
)
 
__all__ = [
    "BlurryFrameError",
    "CleanFrame",
    "NoStavesFoundError",
    "StaffBox",
    "check_sharpness",
    "clean_frame",
    "crop_staff",
    "deskew",
    "estimate_skew",
    "find_staves",
    "manifest_path",
    "normalize_illumination",
    "process_frame",
    "slice_staves",
]
 