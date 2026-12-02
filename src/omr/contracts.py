"""Dataclasses for the four frozen JSON contracts.

Field names match ``schemas/`` and the printed Day 1 examples. Person 1
copies ``RawFrame.capture_id`` into ``PageSlices.page_id``. That same id
continues on ``TokenSequence.page_id``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RawFrame:
    """Person 4 to Person 1. ``resolution`` is ``[width, height]``."""

    capture_id: str
    frame_path: str
    resolution: list[int]
    is_mirrored: bool


@dataclass
class StaffSlice:
    """One grayscale staff strip. ``height`` is fixed at 128."""

    staff_index: int
    image_path: str
    width: int
    height: int


@dataclass
class PageSlices:
    """Person 1 to Person 2. Staves are ordered top to bottom."""

    page_id: str
    staves: list[StaffSlice]


@dataclass
class StaffTokens:
    """Camera-PrIMuS semantic tokens for one staff."""

    staff_index: int
    tokens: list[str]


@dataclass
class TokenSequence:
    """Person 2 to Person 3. The dict ``predict_staves`` returns."""

    page_id: str
    staves: list[StaffTokens]


@dataclass
class PlaybackEvent:
    """One sounding note. Person 4 sends note_on at ``start_sec`` and note_off at ``start_sec + duration_sec``."""

    pitch: int
    velocity: int
    start_sec: float
    duration_sec: float


@dataclass
class MidiPlayback:
    """Person 3 to Person 4. Events are sounding notes, not raw MIDI bytes."""

    midi_file_path: str
    tempo_bpm: int
    events: list[PlaybackEvent]
