"""Person 4: local webcam capture and live MIDI playback."""

from omr.app.capture import capture_webcam_frame
from omr.app.scheduler import schedule_playback

__all__ = ["capture_webcam_frame", "schedule_playback"]
