"""Checks for Person 4's capture helpers, MIDI scheduler and pipeline glue (no webcam or MIDI device needed)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from omr.app.capture import draw_guide, guide_box, next_capture_id, save_raw_frame, to_contract_size
from omr.app.scheduler import (
    ALL_NOTES_OFF,
    NOTE_OFF,
    NOTE_ON,
    build_messages,
    load_playback,
    schedule_playback,
)
from omr.contracts import MidiPlayback, PlaybackEvent

ROOT = Path(__file__).resolve().parents[1]


class FakeMidiOut:
    def __init__(self, clock) -> None:
        self.clock = clock
        self.sent: list[tuple[float, list[int]]] = []

    def send_message(self, message: list[int]) -> None:
        self.sent.append((self.clock(), message))


class FakeClock:
    """A clock that only moves when ``sleep`` is called, so timing tests are exact."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0005)


class SchedulerTests(unittest.TestCase):
    def test_mock_playback_becomes_paired_note_messages(self) -> None:
        playback = load_playback(ROOT / "mocks" / "midi_playback.json")
        messages = build_messages(playback)
        self.assertEqual(len(messages), 2 * len(playback.events))
        times = [m.time_sec for m in messages]
        self.assertEqual(times, sorted(times))
        first = messages[0]
        self.assertEqual(first.message, (NOTE_ON, 65, 90))
        offs = [m for m in messages if m.message[0] == NOTE_OFF and m.message[1] == 65]
        self.assertAlmostEqual(offs[0].time_sec, 0.5)

    def test_note_off_sorts_before_note_on_at_the_same_time(self) -> None:
        playback = MidiPlayback("x.mid", 120, [PlaybackEvent(60, 90, 0.0, 0.5), PlaybackEvent(60, 90, 0.5, 0.5)])
        kinds = [(m.time_sec, m.message[0]) for m in build_messages(playback)]
        self.assertEqual(kinds, [(0.0, NOTE_ON), (0.5, NOTE_OFF), (0.5, NOTE_ON), (1.0, NOTE_OFF)])

    def test_messages_go_out_on_time_and_notes_are_released(self) -> None:
        clock = FakeClock()
        out = FakeMidiOut(clock)
        playback = load_playback(ROOT / "mocks" / "midi_playback.json")
        schedule_playback(playback, midi_out=out, clock=clock, sleep=clock.sleep)
        expected = build_messages(playback)
        self.assertEqual(len(out.sent), len(expected) + 1)
        for (sent_at, message), timed in zip(out.sent, expected):
            self.assertEqual(tuple(message), timed.message)
            self.assertGreaterEqual(sent_at - 100.0, timed.time_sec)
            self.assertLess(sent_at - 100.0 - timed.time_sec, 0.003)
        self.assertEqual(out.sent[-1][1][1], ALL_NOTES_OFF)

    def test_stop_ends_playback_early(self) -> None:
        clock = FakeClock()
        out = FakeMidiOut(clock)
        stop = threading.Event()
        stop.set()
        playback = load_playback(ROOT / "mocks" / "midi_playback.json")
        schedule_playback(playback, midi_out=out, stop=stop, clock=clock, sleep=clock.sleep)
        self.assertEqual([m[1][1] for m in out.sent], [ALL_NOTES_OFF])


class CaptureTests(unittest.TestCase):
    def test_saved_frame_matches_the_raw_frame_contract(self) -> None:
        frame = np.full((480, 640, 3), 200, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(next_capture_id(folder), "cam_01")
            raw = save_raw_frame(frame, next_capture_id(folder), folder)
            self.assertEqual(raw.capture_id, "cam_01")
            self.assertEqual(raw.resolution, [1280, 720])
            self.assertFalse(raw.is_mirrored)
            saved = cv2.imread(raw.frame_path)
            self.assertEqual(saved.shape[:2], (720, 1280))
            payload = json.loads((Path(folder) / "cam_01.json").read_text())
            self.assertEqual(payload["frame_path"], raw.frame_path)
            self.assertEqual(next_capture_id(folder), "cam_02")

    def test_contract_sizes_are_kept(self) -> None:
        frame = np.zeros((1080, 1920, 3), np.uint8)
        self.assertIs(to_contract_size(frame), frame)
        small = np.zeros((720, 1280, 3), np.uint8)
        self.assertIs(to_contract_size(small), small)

    def test_odd_aspect_is_letterboxed_not_stretched(self) -> None:
        frame = np.full((480, 640, 3), 10, np.uint8)
        sized = to_contract_size(frame)
        self.assertEqual(sized.shape[:2], (720, 1280))
        self.assertTrue(np.all(sized[:, 0] == 255))
        self.assertTrue(np.all(sized[:, -1] == 255))
        self.assertTrue(np.all(sized[:, 200:1000] == 10))

    def test_portrait_page_keeps_every_staff(self) -> None:
        import sys

        from omr.cv.slicer import find_staves

        sys.path.insert(0, str(ROOT / "tests"))
        import synthetic

        page = synthetic.draw_page(
            width=900,
            height=1400,
            staff_tops=(140, 340, 540, 740, 940, 1140),
            space=18,
            left=70,
            right=830,
        )
        sized = to_contract_size(cv2.cvtColor(page.image, cv2.COLOR_GRAY2BGR))
        self.assertEqual(sized.shape[:2], (1080, 1920))
        gray = cv2.cvtColor(sized, cv2.COLOR_BGR2GRAY)
        self.assertEqual(len(find_staves(gray)), 6)

    def test_guide_overlay_keeps_the_frame_size(self) -> None:
        frame = np.full((720, 1280, 3), 128, np.uint8)
        view = draw_guide(frame, "status", 0.5)
        self.assertEqual(view.shape, frame.shape)
        x0, y0, x1, y1 = guide_box(1280, 720)
        self.assertTrue(0 < x0 < x1 < 1280 and 0 < y0 < y1 < 720)
        # Tall enough for a page of staves. The old box was only ~46% of the frame.
        self.assertGreater(y1 - y0, 500)
        self.assertGreater(x1 - x0, 1000)


class PipelineTests(unittest.TestCase):
    def test_mock_webcam_frame_runs_through_slicer_and_midi(self) -> None:
        from omr.app.run import render_roll, render_static, run_pipeline, PlayState
        from omr.contracts import RawFrame

        raw_json = json.loads((ROOT / "mocks" / "raw_frame.json").read_text())
        raw_json["frame_path"] = str(ROOT / raw_json["frame_path"])
        with tempfile.TemporaryDirectory() as folder:
            result = run_pipeline(
                RawFrame(**raw_json),
                checkpoint="unused",
                slices_dir=str(Path(folder) / "slices"),
                output_dir=str(Path(folder) / "output"),
                mock_tokens=str(ROOT / "mocks" / "token_sequence.json"),
            )
            self.assertTrue(Path(result.playback.midi_file_path).is_file())
            self.assertGreater(len(result.playback.events), 0)
            base, roll_y = render_static(result)
            view = render_roll(base, roll_y, result.playback, PlayState(), 0.0)
            self.assertEqual(view.shape, base.shape)


if __name__ == "__main__":
    unittest.main()
