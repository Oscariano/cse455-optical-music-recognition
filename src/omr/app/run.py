"""Person 4: the live loop. Webcam -> Person 1 -> Person 2 -> Person 3 -> virtual MIDI port.

Run it with::

    uv run python -m omr.app                      # webcam, plays on OMR_Live_Out
    uv run python -m omr.app --image sheet.png    # skip the webcam, use a photo
    uv run python -m omr.app --no-model           # use mocks/token_sequence.json instead of the checkpoint

Open GarageBand (or Logic / Ableton) with a software instrument track before
the first capture: it picks up the ``OMR_Live_Out`` port automatically.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from omr.app.capture import CaptureCancelled, capture_webcam_frame, open_camera, save_raw_frame
from omr.app.scheduler import TimedMessage, open_midi_output, schedule_playback
from omr.contracts import MidiPlayback, RawFrame, StaffTokens, TokenSequence

RESULT_WINDOW = "OMR result"
_PANEL_W = 1200


@dataclass
class PipelineResult:
    raw: RawFrame
    slice_paths: list[str]
    tokens: TokenSequence
    playback: MidiPlayback


@dataclass
class PlayState:
    """Shared between the playback thread and the UI thread."""

    started_at: float | None = None
    active: set[int] = field(default_factory=set)
    finished: bool = True
    stop: threading.Event = field(default_factory=threading.Event)


def run_pipeline(
    raw: RawFrame,
    *,
    checkpoint: str,
    slices_dir: str = "slices",
    output_dir: str = "output",
    beam_width: int | None = None,
    mock_tokens: str | None = None,
) -> PipelineResult:
    """RawFrame -> PageSlices -> TokenSequence -> MidiPlayback (+ .mid on disk).

    Raises Person 1's ``BlurryFrameError`` / ``NoStavesFoundError`` unchanged so
    the caller can ask the user to try again.
    """
    from omr.cv import manifest_path, process_frame
    from omr.midi.convert import tokens_to_playback

    pages = process_frame(raw, out_dir=slices_dir)
    if mock_tokens:
        payload = json.loads(Path(mock_tokens).read_text(encoding="utf-8"))
        tokens = TokenSequence(
            page_id=pages.page_id,
            staves=[StaffTokens(int(s["staff_index"]), list(s["tokens"])) for s in payload["staves"]],
        )
    else:
        from omr.model import predict_staves

        tokens = predict_staves(
            str(manifest_path(raw.capture_id, slices_dir)),
            checkpoint_path=checkpoint,
            beam_width=beam_width,
        )
    midi_path = Path(output_dir) / f"{raw.capture_id}.mid"
    playback = tokens_to_playback(tokens, str(midi_path))
    return PipelineResult(raw, [s.image_path for s in pages.staves], tokens, playback)


# ---------------------------------------------------------------- result view


def _wrap(text: str, width_chars: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width_chars:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines or [""]


def _put(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5,
         color: tuple[int, int, int] = (30, 30, 30), thickness: int = 1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_static(result: PipelineResult, width: int = _PANEL_W) -> tuple[np.ndarray, tuple[int, int]]:
    """Slices + recognized tokens + empty piano-roll area. Returns (image, roll_y_range)."""
    blocks: list[np.ndarray] = []
    header = np.full((44, width, 3), 255, np.uint8)
    events = result.playback.events
    total = max((e.start_sec + e.duration_sec for e in events), default=0.0)
    _put(header, f"{result.raw.capture_id}: {len(result.slice_paths)} staves, {len(events)} notes, "
                 f"{result.playback.tempo_bpm} BPM, {total:.1f}s -> {result.playback.midi_file_path}",
         (12, 28), 0.55, thickness=1)
    blocks.append(header)

    staves = {s.staff_index: s.tokens for s in result.tokens.staves}
    for index, path in enumerate(result.slice_paths):
        strip = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if strip is None:
            continue
        scale = min(1.0, (width - 24) / strip.shape[1])
        strip = cv2.resize(strip, (max(1, int(strip.shape[1] * scale)), max(1, int(strip.shape[0] * scale))))
        row = np.full((strip.shape[0] + 12, width, 3), 255, np.uint8)
        row[6:6 + strip.shape[0], 12:12 + strip.shape[1]] = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
        blocks.append(row)
        label = f"staff {index + 1}: " + (" ".join(staves.get(index, [])) or "(no tokens)")
        lines = _wrap(label, width // 8)
        text = np.full((18 * len(lines) + 10, width, 3), 255, np.uint8)
        for i, line in enumerate(lines):
            _put(text, line, (12, 18 + 18 * i), 0.45, (90, 60, 20))
        blocks.append(text)

    roll_h = 160
    roll = np.full((roll_h, width, 3), 245, np.uint8)
    blocks.append(roll)
    footer = np.full((36, width, 3), 255, np.uint8)
    _put(footer, "R replay | C capture again | O open .mid | S stop | Q quit", (12, 24), 0.55)
    blocks.append(footer)
    image = np.vstack(blocks)
    roll_top = image.shape[0] - 36 - roll_h
    return image, (roll_top, roll_top + roll_h)


def render_roll(base: np.ndarray, roll_y: tuple[int, int], playback: MidiPlayback,
                state: PlayState, now: float, width: int = _PANEL_W) -> np.ndarray:
    """Draw note bars, highlight the notes sounding right now, and a playhead."""
    view = base.copy()
    events = playback.events
    if not events:
        return view
    top, bottom = roll_y
    total = max(e.start_sec + e.duration_sec for e in events) or 1.0
    low = min(e.pitch for e in events) - 1
    high = max(e.pitch for e in events) + 1
    x_of = lambda t: 12 + int((width - 24) * t / total)  # noqa: E731
    y_of = lambda p: bottom - 8 - int((bottom - top - 16) * (p - low) / max(1, high - low))  # noqa: E731
    for index, event in enumerate(events):
        x0, x1 = x_of(event.start_sec), max(x_of(event.start_sec + event.duration_sec) - 1, x_of(event.start_sec) + 2)
        y = y_of(event.pitch)
        color = (40, 170, 255) if index in state.active else (170, 120, 60)
        cv2.rectangle(view, (x0, y - 4), (x1, y + 4), color, -1)
    if state.started_at is not None and not state.finished:
        x = x_of(min(total, max(0.0, now - state.started_at)))
        cv2.line(view, (x, top), (x, bottom), (40, 40, 220), 2)
    return view


# ------------------------------------------------------------------ playback


def start_playback(result: PipelineResult, midi_out, state: PlayState, lead_in: float = 0.15) -> threading.Thread:
    state.stop.set()
    state.stop = threading.Event()
    state.active = set()
    state.finished = False
    state.started_at = time.perf_counter() + lead_in

    def on_message(timed: TimedMessage) -> None:
        if timed.message[0] & 0xF0 == 0x90:
            state.active.add(timed.event_index)
        else:
            state.active.discard(timed.event_index)

    def worker() -> None:
        try:
            schedule_playback(result.playback, midi_out=midi_out, stop=state.stop,
                              on_message=on_message, lead_in_sec=lead_in)
        finally:
            state.active = set()
            state.finished = True

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread


def _fit_result(image: np.ndarray, max_height: int = 900) -> np.ndarray:
    """Shrink a tall stack of staves so every line is on screen at once."""
    height, width = image.shape[:2]
    if height <= max_height:
        return image
    scale = max_height / height
    return cv2.resize(
        image,
        (max(1, int(round(width * scale))), max_height),
        interpolation=cv2.INTER_AREA,
    )


def show_result(result: PipelineResult, midi_out) -> str:
    """Show slices/tokens/piano roll and play. Returns 'capture' or 'quit'."""
    base, roll_y = render_static(result)
    state = PlayState()
    if midi_out is not None and result.playback.events:
        start_playback(result, midi_out, state)
    try:
        while True:
            frame = render_roll(base, roll_y, result.playback, state, time.perf_counter())
            cv2.imshow(RESULT_WINDOW, _fit_result(frame))
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                return "quit"
            if key in (ord("c"), 32):
                return "capture"
            if key == ord("r") and midi_out is not None:
                start_playback(result, midi_out, state)
            elif key == ord("s"):
                state.stop.set()
            elif key == ord("o"):
                _open_file(result.playback.midi_file_path)
    finally:
        state.stop.set()
        cv2.destroyWindow(RESULT_WINDOW)


def _open_file(path: str) -> None:
    """Open the .mid in the default app (GarageBand on a Mac)."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif sys.platform.startswith("win"):
        subprocess.Popen(["cmd", "/c", "start", "", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ---------------------------------------------------------------------- main


def raw_from_image(image_path: str, out_dir: str = "captures") -> RawFrame:
    """Use a photo or screenshot instead of the webcam (handy as a demo backup)."""
    frame = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(image_path)
    capture_id = Path(image_path).stem.replace(" ", "_") or "image"
    return save_raw_frame(frame, capture_id, out_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Webcam sheet music -> live MIDI.")
    parser.add_argument("--device", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--image", help="run once on an image file instead of the webcam")
    parser.add_argument("--checkpoint", default="checkpoints/staff_recognizer.pt")
    parser.add_argument("--beam", type=int, default=None, help="beam width (default greedy)")
    parser.add_argument("--port", default="OMR_Live_Out", help="virtual MIDI port name, or part of an existing one (e.g. IAC)")
    parser.add_argument("--no-midi", action="store_true", help="do not open a MIDI port")
    parser.add_argument("--no-model", action="store_true", help="use mocks/token_sequence.json instead of the checkpoint")
    parser.add_argument("--flip", action="store_true", help="start with the webcam feed flipped")
    parser.add_argument("--auto", action="store_true", help="start with auto-capture on")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mock_tokens = "mocks/token_sequence.json" if args.no_model else None
    if not mock_tokens and not Path(args.checkpoint).is_file():
        sys.exit(f"Checkpoint not found at {args.checkpoint}. Put Oscar's staff_recognizer.pt there, "
                 "or pass --no-model to try the UI with mock tokens.")

    midi_out = None
    if not args.no_midi:
        try:
            midi_out = open_midi_output(args.port)
            print(f"MIDI out ready on {args.port!r}. Arm a software instrument track in GarageBand.")
        except Exception as exc:  # keep the demo running; O still opens the .mid file
            print(f"MIDI port unavailable ({exc}). Continuing without live playback; press O to open the .mid.")

    from omr.cv import BlurryFrameError, NoStavesFoundError

    def process(raw: RawFrame) -> PipelineResult | str:
        try:
            return run_pipeline(raw, checkpoint=args.checkpoint, beam_width=args.beam, mock_tokens=mock_tokens)
        except BlurryFrameError:
            return "Too blurry - hold the sheet still and try again"
        except NoStavesFoundError:
            return "No staff found - fit the whole page inside the box"

    try:
        if args.image:
            outcome = process(raw_from_image(args.image))
            if isinstance(outcome, str):
                sys.exit(outcome)
            show_result(outcome, midi_out)
            return

        cap = open_camera(args.device)
        status = ""
        try:
            while True:
                try:
                    raw = capture_webcam_frame(cap=cap, flip=args.flip, auto_capture=args.auto, status=status)
                except CaptureCancelled:
                    return
                status = "Processing..."
                outcome = process(raw)
                if isinstance(outcome, str):
                    status = outcome
                    continue
                status = ""
                cv2.destroyWindow("OMR capture")
                if show_result(outcome, midi_out) == "quit":
                    return
        finally:
            cap.release()
    finally:
        cv2.destroyAllWindows()
        if midi_out is not None:
            midi_out.close_port()


if __name__ == "__main__":
    main()
