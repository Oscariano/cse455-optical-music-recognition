"""Person 4: schedule MidiPlayback events on a virtual MIDI port."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from omr.contracts import MidiPlayback, PlaybackEvent

NOTE_ON = 0x90
NOTE_OFF = 0x80
CONTROL_CHANGE = 0xB0
ALL_NOTES_OFF = 123

# Sleep in coarse steps, then spin for the last couple of milliseconds so each
# message lands close to its target time.
_SPIN_SEC = 0.002


class MidiSink(Protocol):
    """What ``schedule_playback`` needs from a MIDI output (``rtmidi.MidiOut`` fits)."""

    def send_message(self, message: list[int]) -> None: ...


@dataclass(frozen=True)
class TimedMessage:
    """One raw MIDI message and its time in seconds from the start of playback."""

    time_sec: float
    message: tuple[int, int, int]
    event_index: int


def load_playback(path: str | Path) -> MidiPlayback:
    """Read MidiPlayback JSON (for example ``mocks/midi_playback.json``)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return playback_from_dict(payload)


def playback_from_dict(payload: dict[str, Any]) -> MidiPlayback:
    return MidiPlayback(
        midi_file_path=str(payload["midi_file_path"]),
        tempo_bpm=int(payload["tempo_bpm"]),
        events=[
            PlaybackEvent(
                pitch=int(item["pitch"]),
                velocity=int(item["velocity"]),
                start_sec=float(item["start_sec"]),
                duration_sec=float(item["duration_sec"]),
            )
            for item in payload["events"]
        ],
    )


def build_messages(playback: MidiPlayback, channel: int = 0) -> list[TimedMessage]:
    """Turn sounding notes into time-sorted note_on / note_off messages.

    note_on (0x90) goes out at ``start_sec`` and note_off (0x80) at
    ``start_sec + duration_sec``. At equal times a note_off sorts before a
    note_on, so a repeated pitch is released before it is struck again.
    """
    channel &= 0x0F
    marks: list[tuple[float, int, TimedMessage]] = []
    for index, event in enumerate(playback.events):
        pitch = max(0, min(127, int(event.pitch)))
        velocity = max(1, min(127, int(event.velocity)))
        start = max(0.0, float(event.start_sec))
        end = start + max(0.0, float(event.duration_sec))
        marks.append((start, 1, TimedMessage(start, (NOTE_ON | channel, pitch, velocity), index)))
        marks.append((end, 0, TimedMessage(end, (NOTE_OFF | channel, pitch, 0), index)))
    marks.sort(key=lambda mark: (mark[0], mark[1]))
    return [mark[2] for mark in marks]


def open_midi_output(port_name: str = "OMR_Live_Out") -> Any:
    """Open a MIDI output for playback.

    If a port whose name contains ``port_name`` already exists (for example
    ``IAC Driver Bus 1`` when ``port_name="IAC"``), connect to it. Otherwise
    create a virtual port called ``port_name``, which GarageBand, Logic and
    Ableton on macOS see as a MIDI input right away.
    """
    import rtmidi

    midi_out = rtmidi.MidiOut()
    for index, name in enumerate(midi_out.get_ports()):
        if port_name.lower() in name.lower():
            midi_out.open_port(index)
            return midi_out
    try:
        midi_out.open_virtual_port(port_name)
    except (NotImplementedError, rtmidi.SystemError) as exc:
        available = midi_out.get_ports() or ["(none)"]
        raise RuntimeError(
            f"could not create virtual MIDI port {port_name!r} on this OS. "
            f"On Windows, start loopMIDI and pass its port name. Available ports: {available}"
        ) from exc
    return midi_out


def all_notes_off(midi_out: MidiSink, channel: int = 0) -> None:
    midi_out.send_message([CONTROL_CHANGE | (channel & 0x0F), ALL_NOTES_OFF, 0])


def schedule_playback(
    playback: MidiPlayback,
    port_name: str = "OMR_Live_Out",
    *,
    midi_out: MidiSink | None = None,
    stop: threading.Event | None = None,
    on_message: Callable[[TimedMessage], None] | None = None,
    lead_in_sec: float = 0.0,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send note_on (0x90) at ``start_sec`` and note_off (0x80) at the end of each event.

    Each message is aimed at ``t0 + time_sec`` on ``time.perf_counter()``
    rather than sleeping by deltas, so timing error does not accumulate over a
    long piece. Pass ``midi_out`` to reuse an open port (the app does this so
    the DAW stays connected between captures); otherwise ``port_name`` is opened
    and closed here. Setting ``stop`` ends playback early. Any held notes are
    released on exit.
    """
    owned = midi_out is None
    out = open_midi_output(port_name) if owned else midi_out
    try:
        messages = build_messages(playback)
        t0 = clock() + max(0.0, lead_in_sec)
        for timed in messages:
            target = t0 + timed.time_sec
            while True:
                if stop is not None and stop.is_set():
                    return
                remaining = target - clock()
                if remaining <= 0:
                    break
                # Coarse sleep, then yield (sleep(0)) for the last couple of ms.
                sleep(min(remaining - _SPIN_SEC, 0.05) if remaining > _SPIN_SEC else 0)
            out.send_message(list(timed.message))
            if on_message is not None:
                on_message(timed)
    finally:
        all_notes_off(out)
        if owned:
            close = getattr(out, "close_port", None)
            if close is not None:
                close()


def _main() -> None:
    """Play a MidiPlayback JSON file: ``uv run python -m omr.app.scheduler mocks/midi_playback.json``."""
    import argparse

    parser = argparse.ArgumentParser(description="Play MidiPlayback JSON on a virtual MIDI port.")
    parser.add_argument("playback", nargs="?", default="mocks/midi_playback.json")
    parser.add_argument("--port", default="OMR_Live_Out")
    parser.add_argument("--lead-in", type=float, default=1.0, help="seconds to wait so the DAW can connect")
    args = parser.parse_args()
    playback = load_playback(args.playback)
    print(f"Playing {len(playback.events)} notes on {args.port!r}")
    schedule_playback(playback, args.port, lead_in_sec=args.lead_in)


if __name__ == "__main__":
    _main()
