"""Person 3: parse Camera-PrIMuS semantic tokens into sounding MIDI events."""

from __future__ import annotations

import re
from pathlib import Path

import mido

from omr.contracts import MidiPlayback, PlaybackEvent, TokenSequence

# Quarter note is one beat. Seconds use tempo_bpm, default 120.
_BEATS = {
    "hundred_twenty_eighth": 1 / 32,
    "sixty_fourth": 1 / 16,
    "thirty_second": 1 / 8,
    "sixteenth": 1 / 4,
    "eighth": 1 / 2,
    "quarter": 1,
    "half": 2,
    "whole": 4,
    "double_whole": 8,
    "quadruple_whole": 16,
}
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PITCH = re.compile(r"^([A-G])([#b]?)(\d+)$")
_DEFAULT_TEMPO = 120
_VELOCITY = 90
_TICKS = 480

# Accidentals implied by a major key, or by a minor key with the same signature.
_MAJOR = {
    "CM": {},
    "GM": {"F": 1},
    "DM": {"F": 1, "C": 1},
    "AM": {"F": 1, "C": 1, "G": 1},
    "EM": {"F": 1, "C": 1, "G": 1, "D": 1},
    "BM": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1},
    "F#M": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1},
    "C#M": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1, "B": 1},
    "FM": {"B": -1},
    "BbM": {"B": -1, "E": -1},
    "EbM": {"B": -1, "E": -1, "A": -1},
    "AbM": {"B": -1, "E": -1, "A": -1, "D": -1},
    "DbM": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
    "GbM": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1},
}
_RELATIVE_MINOR = {
    "Am": "CM",
    "Em": "GM",
    "Bm": "DM",
    "F#m": "AM",
    "C#m": "EM",
    "G#m": "BM",
    "D#m": "F#M",
    "A#m": "C#M",
    "Dm": "FM",
    "Gm": "BbM",
    "Cm": "EbM",
    "Fm": "AbM",
    "Bbm": "DbM",
    "Ebm": "GbM",
}


def tokens_to_playback(tokens: TokenSequence, midi_path: str | None = None) -> MidiPlayback:
    """Track clef, key, time signature, accidentals, dots, and ties.

    A ``tie`` between two identical pitches becomes one sustained event.
    The result lists sounding notes and the path of the written ``.mid`` file.
    """
    path = Path(midi_path) if midi_path else Path("output") / f"{_safe_name(tokens.page_id)}.mid"
    tempo, events = _parse(tokens)
    _write_midi(path, events, tempo)
    _write_json(path, tempo, events)
    stored = path.as_posix()
    return MidiPlayback(midi_file_path=stored, tempo_bpm=tempo, events=events)


def _parse(tokens: TokenSequence) -> tuple[int, list[PlaybackEvent]]:
    clef = "clef-G2"
    key: dict[str, int] = {}
    measure: dict[tuple[str, int], int] = {}
    beats_per_measure = 4.0
    tempo = _DEFAULT_TEMPO
    clock = 0.0
    pending_tie = False
    events: list[PlaybackEvent] = []

    ordered = sorted(tokens.staves, key=lambda staff: staff.staff_index)
    for staff in ordered:
        for token in staff.tokens:
            if token == "barline":
                measure.clear()
                continue
            if token == "tie":
                pending_tie = True
                continue
            if token.startswith("clef-"):
                clef = token
                continue
            if token.startswith("keySignature-"):
                key = _key_map(token.split("-", 1)[1])
                continue
            if token.startswith("timeSignature-"):
                beats_per_measure = _measure_beats(token.split("-", 1)[1], beats_per_measure)
                continue
            if token.startswith("multirest-"):
                count = _leading_int(token.split("-", 1)[1])
                if count is not None and count > 0:
                    clock += count * beats_per_measure
                pending_tie = False
                continue

            kind, pitch, beats = _sound(token, key, measure)
            if kind == "rest" and beats is not None:
                clock += beats
                pending_tie = False
                continue
            if kind != "note" or pitch is None or beats is None:
                continue
            if not 0 <= pitch <= 127:
                continue
            if pending_tie and events and events[-1].pitch == pitch:
                events[-1].duration_sec += _seconds(beats, tempo)
                clock += beats
                pending_tie = False
                continue
            events.append(
                PlaybackEvent(
                    pitch=pitch,
                    velocity=_VELOCITY,
                    start_sec=_seconds(clock, tempo),
                    duration_sec=_seconds(beats, tempo),
                )
            )
            clock += beats
            pending_tie = False
    # Scientific pitch already names the octave, so the clef is state for a
    # missing header rather than an input to the MIDI number.
    _ = clef
    return tempo, events


def _sound(
    token: str,
    key: dict[str, int],
    measure: dict[tuple[str, int], int],
) -> tuple[str, int | None, float | None]:
    if token.startswith("rest-"):
        return "rest", None, _duration_beats(token.split("-", 1)[1])
    for kind in ("gracenote", "note"):
        prefix = kind + "-"
        if not token.startswith(prefix) or "_" not in token:
            continue
        body, raw_duration = token[len(prefix):].rsplit("_", 1)
        # A fermata can sit between the pitch and a dotted duration: C4_quarter._fermata
        # rsplit already keeps the duration side. Pitch is the other side.
        match = _PITCH.match(body)
        beats = _duration_beats(raw_duration)
        if match is None or beats is None:
            return "skip", None, None
        letter, accidental, octave_text = match.groups()
        octave = int(octave_text)
        if accidental == "#":
            offset = 1
            measure[(letter, octave)] = offset
        elif accidental == "b":
            offset = -1
            measure[(letter, octave)] = offset
        elif (letter, octave) in measure:
            offset = measure[(letter, octave)]
        else:
            offset = key.get(letter, 0)
        written = {1: "#", -1: "b", 0: ""}[offset if offset in (-1, 0, 1) else max(-1, min(1, offset))]
        return "note", _midi_pitch(letter, written, octave), beats
    return "skip", None, None


def _duration_beats(raw: str) -> float | None:
    text = raw
    if text.endswith("_fermata"):
        text = text[: -len("_fermata")]
    dots = 0
    while text.endswith("."):
        dots += 1
        text = text[:-1]
    beats = _BEATS.get(text)
    if beats is None:
        return None
    return beats * (2 - 0.5**dots)


def _midi_pitch(letter: str, accidental: str, octave: int) -> int:
    offset = {"#": 1, "b": -1}.get(accidental, 0)
    return (octave + 1) * 12 + _SEMITONE[letter] + offset


def _key_map(name: str) -> dict[str, int]:
    major = name if name in _MAJOR else _RELATIVE_MINOR.get(name)
    if major is None:
        return {}
    return dict(_MAJOR[major])


def _measure_beats(spec: str, current: float) -> float:
    if spec == "C":
        return 4.0
    if spec == "C/":
        return 4.0  # cut time is 2/2, which is still four quarter beats
    if "/" not in spec:
        return current
    left, right = spec.split("/", 1)
    numerator = _leading_int(left)
    denominator = _leading_int(right)
    if numerator is None or denominator is None or denominator == 0:
        return current
    return numerator * (4 / denominator)


def _leading_int(text: str) -> int | None:
    digits = []
    for char in text:
        if char.isdigit():
            digits.append(char)
        else:
            break
    if not digits:
        return None
    return int("".join(digits))


def _seconds(beats: float, tempo: int) -> float:
    return beats * (60 / tempo)


def _safe_name(page_id: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in page_id)
    return cleaned or "page"


def _write_midi(path: Path, events: list[PlaybackEvent], tempo: int) -> None:
    mid = mido.MidiFile(ticks_per_beat=_TICKS)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo), time=0))
    beat = 60 / tempo
    marks: list[tuple[int, int, int, int]] = []
    for event in events:
        start = int(round(event.start_sec / beat * _TICKS))
        end = int(round((event.start_sec + event.duration_sec) / beat * _TICKS))
        if end <= start:
            end = start + 1
        # Note-offs sort before note-ons at the same tick.
        marks.append((start, 1, event.pitch, event.velocity))
        marks.append((end, 0, event.pitch, 0))
    marks.sort()
    last = 0
    for tick, kind, pitch, velocity in marks:
        delta = tick - last
        last = tick
        message = "note_on" if kind else "note_off"
        track.append(mido.Message(message, note=pitch, velocity=velocity, time=delta))
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)


def _write_json(path: Path, tempo: int, events: list[PlaybackEvent]) -> None:
    import json

    payload = {
        "midi_file_path": path.as_posix(),
        "tempo_bpm": tempo,
        "events": [
            {
                "pitch": event.pitch,
                "velocity": event.velocity,
                "start_sec": event.start_sec,
                "duration_sec": event.duration_sec,
            }
            for event in events
        ],
    }
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
