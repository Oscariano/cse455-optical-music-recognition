#!/usr/bin/env python3
"""Check the Day 1 mocks against the frozen contracts.

Validates each mock JSON file with its draft 2020-12 schema, checks webcam
and staff-image size and staff polarity, and checks that mocks/sample.mid
matches the MidiPlayback events.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mido
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"
MOCKS = ROOT / "mocks"

PRINTED_STAFF0 = [
    "clef-G2",
    "keySignature-FM",
    "timeSignature-4/4",
    "note-F4_quarter",
    "note-A4_eighth",
    "note-C5_eighth",
    "barline",
    "note-Bb4_half",
    "rest-half",
    "barline",
]

PRINTED_FIRST_EVENTS = [
    {"pitch": 65, "velocity": 90, "start_sec": 0.0, "duration_sec": 0.5},
    {"pitch": 69, "velocity": 90, "start_sec": 0.5, "duration_sec": 0.25},
]


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        fail(f"{path.relative_to(ROOT)} is not valid JSON: {exc}")


def mock_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    mocks = MOCKS.resolve()
    if path != mocks and mocks not in path.parents:
        fail(f"{relative} does not point at a file under mocks/")
    if not path.is_file():
        fail(f"missing {relative}")
    return path


def validator_for(schema_name: str) -> Draft202012Validator:
    schema_path = SCHEMAS / schema_name
    schema = load_json(schema_path)
    if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        fail(f"{schema_name} is not JSON Schema draft 2020-12")
    if schema.get("additionalProperties") is not False:
        fail(f"{schema_name} must set additionalProperties to false")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        fail(f"{schema_name} is not a valid schema: {exc.message}")
    return Draft202012Validator(schema)


def require_valid(validator: Draft202012Validator, instance: dict, label: str) -> None:
    errors = sorted(validator.iter_errors(instance), key=lambda item: list(item.absolute_path))
    if errors:
        first = errors[0]
        where = "/".join(str(part) for part in first.absolute_path) or "(root)"
        fail(f"{label} failed {validator.schema['title']}: {first.message} at {where}")


def require_rejects_extra(validator: Draft202012Validator, instance: dict, label: str) -> None:
    extra = json.loads(json.dumps(instance))
    extra["not_a_field"] = 1
    if not list(validator.iter_errors(extra)):
        fail(f"{label} accepted an unknown field")


def require_rejects_at(validator: Draft202012Validator, instance: dict, label: str) -> None:
    if not list(validator.iter_errors(instance)):
        fail(f"{label} accepted an unknown field")


def staff_line_centers(gray) -> list[float]:
    height, width = gray.shape[:2]
    dark_rows = [
        y for y in range(height) if int((gray[y] < 40).sum()) > width // 2
    ]
    if not dark_rows:
        fail("image has no staff lines")
    centers: list[float] = []
    start = previous = dark_rows[0]
    for y in dark_rows[1:]:
        if y == previous + 1:
            previous = y
            continue
        centers.append((start + previous) / 2)
        start = previous = y
    centers.append((start + previous) / 2)
    return centers


def group_staves(centers: list[float]) -> list[list[float]]:
    groups: list[list[float]] = [[centers[0]]]
    for center in centers[1:]:
        if center - groups[-1][-1] < 40:
            groups[-1].append(center)
        else:
            groups.append([center])
    return groups


def check_webcam(raw: dict) -> None:
    path = mock_path(raw["frame_path"])
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        fail(f"could not read {raw['frame_path']}")
    height, width = image.shape[:2]
    if [width, height] != raw["resolution"]:
        fail(f"{raw['frame_path']} is {width}x{height}, JSON resolution is {raw['resolution']}")
    if raw["resolution"] != [1280, 720]:
        fail("sample webcam frame must be 1280x720")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    staves = group_staves(staff_line_centers(gray))
    if [len(group) for group in staves] != [5, 5]:
        fail(f"webcam frame must contain two groups of five staff lines, found {[len(group) for group in staves]}")


def check_staff_image(staff: dict) -> None:
    path = mock_path(staff["image_path"])
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        fail(f"could not read {staff['image_path']}")
    if image.ndim != 2:
        fail(f"{staff['image_path']} must be a grayscale PNG")
    height, width = image.shape
    if width != staff["width"] or height != staff["height"]:
        fail(
            f"{staff['image_path']} is {width}x{height}, "
            f"JSON says {staff['width']}x{staff['height']}"
        )
    if height != 128:
        fail(f"{staff['image_path']} height must be 128")
    if int(image.min()) != 0 or int(image.max()) != 255:
        fail(f"{staff['image_path']} must use white background 255 and dark ink 0")
    white = int((image == 255).sum())
    if white <= image.size // 2:
        fail(f"{staff['image_path']} background is not white")


def note_name(token: str) -> str | None:
    if not token.startswith("note-") or "_" not in token:
        return None
    return token.split("_", 1)[0]


def check_staff1_tokens(tokens: list[str]) -> None:
    for required in ("clef-F4", "keySignature-BbM", "timeSignature-3/4", "tie", "barline"):
        if required not in tokens:
            fail(f"staff 1 is missing {required}")
    if not any(token.startswith("note-") and token.endswith(".") for token in tokens):
        fail("staff 1 is missing a dotted note")
    for index, token in enumerate(tokens):
        if token != "tie" or index == 0 or index + 1 == len(tokens):
            continue
        left = note_name(tokens[index - 1])
        right = note_name(tokens[index + 1])
        if left is not None and left == right:
            return
    fail("staff 1 tie must sit between two notes of the same pitch")


def midi_notes(path: Path, tempo_bpm: int) -> list[dict]:
    mid = mido.MidiFile(path)
    expected_tempo = mido.bpm2tempo(tempo_bpm)
    tempo = None
    absolute_tick = 0
    pending: dict[int, list[tuple[int, int]]] = {}
    notes: list[dict] = []
    for message in mido.merge_tracks(mid.tracks):
        absolute_tick += message.time
        if message.type == "set_tempo":
            tempo = message.tempo
            continue
        is_on = message.type == "note_on" and message.velocity > 0
        is_off = message.type == "note_off" or (message.type == "note_on" and message.velocity == 0)
        if not is_on and not is_off:
            continue
        if tempo is None:
            fail("sample.mid plays a note before the tempo meta event")
        if is_on:
            pending.setdefault(message.note, []).append((absolute_tick, message.velocity))
            continue
        stack = pending.get(message.note, [])
        if not stack:
            fail(f"sample.mid has note_off for pitch {message.note} without note_on")
        start_tick, velocity = stack.pop(0)
        notes.append(
            {
                "pitch": message.note,
                "velocity": velocity,
                "start_sec": mido.tick2second(start_tick, mid.ticks_per_beat, tempo),
                "duration_sec": mido.tick2second(absolute_tick - start_tick, mid.ticks_per_beat, tempo),
            }
        )
    if tempo != expected_tempo:
        fail(f"sample.mid tempo does not match {tempo_bpm} BPM")
    for pitch, stack in pending.items():
        if stack:
            fail(f"sample.mid leaves pitch {pitch} without note_off")
    notes.sort(key=lambda note: (note["start_sec"], note["pitch"]))
    return notes


def check_events_match_midi(playback: dict) -> None:
    events = list(playback["events"])
    if events[:2] != PRINTED_FIRST_EVENTS:
        fail("the first two playback events must be pitch 65 for 0.5s then pitch 69 for 0.25s")
    notes = midi_notes(mock_path(playback["midi_file_path"]), playback["tempo_bpm"])
    if len(notes) != len(events):
        fail(f"sample.mid has {len(notes)} notes and midi_playback.json has {len(events)} events")
    for index, (event, note) in enumerate(zip(events, notes, strict=True)):
        for field in ("pitch", "velocity"):
            if event[field] != note[field]:
                fail(f"event {index} {field} is {event[field]} in JSON and {note[field]} in sample.mid")
        for field in ("start_sec", "duration_sec"):
            if abs(float(event[field]) - float(note[field])) > 1e-4:
                fail(
                    f"event {index} {field} is {event[field]} in JSON and {note[field]} in sample.mid"
                )


def main() -> None:
    pairs = [
        ("raw_frame.schema.json", MOCKS / "raw_frame.json"),
        ("page_slices.schema.json", MOCKS / "page_slices.json"),
        ("token_sequence.schema.json", MOCKS / "token_sequence.json"),
        ("midi_playback.schema.json", MOCKS / "midi_playback.json"),
    ]
    loaded: dict[str, dict] = {}
    for schema_name, mock_file in pairs:
        validator = validator_for(schema_name)
        instance = load_json(mock_file)
        label = str(mock_file.relative_to(ROOT))
        require_valid(validator, instance, label)
        require_rejects_extra(validator, instance, label)
        loaded[mock_file.name] = instance

    raw = loaded["raw_frame.json"]
    pages = loaded["page_slices.json"]
    tokens = loaded["token_sequence.json"]
    playback = loaded["midi_playback.json"]

    page_extra = json.loads(json.dumps(pages))
    page_extra["staves"][0]["not_a_field"] = 1
    require_rejects_at(validator_for("page_slices.schema.json"), page_extra, "page slice staff")
    token_extra = json.loads(json.dumps(tokens))
    token_extra["staves"][0]["not_a_field"] = 1
    require_rejects_at(validator_for("token_sequence.schema.json"), token_extra, "token staff")
    event_extra = json.loads(json.dumps(playback))
    event_extra["events"][0]["not_a_field"] = 1
    require_rejects_at(validator_for("midi_playback.schema.json"), event_extra, "playback event")

    if raw["capture_id"] != "cam_01":
        fail("raw frame capture_id must be cam_01")
    if pages["page_id"] != raw["capture_id"] or tokens["page_id"] != raw["capture_id"]:
        fail("page_id must be a copy of capture_id")
    if raw["is_mirrored"] is not False:
        fail("raw frame must be unmirrored")

    check_webcam(raw)

    indexes = [staff["staff_index"] for staff in pages["staves"]]
    if indexes != list(range(len(indexes))):
        fail(f"staves must be ordered top to bottom, found {indexes}")
    for staff in pages["staves"]:
        check_staff_image(staff)

    token_indexes = [staff["staff_index"] for staff in tokens["staves"]]
    if token_indexes != [0, 1]:
        fail(f"token sequence must contain staff 0 then staff 1, found {token_indexes}")
    if tokens["staves"][0]["tokens"] != PRINTED_STAFF0:
        fail("staff 0 tokens must be the printed F-major phrase")
    check_staff1_tokens(tokens["staves"][1]["tokens"])

    check_events_match_midi(playback)
    print("OK: schemas, images, and sample.mid match the Day 1 contracts")


if __name__ == "__main__":
    main()
