# Optical music recognition

Desktop webcam pipeline for a monophonic printed sheet. One local machine captures the page, slices it into staff strips, recognizes Camera-PrIMuS semantic tokens, and plays MIDI into a DAW.

Capture stays on that machine. Person 1 de-mirrors the frame, rejects blur, normalizes illumination, and slices staves with a horizontal projection. The geometry step is that cleanup. There is no phone upload and no four-corner perspective unwarp.

Python 3.12 is pinned in `.python-version`. Dependencies live in `pyproject.toml` and `uv.lock`. There is no `requirements.txt`.

## Packages

| Path | Owner | Entry point |
| --- | --- | --- |
| `src/omr/cv/` | Person 1 | `process_frame(raw) -> PageSlices` |
| `src/omr/model/` | Person 2 | `predict_staves(manifest_path) -> TokenSequence` |
| `src/omr/data/` | Person 3 | `CameraPrimusDataset` and `build_vocab` |
| `src/omr/midi/` | Person 3 | `tokens_to_playback(tokens) -> MidiPlayback` |
| `src/omr/app/` | Person 4 | `capture_webcam_frame` and `schedule_playback` |

Shared contracts are the JSON Schemas in `schemas/` and the dataclasses in `src/omr/contracts.py`. Stubs raise `NotImplementedError`.

Person 4's window is local OpenCV. Gradio and Streamlit are optional and are not pinned. On Linux, `schedule_playback` opens a virtual ALSA MIDI port named `OMR_Live_Out` through `python-rtmidi`. FluidSynth is the fallback when no DAW is open. A source build of `python-rtmidi` needs the ALSA development headers (`libasound2-dev` on Debian and Ubuntu).

## Contracts

`RawFrame` goes from Person 4 to Person 1. `resolution` is `[width, height]`, either `[1280, 720]` or `[1920, 1080]`, and `is_mirrored` is false before Person 1 runs.

`PageSlices` goes from Person 1 to Person 2. `TokenSequence` goes from Person 2 to Person 3. Both keep the field name `page_id`. Person 1 copies `capture_id` into `page_id`, so one webcam capture can be traced through the chain. The Day 1 mocks use `cam_01` for both.

`MidiPlayback` goes from Person 3 to Person 4. Events are sounding notes with `pitch`, `velocity`, `start_sec`, and `duration_sec`. Person 4 sends `note_on` (`0x90`) at `start_sec` and `note_off` (`0x80`) at `start_sec + duration_sec`. A `tie` between two identical pitches is one sustained event.

## Image polarity

Staff strips are grayscale PNG files, height exactly 128, white background (255) and dark ink (0). Person 1 does not binarize. Staves are ordered top to bottom.

## Setup

```bash
uv sync
uv run python scripts/validate_contracts.py
uv run python -m omr.model.train
```

`uv sync` installs the locked environment, including the dev dependency `jsonschema`. Run tools with `uv run`. The train command uses Person 3's Camera-PrIMuS loader and writes `checkpoints/staff_recognizer.pt`.

Runtime directories `captures/`, `slices/`, `output/`, `data/camera-primus/`, and `checkpoints/` are gitignored. The Day 1 fixtures live under `mocks/` (`raw_frame.json`, `sample_webcam.png`, `page_slices.json`, two 128px staff PNGs, `token_sequence.json`, `midi_playback.json`, and `sample.mid`), so each person can develop before the other stages exist.
