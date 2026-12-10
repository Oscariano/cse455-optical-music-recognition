"""Checks for the Camera-PrIMuS loader and the semantic-to-MIDI parser."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from omr.contracts import StaffTokens, TokenSequence
from omr.data.dataset import CameraPrimusDataset, build_vocab, collate_fn
from omr.midi.convert import tokens_to_playback

ROOT = Path(__file__).resolve().parents[1]


def sequence_from(payload: dict) -> TokenSequence:
    return TokenSequence(
        page_id=payload["page_id"],
        staves=[StaffTokens(staff_index=item["staff_index"], tokens=item["tokens"]) for item in payload["staves"]],
    )


class MidiTests(unittest.TestCase):
    def test_mock_phrase_matches_the_contract(self) -> None:
        payload = json.loads((ROOT / "mocks" / "token_sequence.json").read_text(encoding="utf-8"))
        expected = json.loads((ROOT / "mocks" / "midi_playback.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            playback = tokens_to_playback(sequence_from(payload), str(Path(folder) / "cam_01.mid"))
        self.assertEqual(playback.tempo_bpm, expected["tempo_bpm"])
        self.assertEqual(len(playback.events), len(expected["events"]))
        for got, want in zip(playback.events, expected["events"], strict=True):
            self.assertEqual(got.pitch, want["pitch"])
            self.assertEqual(got.velocity, want["velocity"])
            self.assertAlmostEqual(got.start_sec, want["start_sec"], places=4)
            self.assertAlmostEqual(got.duration_sec, want["duration_sec"], places=4)

    def test_key_signature_fills_a_missing_accidental(self) -> None:
        tokens = TokenSequence(
            page_id="key",
            staves=[StaffTokens(0, ["keySignature-FM", "note-B4_quarter"])],
        )
        with tempfile.TemporaryDirectory() as folder:
            playback = tokens_to_playback(tokens, str(Path(folder) / "key.mid"))
        self.assertEqual(playback.events[0].pitch, 70)

    def test_measure_accidental_resets_at_the_barline(self) -> None:
        tokens = TokenSequence(
            page_id="acc",
            staves=[
                StaffTokens(
                    0,
                    [
                        "note-C#4_quarter",
                        "note-C4_quarter",
                        "barline",
                        "note-C4_quarter",
                    ],
                )
            ],
        )
        with tempfile.TemporaryDirectory() as folder:
            playback = tokens_to_playback(tokens, str(Path(folder) / "acc.mid"))
        pitches = [event.pitch for event in playback.events]
        self.assertEqual(pitches, [61, 61, 60])

    def test_unknown_token_is_skipped(self) -> None:
        tokens = TokenSequence(
            page_id="bad",
            staves=[StaffTokens(0, ["not-a-token", "note-C4_quarter", "note-ZZ9_whole"])],
        )
        with tempfile.TemporaryDirectory() as folder:
            playback = tokens_to_playback(tokens, str(Path(folder) / "bad.mid"))
        self.assertEqual([event.pitch for event in playback.events], [60])
        self.assertAlmostEqual(playback.events[0].duration_sec, 0.5, places=4)


class DatasetTests(unittest.TestCase):
    def test_vocab_split_and_white_padding(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_sample(root, "sample_a", 40, "clef-G2\tnote-C4_quarter\n")
            self._write_sample(root, "sample_b", 70, "clef-F4\tnote-D3_half\n")
            vocab = build_vocab(str(root))
            self.assertEqual(vocab["blank"], 0)
            self.assertTrue((root / "vocab.json").is_file())
            self.assertNotIn(0, vocab["token_to_int"].values())
            train = CameraPrimusDataset(str(root), vocab, split="train")
            val = CameraPrimusDataset(str(root), vocab, split="val")
            test = CameraPrimusDataset(str(root), vocab, split="test")
            self.assertEqual(len(train) + len(val) + len(test), 2)
            items = [ds[i] for ds in (train, val, test) for i in range(len(ds))]
            batch = collate_fn(items)
            widths = batch["input_lengths"].tolist()
            self.assertCountEqual(widths, [40, 70])
            narrow = widths.index(40)
            self.assertEqual(tuple(batch["images"].shape), (2, 1, 128, 70))
            self.assertEqual(int(batch["images"][narrow, :, :, 40:].min()), 255)
            self.assertEqual(int(batch["target_lengths"].sum()), int(batch["targets"].shape[0]))
            self.assertTrue(bool((batch["targets"] > 0).all()))

    def _write_sample(self, root: Path, name: str, width: int, semantic: str) -> None:
        folder = root / name
        folder.mkdir()
        (folder / f"{name}.semantic").write_text(semantic, encoding="utf-8")
        image = np.full((128, width), 255, dtype=np.uint8)
        image[40:50, :] = 0
        cv2.imwrite(str(folder / f"{name}.png"), image)


if __name__ == "__main__":
    unittest.main()
