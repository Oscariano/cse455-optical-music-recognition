"""Webcam augmentation, symbol error rate, training, and predict_staves."""

from __future__ import annotations

import inspect
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import torch
from jsonschema import Draft202012Validator
from torch.utils.data import Dataset

from omr.contracts import TokenSequence
from omr.model import (
    WebcamAugment,
    load_checkpoint,
    predict_staves,
    run_epoch,
    save_checkpoint,
    symbol_error_rate,
)
from omr.model.recognizer import StaffRecognizer
from omr.model.train import build_optimizer, main, prepare_batch, vocabulary_to_itos

ROOT = Path(__file__).resolve().parents[1]
ITOS = ["", "clef-G2", "note-C4_quarter", "barline"]


def _collate(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    images, targets = zip(*batch, strict=True)
    strips = []
    widths = []
    for image in images:
        if image.ndim == 2:
            image = image.unsqueeze(0)
        strips.append(image)
        widths.append(int(image.shape[-1]))
    max_width = max(widths)
    batched = strips[0].new_full((len(strips), 1, 128, max_width), 255)
    for index, image in enumerate(strips):
        batched[index, :, :, : image.shape[-1]] = image
    target_list = [target.to(dtype=torch.long) for target in targets]
    return {
        "images": batched,
        "widths": torch.tensor(widths, dtype=torch.long),
        "targets": torch.cat(target_list),
        "target_lengths": torch.tensor([int(target.numel()) for target in target_list], dtype=torch.long),
    }


class _SyntheticStaves(Dataset):
    def __init__(self) -> None:
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, width in enumerate((32, 40, 32, 48)):
            image = torch.randint(0, 256, (128, width)).to(dtype=torch.uint8)
            image[0, :] = 255
            image[64, width // 2] = 0
            target = torch.tensor([1 + (index % 3), 2], dtype=torch.long)
            self.samples.append((image, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[index]


def _token_payload(sequence: TokenSequence) -> dict:
    return {
        "page_id": sequence.page_id,
        "staves": [
            {"staff_index": staff.staff_index, "tokens": list(staff.tokens)}
            for staff in sequence.staves
        ],
    }


def _assert_valid_token_sequence(test: unittest.TestCase, sequence: TokenSequence, allowed: set[str]) -> None:
    schema = json.loads((ROOT / "schemas" / "token_sequence.schema.json").read_text())
    errors = list(Draft202012Validator(schema).iter_errors(_token_payload(sequence)))
    test.assertEqual(errors, [], msg="; ".join(error.message for error in errors))
    for staff in sequence.staves:
        for token in staff.tokens:
            test.assertIn(token, allowed)


class WebcamAugmentTest(unittest.TestCase):
    def test_disabled_augment_is_unchanged(self) -> None:
        image = torch.zeros(1, 128, 18)
        image[:, 20:40, 4:12] = 1
        augment = WebcamAugment(enabled=False)
        out = augment(image)
        self.assertIs(out, image)
        self.assertTrue(torch.equal(out, image))

    def test_enabled_augment_keeps_height_and_unit_interval(self) -> None:
        image = torch.ones(1, 128, 36)
        image[:, 40:90, 10:20] = 0
        for seed in range(5):
            augment = WebcamAugment(generator=torch.Generator().manual_seed(seed))
            out = augment(image)
            self.assertIsNot(out, image)
            self.assertEqual(out.shape[0], 1)
            self.assertEqual(out.shape[1], 128)
            self.assertGreaterEqual(out.shape[2], image.shape[2])
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_rotation_fills_outside_pixels_with_white(self) -> None:
        augment = WebcamAugment()
        black = torch.zeros(1, 128, 64)
        rotated = augment.rotate(black, degrees=4)
        self.assertEqual(tuple(rotated.shape), tuple(black.shape))
        for corner in (rotated[:, 0, 0], rotated[:, 0, -1], rotated[:, -1, 0], rotated[:, -1, -1]):
            self.assertGreater(float(corner), 0.9)
        self.assertLess(float(rotated[:, 64, 32]), 0.1)
        white = torch.ones(1, 128, 64)
        self.assertGreater(float(augment.rotate(white, degrees=4).min()), 0.99)

    def test_horizontal_padding_stays_white(self) -> None:
        image = torch.rand(1, 128, 12)
        padded = WebcamAugment().pad(image, left=3, right=5)
        self.assertEqual(tuple(padded.shape), (1, 128, 20))
        self.assertTrue(torch.equal(padded[:, :, :3], torch.ones(1, 128, 3)))
        self.assertTrue(torch.equal(padded[:, :, -5:], torch.ones(1, 128, 5)))
        self.assertTrue(torch.equal(padded[:, :, 3:15], image))

    def test_blur_keeps_white_background(self) -> None:
        white = torch.ones(1, 128, 20)
        augment = WebcamAugment()
        for kernel_size in (3, 5):
            blurred = augment.blur(white, kernel_size=kernel_size)
            self.assertEqual(tuple(blurred.shape), tuple(white.shape))
            self.assertTrue(torch.allclose(blurred, white, atol=1e-5))

    def test_resample_restores_shape(self) -> None:
        image = torch.rand(1, 128, 30)
        restored = WebcamAugment().resample(image, scale=0.5)
        self.assertEqual(tuple(restored.shape), tuple(image.shape))
        self.assertGreaterEqual(float(restored.min()), 0.0)
        self.assertLessEqual(float(restored.max()), 1.0)

    def test_jitter_clamps_to_unit_interval(self) -> None:
        image = torch.rand(1, 128, 16)
        out = WebcamAugment().jitter(image, brightness=5.0, contrast=4.0)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        with self.assertRaises(ValueError):
            WebcamAugment()(torch.rand(128, 16))


class SymbolErrorRateTest(unittest.TestCase):
    def test_perfect_match_is_zero(self) -> None:
        self.assertEqual(symbol_error_rate([[1, 2, 3]], [[1, 2, 3]]), 0.0)
        self.assertEqual(
            symbol_error_rate([["clef-G2", "barline"]], [["clef-G2", "barline"]]),
            0.0,
        )
        self.assertEqual(symbol_error_rate([list("kitten")], [list("sitting")]), 0.5)

    def test_known_edits(self) -> None:
        self.assertAlmostEqual(symbol_error_rate([[1, 2, 3]], [[1, 9, 3]]), 1 / 3)
        self.assertAlmostEqual(symbol_error_rate([[1, 2, 3]], [[1, 3]]), 1 / 3)
        self.assertAlmostEqual(symbol_error_rate([[1, 2]], [[1, 9, 2]]), 0.5)
        self.assertAlmostEqual(symbol_error_rate([[1, 2, 3], [4]], [[1, 2, 3], [5]]), 0.25)

    def test_empty_reference(self) -> None:
        self.assertEqual(symbol_error_rate([[]], [[]]), 0.0)
        self.assertEqual(symbol_error_rate([[], []], [[], []]), 0.0)
        self.assertEqual(symbol_error_rate([[]], [[1]]), 1.0)
        self.assertEqual(symbol_error_rate([[], []], [[], [1, 2]]), 1.0)

    def test_rejects_a_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            symbol_error_rate([[1]], [[1], [2]])


class VocabularyTest(unittest.TestCase):
    def test_zero_based_ids_shift_onto_a_blank(self) -> None:
        itos, shift = vocabulary_to_itos({"id_to_token": {0: "clef-G2", 1: "barline"}})
        self.assertTrue(shift)
        self.assertEqual(itos, ["", "clef-G2", "barline"])
        listed, listed_shift = vocabulary_to_itos({"itos": ["clef-G2", "barline"]})
        self.assertTrue(listed_shift)
        self.assertEqual(listed, ["", "clef-G2", "barline"])

    def test_one_based_ids_keep_their_indexes(self) -> None:
        itos, shift = vocabulary_to_itos({"token_to_id": {"clef-G2": 1, "barline": 2}})
        self.assertFalse(shift)
        self.assertEqual(itos, ["", "clef-G2", "barline"])

    def test_blank_already_at_zero_is_not_shifted(self) -> None:
        itos, shift = vocabulary_to_itos({"id_to_token": {0: "<blank>", 1: "clef-G2"}})
        self.assertFalse(shift)
        self.assertEqual(itos, ["<blank>", "clef-G2"])


class PrepareBatchTest(unittest.TestCase):
    def test_uint8_widths_are_scaled_and_repadded_white(self) -> None:
        images = torch.zeros(2, 128, 24, dtype=torch.uint8)
        images[0, :, :16] = 200
        images[1, :, :] = 10
        prepared = prepare_batch(
            {
                "images": images,
                "widths": [16, 24],
                "targets": torch.tensor([1, 2, 1]),
                "target_lengths": [2, 1],
            }
        )
        self.assertEqual(tuple(prepared["images"].shape), (2, 1, 128, 24))
        self.assertTrue(torch.allclose(prepared["images"][0, :, :, :16], torch.full((1, 128, 16), 200 / 255)))
        self.assertTrue(torch.equal(prepared["images"][0, :, :, 16:], torch.ones(1, 128, 8)))
        self.assertAlmostEqual(float(prepared["images"][1, 0, 0, 0]), 10 / 255)

    def test_float_staff_keeps_its_values(self) -> None:
        image = torch.full((1, 128, 16), 0.25)
        prepared = prepare_batch(
            {
                "images": image.unsqueeze(0),
                "widths": [16],
                "targets": torch.tensor([2, 2]),
                "target_lengths": [2],
            }
        )
        self.assertTrue(torch.allclose(prepared["images"], torch.full((1, 1, 128, 16), 0.25)))

    def test_float32_collate_scales_255_range_and_white_pad(self) -> None:
        images = torch.full((2, 1, 128, 40), 255.0, dtype=torch.float32)
        images[0, :, :, :16] = 200
        images[1, :, :, :28] = 10
        images[1, 0, 64, 4] = 255
        prepared = prepare_batch(
            {
                "images": images,
                "input_lengths": [24, 32],
                "targets": torch.tensor([1, 2, 1]),
                "target_lengths": [2, 1],
            }
        )
        self.assertEqual(prepared["images"].dtype, torch.float32)
        self.assertEqual(tuple(prepared["images"].shape), (2, 1, 128, 32))
        self.assertGreaterEqual(float(prepared["images"].min()), 0.0)
        self.assertLessEqual(float(prepared["images"].max()), 1.0)
        self.assertTrue(
            torch.allclose(prepared["images"][0, :, :, :16], torch.full((1, 128, 16), 200 / 255))
        )
        self.assertTrue(torch.equal(prepared["images"][0, :, :, 16:], torch.ones(1, 128, 16)))
        self.assertAlmostEqual(float(prepared["images"][1, 0, 0, 0]), 10 / 255)
        self.assertEqual(float(prepared["images"][1, 0, 64, 4]), 1.0)

    def test_input_lengths_alias_and_zero_based_shift(self) -> None:
        images = torch.full((1, 1, 128, 16), 255, dtype=torch.uint8)
        prepared = prepare_batch(
            {
                "images": images,
                "input_lengths": torch.tensor([16]),
                "targets": torch.zeros(1, dtype=torch.long),
                "target_lengths": torch.tensor([1]),
            },
            shift_targets=True,
        )
        self.assertEqual(prepared["targets"].tolist(), [1])
        self.assertEqual(float(prepared["images"][0, 0, 0, 0]), 1.0)

    def test_augmented_padding_stays_white(self) -> None:
        prepared = prepare_batch(
            {
                "images": torch.zeros(1, 1, 128, 16),
                "widths": [16],
                "targets": torch.tensor([1]),
                "target_lengths": [1],
            },
            augment=WebcamAugment(min_pad=3, max_pad=3),
        )
        self.assertEqual(int(prepared["widths"][0]), 22)
        self.assertTrue(torch.equal(prepared["images"][0, :, :, :3], torch.ones(1, 128, 3)))
        self.assertTrue(torch.equal(prepared["images"][0, :, :, -3:], torch.ones(1, 128, 3)))


class TrainLoopTest(unittest.TestCase):
    def test_train_help_does_not_touch_the_dataset_stub(self) -> None:
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(["--help"])
        self.assertEqual(caught.exception.code, 0)

    def test_synthetic_steps_checkpoint_and_mock_inference(self) -> None:
        torch.manual_seed(0)
        dataset = _SyntheticStaves()
        model = StaffRecognizer(len(ITOS))
        optimizer = build_optimizer(model)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-3, 1e-4])
        metrics = run_epoch(
            model,
            dataset,
            _collate,
            optimizer,
            augment=WebcamAugment(generator=torch.Generator().manual_seed(0)),
            device="cpu",
            batch_size=2,
        )
        loss, ser = metrics
        self.assertTrue(model.training)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(loss, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(ser)))
        self.assertGreaterEqual(ser, 0.0)
        classifier_grad = model.crnn.classifier.weight.grad
        head_grad = model.stn.fc_loc.weight.grad
        self.assertIsNotNone(classifier_grad)
        self.assertIsNotNone(head_grad)
        assert classifier_grad is not None and head_grad is not None
        self.assertGreater(float(classifier_grad.abs().sum()), 0.0)
        self.assertGreater(float(head_grad.abs().sum()), 0.0)

        evaluation = run_epoch(model, dataset, _collate, device="cpu", batch_size=2)
        self.assertFalse(model.training)
        self.assertGreater(evaluation.loss, 0.0)
        self.assertGreaterEqual(evaluation.ser, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "staff_recognizer.pt"
            save_checkpoint(checkpoint, model, ITOS)
            blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(set(blob), {"state_dict", "num_classes", "itos"})
            self.assertEqual(blob["itos"], ITOS)
            self.assertEqual(blob["itos"][0], "")
            self.assertEqual(blob["num_classes"], len(ITOS))
            loaded, loaded_itos = load_checkpoint(checkpoint)
            self.assertEqual(loaded_itos, ITOS)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value.cpu(), loaded.state_dict()[name].cpu()))

            cwd = Path.cwd()
            os.chdir(ROOT)
            try:
                sequence = predict_staves(
                    "mocks/page_slices.json",
                    checkpoint_path=checkpoint,
                    device="cpu",
                )
            finally:
                os.chdir(cwd)
            self.assertIsInstance(sequence, TokenSequence)
            self.assertEqual(sequence.page_id, "cam_01")
            self.assertEqual([staff.staff_index for staff in sequence.staves], [0, 1])
            allowed = set(ITOS[1:])
            _assert_valid_token_sequence(self, sequence, allowed)

            with tempfile.TemporaryDirectory() as side:
                side_dir = Path(side)
                gray = np.full((128, 32), 255, dtype=np.uint8)
                gray[50:70, 8:20] = 0
                cv2.imwrite(str(side_dir / "staff.png"), gray)
                manifest = {
                    "page_id": "cam_side",
                    "staves": [
                        {
                            "staff_index": 0,
                            "image_path": "staff.png",
                            "width": 32,
                            "height": 128,
                        }
                    ],
                }
                manifest_path = side_dir / "page.json"
                manifest_path.write_text(json.dumps(manifest))
                beamed = predict_staves(
                    str(manifest_path),
                    checkpoint_path=checkpoint,
                    device="cpu",
                    beam_width=4,
                )
            self.assertEqual(beamed.page_id, "cam_side")
            self.assertEqual([staff.staff_index for staff in beamed.staves], [0])
            _assert_valid_token_sequence(self, beamed, allowed)


class PredictContractTest(unittest.TestCase):
    def test_keywords_are_optional(self) -> None:
        signature = inspect.signature(predict_staves)
        self.assertEqual(
            list(signature.parameters),
            ["manifest_path", "checkpoint_path", "device", "beam_width"],
        )
        self.assertIs(
            signature.parameters["manifest_path"].kind,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        for name in ("checkpoint_path", "device", "beam_width"):
            self.assertIs(signature.parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(signature.parameters["checkpoint_path"].default, "checkpoints/staff_recognizer.pt")
        self.assertIsNone(signature.parameters["device"].default)
        self.assertIsNone(signature.parameters["beam_width"].default)
        with self.assertRaises(TypeError):
            predict_staves("mocks/page_slices.json", "checkpoints/staff_recognizer.pt")  # type: ignore[misc]

    def test_missing_checkpoint_raises(self) -> None:
        missing = "checkpoints/not_a_real_staff_recognizer.pt"
        with self.assertRaises(FileNotFoundError) as caught:
            predict_staves(str(ROOT / "mocks" / "page_slices.json"), checkpoint_path=missing)
        self.assertIn(missing, str(caught.exception))
        default = Path("checkpoints/staff_recognizer.pt")
        if not default.exists():
            with self.assertRaises(FileNotFoundError) as caught_default:
                predict_staves(str(ROOT / "mocks" / "page_slices.json"))
            self.assertIn("checkpoints/staff_recognizer.pt", str(caught_default.exception))


if __name__ == "__main__":
    unittest.main()
