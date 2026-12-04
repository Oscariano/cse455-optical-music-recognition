"""CRNN shape, CTC loss, and decoder checks, including the PageSlices mocks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import torch

from omr.model import (
    CRNN,
    StaffRecognizer,
    ctc_loss,
    greedy_decode,
    output_length,
    prefix_beam_decode,
    recognizer_param_groups,
)

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 8


def peaked_log_probs(path: list[int], classes: int = NUM_CLASSES) -> torch.Tensor:
    logits = torch.full((len(path), 1, classes), -20.0)
    for step, class_index in enumerate(path):
        logits[step, 0, class_index] = 20.0
    return logits.log_softmax(dim=-1)


class CRNNTest(unittest.TestCase):
    def test_output_length_matches_width_schedule(self) -> None:
        self.assertEqual(output_length(8), 1)
        self.assertEqual(output_length(64), 8)
        self.assertEqual(output_length(980), 122)
        self.assertEqual(output_length(1024), 128)

    def test_feature_map_collapses_height_and_downsamples_width(self) -> None:
        model = CRNN(NUM_CLASSES)
        model.eval()
        for width in (8, 64, 128, 980, 1024):
            images = torch.rand(2, 1, 128, width)
            features = model.cnn(images)
            self.assertEqual(tuple(features.shape), (2, 256, 1, output_length(width)))

    def test_forward_log_probs_cover_variable_widths(self) -> None:
        model = CRNN(NUM_CLASSES)
        model.eval()
        for width in (64, 200):
            images = torch.rand(2, 1, 128, width)
            output = model(images)
            time_steps = output_length(width)
            self.assertEqual(tuple(output.log_probs.shape), (time_steps, 2, NUM_CLASSES))
            self.assertEqual(output.input_lengths.tolist(), [time_steps, time_steps])
            totals = output.log_probs.exp().sum(dim=-1)
            self.assertTrue(torch.allclose(totals, torch.ones_like(totals), atol=1e-4))

    def test_padded_widths_shorten_the_sequence(self) -> None:
        model = CRNN(NUM_CLASSES)
        model.eval()
        images = torch.rand(2, 1, 128, 64)
        output = model(images, widths=[16, 32])
        self.assertEqual(output.input_lengths.tolist(), [2, 4])
        self.assertEqual(int(output.log_probs.shape[0]), 4)
        self.assertEqual(int(output.log_probs.shape[1]), 2)

    def test_page_slices_run_through_the_recognizer(self) -> None:
        manifest = json.loads((ROOT / "mocks" / "page_slices.json").read_text())
        model = StaffRecognizer(NUM_CLASSES)
        model.eval()
        widths: list[int] = []
        for staff in manifest["staves"]:
            self.assertEqual(staff["height"], 128)
            image = cv2.imread(str(ROOT / staff["image_path"]), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(image)
            self.assertEqual(tuple(image.shape), (staff["height"], staff["width"]))
            scaled = torch.from_numpy(image).float().div(255).view(1, 1, 128, -1)
            output = model(scaled)
            time_steps = output_length(staff["width"])
            self.assertEqual(tuple(output.log_probs.shape), (time_steps, 1, NUM_CLASSES))
            self.assertEqual(int(output.input_lengths[0]), time_steps)
            self.assertTrue(torch.isfinite(output.log_probs).all())
            widths.append(staff["width"])
        self.assertIn(1024, widths)
        self.assertIn(980, widths)

    def test_ctc_loss_is_finite_and_trains_the_classifier(self) -> None:
        model = CRNN(NUM_CLASSES)
        model.train()
        images = torch.rand(2, 1, 128, 64)
        output = model(images)
        targets = torch.tensor([1, 2, 3, 1, 4], dtype=torch.long)
        target_lengths = torch.tensor([3, 2], dtype=torch.long)
        loss = ctc_loss(output.log_probs, targets, output.input_lengths, target_lengths)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        grad = model.classifier.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_impossible_alignment_is_zeroed(self) -> None:
        log_probs = torch.randn(4, 1, NUM_CLASSES).log_softmax(dim=-1)
        targets = torch.tensor([1, 2, 3, 4, 1], dtype=torch.long)
        loss = ctc_loss(
            log_probs,
            targets,
            torch.tensor([4], dtype=torch.long),
            torch.tensor([5], dtype=torch.long),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)

    def test_greedy_decode_collapses_repeats_and_blanks(self) -> None:
        log_probs = peaked_log_probs([0, 1, 1, 0, 2, 2, 3])
        self.assertEqual(greedy_decode(log_probs), [[1, 2, 3]])
        separated = peaked_log_probs([1, 0, 1])
        self.assertEqual(greedy_decode(separated), [[1, 1]])
        clipped = peaked_log_probs([1, 2, 3, 4])
        self.assertEqual(
            greedy_decode(clipped, input_lengths=torch.tensor([2])),
            [[1, 2]],
        )

    def test_prefix_beam_matches_greedy_on_peaked_paths(self) -> None:
        for path in ([0, 1, 1, 0, 2, 2], [1, 0, 1], [0, 0, 3, 3, 3]):
            log_probs = peaked_log_probs(path)
            self.assertEqual(prefix_beam_decode(log_probs, beam_width=4), greedy_decode(log_probs))

    def test_backward_reaches_the_stn_identity_head(self) -> None:
        model = StaffRecognizer(NUM_CLASSES)
        model.eval()
        images = torch.zeros(2, 1, 128, 64)
        images[0, :, :, 8:24] = 1.0
        images[1, :, :, 40:55] = 0.4
        output = model(images)
        output.log_probs.sum().backward()
        grad = model.stn.fc_loc.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)
        self.assertGreater(float(model.crnn.classifier.weight.grad.abs().sum()), 0.0)

    def test_recognizer_param_groups_use_the_tenth_rate_on_the_identity_head(self) -> None:
        model = StaffRecognizer(NUM_CLASSES)
        groups = recognizer_param_groups(model, 1e-3)
        self.assertEqual([group["lr"] for group in groups], [1e-3, 1e-4])
        head_ids = {id(param) for param in model.stn.fc_loc.parameters()}
        assigned = [{id(param) for param in group["params"]} for group in groups]
        self.assertEqual(assigned[1], head_ids)
        self.assertTrue(assigned[0].isdisjoint(assigned[1]))
        every_id = {id(param) for param in model.parameters()}
        self.assertEqual(assigned[0] | assigned[1], every_id)

    def test_rejects_invalid_tensors_and_class_count(self) -> None:
        model = CRNN(NUM_CLASSES)
        with self.assertRaises(ValueError):
            model(torch.rand(1, 1, 64, 32))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 128, 32))
        with self.assertRaises(ValueError):
            model(torch.randint(0, 255, (1, 1, 128, 32)))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 1, 128, 7))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 1, 128, 32), widths=[4])
        with self.assertRaises(ValueError):
            CRNN(1)
        with self.assertRaises(ValueError):
            prefix_beam_decode(peaked_log_probs([1]), beam_width=0)


if __name__ == "__main__":
    unittest.main()
