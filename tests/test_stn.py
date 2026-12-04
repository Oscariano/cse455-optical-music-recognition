"""Affine spatial transformer checks against identity init and PageSlices mocks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import torch

from omr.model import SpatialTransformer, identity_param_group

ROOT = Path(__file__).resolve().parents[1]
IDENTITY_ATOL = 1e-4
IDENTITY_BIAS = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class SpatialTransformerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SpatialTransformer()

    def test_identity_head_and_localization_matrix(self) -> None:
        weight = self.model.fc_loc.weight
        bias = self.model.fc_loc.bias
        self.assertTrue(torch.equal(weight, torch.zeros_like(weight)))
        expected_bias = torch.tensor(IDENTITY_BIAS, dtype=bias.dtype)
        self.assertTrue(torch.equal(bias, expected_bias))

        batch = 3
        images = torch.rand(batch, 1, 128, 40)
        theta = self.model.localization_matrix(images)
        self.assertEqual(tuple(theta.shape), (batch, 2, 3))
        expected = torch.zeros(batch, 2, 3, dtype=theta.dtype)
        expected[:, 0, 0] = 1
        expected[:, 1, 1] = 1
        self.assertTrue(torch.equal(theta, expected))

    def test_variable_width_keeps_shape(self) -> None:
        batch = 2
        for width in (64, 200):
            images = torch.rand(batch, 1, 128, width)
            with torch.no_grad():
                rectified = self.model(images)
            self.assertEqual(tuple(rectified.shape), (batch, 1, 128, width))

    def test_identity_preserves_pixel_values(self) -> None:
        constant = torch.full((1, 1, 128, 48), 0.7)
        with torch.no_grad():
            rectified = self.model(constant)
        self.assertTrue(torch.equal(rectified, constant))

        height_ramp = torch.linspace(0, 1, 128).view(128, 1)
        width_ramp = torch.linspace(0, 1, 96).view(1, 96)
        varied = (0.3 * height_ramp + 0.7 * width_ramp).view(1, 1, 128, 96)
        with torch.no_grad():
            rectified = self.model(varied)
        self.assertEqual(tuple(rectified.shape), tuple(varied.shape))
        self.assertTrue(torch.allclose(rectified, varied, atol=IDENTITY_ATOL, rtol=0.0))

    def test_page_slices_mocks(self) -> None:
        manifest = json.loads((ROOT / "mocks" / "page_slices.json").read_text())
        widths: list[int] = []
        for staff in manifest["staves"]:
            self.assertEqual(staff["height"], 128)
            image = cv2.imread(str(ROOT / staff["image_path"]), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(image)
            self.assertEqual(tuple(image.shape), (staff["height"], staff["width"]))
            scaled = torch.from_numpy(image).float().div(255)
            images = scaled.view(1, 1, staff["height"], staff["width"])
            with torch.no_grad():
                rectified = self.model(images)
            self.assertEqual(
                tuple(rectified.shape),
                (1, 1, staff["height"], staff["width"]),
            )
            self.assertGreaterEqual(float(rectified.min()), 0.0)
            self.assertLessEqual(float(rectified.max()), 1.0)
            self.assertTrue(
                torch.allclose(rectified, images, atol=IDENTITY_ATOL, rtol=0.0)
            )
            widths.append(staff["width"])
        self.assertIn(1024, widths)
        self.assertIn(980, widths)

    def test_horizontal_translation_and_border_padding(self) -> None:
        width = 64
        shift = 6
        bright = 22
        images = torch.zeros(1, 1, 128, width)
        images[:, :, :, bright] = 1.0
        tx = 2.0 * shift / width
        with torch.no_grad():
            self.model.fc_loc.bias.copy_(
                torch.tensor([1.0, 0.0, tx, 0.0, 1.0, 0.0])
            )
            moved = self.model(images)
        column_energy = moved[0, 0].mean(dim=0)
        self.assertEqual(int(column_energy.argmax()), bright - shift)
        self.assertGreater(float(column_energy[bright - shift]), 0.9)
        self.assertLess(float(column_energy[bright]), 0.1)

        bordered = torch.zeros(1, 1, 128, width)
        bordered[:, :, :, 0] = 0.2
        bordered[:, :, :, -1] = 0.85
        with torch.no_grad():
            self.model.fc_loc.bias.copy_(
                torch.tensor([1.0, 0.0, 2.0, 0.0, 1.0, 0.0])
            )
            past_right = self.model(bordered)
            self.model.fc_loc.bias.copy_(
                torch.tensor([1.0, 0.0, -2.0, 0.0, 1.0, 0.0])
            )
            past_left = self.model(bordered)
        self.assertTrue(
            torch.allclose(past_right, torch.full_like(past_right, 0.85), atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(past_left, torch.full_like(past_left, 0.2), atol=1e-5)
        )
        self.assertGreater(float(past_right.min()), 0.0)
        self.assertGreater(float(past_left.min()), 0.0)

    def test_identity_head_weight_gradient(self) -> None:
        torch.manual_seed(0)
        model = SpatialTransformer()
        images = torch.zeros(1, 1, 128, 64)
        images[:, :, :, 8:24] = 1.0
        output = model(images)
        output.sum().backward()
        grad = model.fc_loc.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_identity_param_group(self) -> None:
        group = identity_param_group(self.model, 1e-3)
        self.assertEqual(group["lr"], 1e-4)
        head_params = list(self.model.fc_loc.parameters())
        group_ids = {id(param) for param in group["params"]}
        head_ids = {id(param) for param in head_params}
        other_ids = {id(param) for param in self.model.parameters()} - head_ids
        self.assertEqual(group_ids, head_ids)
        self.assertEqual(len(group["params"]), len(head_params))
        self.assertGreater(len(other_ids), 0)
        self.assertTrue(group_ids.isdisjoint(other_ids))

    def test_rejects_invalid_tensors(self) -> None:
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 1, 64, 32))
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 3, 128, 32))
        with self.assertRaises(ValueError):
            self.model(torch.randint(0, 255, (1, 1, 128, 32)))
        with self.assertRaises(ValueError):
            self.model(torch.rand(128, 32))
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 1, 128, 3))


if __name__ == "__main__":
    unittest.main()
