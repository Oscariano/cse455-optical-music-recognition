"""Person 2: on-the-fly webcam augmentations for 128px staff strips.

``WebcamAugment`` expects one float staff ``(1, 128, W)`` in ``[0, 1]``,
white background ``1`` and dark ink ``0``. Height stays 128. Horizontal
padding may change the width. A disabled augment returns its input unchanged.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


class WebcamAugment:
    """Rotation, blur, resample, brightness/contrast, and white side padding.

    Rotation is uniform in ±``max_degrees`` (default 4). Blur uses a Gaussian
    kernel of size 3 or 5. Resampling downscales and restores the original
    size. Padding is white and may be added on the left, the right, or both.
    """

    def __init__(
        self,
        enabled: bool = True,
        max_degrees: float = 4.0,
        min_scale: float = 0.6,
        max_scale: float = 0.9,
        max_brightness: float = 0.2,
        max_contrast: float = 0.2,
        min_pad: int = 0,
        max_pad: int = 24,
        generator: torch.Generator | None = None,
    ) -> None:
        if max_degrees < 0:
            raise ValueError(f"max_degrees must be >= 0, got {max_degrees}")
        if min_scale <= 0 or max_scale < min_scale:
            raise ValueError(
                f"expected 0 < min_scale <= max_scale, got {min_scale} and {max_scale}"
            )
        if max_brightness < 0 or max_contrast < 0:
            raise ValueError(
                f"brightness and contrast magnitudes must be >= 0, got {max_brightness} and {max_contrast}"
            )
        if min_pad < 0 or max_pad < min_pad:
            raise ValueError(f"expected 0 <= min_pad <= max_pad, got {min_pad} and {max_pad}")
        self.enabled = enabled
        self.max_degrees = max_degrees
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.max_brightness = max_brightness
        self.max_contrast = max_contrast
        self.min_pad = min_pad
        self.max_pad = max_pad
        self.generator = generator

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        self._validate(image)
        if not self.enabled:
            return image
        image = self.rotate(image)
        image = self.blur(image)
        image = self.resample(image)
        image = self.jitter(image)
        image = self.pad(image)
        return image.clamp(0, 1)

    def rotate(self, image: torch.Tensor, degrees: float | None = None) -> torch.Tensor:
        """Rotate about the center. Pixels outside the strip are filled with white."""
        self._validate(image)
        if degrees is None:
            degrees = self._uniform(-self.max_degrees, self.max_degrees)
        radians = math.radians(degrees)
        cosine = math.cos(radians)
        sine = math.sin(radians)
        theta = torch.tensor(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0]],
            device=image.device,
            dtype=image.dtype,
        ).view(1, 2, 3)
        batch = image.unsqueeze(0)
        grid = F.affine_grid(theta, batch.size(), align_corners=False)
        # grid_sample writes 0 outside the strip. Invert so that fill is white.
        sampled = F.grid_sample(
            1.0 - batch,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return (1.0 - sampled).squeeze(0)

    def blur(self, image: torch.Tensor, kernel_size: int | None = None) -> torch.Tensor:
        """Separable Gaussian blur. ``kernel_size`` is 3 or 5."""
        self._validate(image)
        if kernel_size is None:
            kernel_size = 3 if self._uniform(0.0, 1.0) < 0.5 else 5
        if kernel_size not in (3, 5):
            raise ValueError(f"blur kernel must be 3 or 5, got {kernel_size}")
        kernel = _gaussian_kernel(kernel_size, image.device, image.dtype)
        pad = kernel_size // 2
        batch = F.pad(image.unsqueeze(0), (pad, pad, pad, pad), value=1.0)
        horizontal = F.conv2d(batch, kernel.view(1, 1, 1, kernel_size))
        blurred = F.conv2d(horizontal, kernel.view(1, 1, kernel_size, 1))
        return blurred.squeeze(0)

    def resample(self, image: torch.Tensor, scale: float | None = None) -> torch.Tensor:
        """Downscale and interpolate back to the original height and width."""
        self._validate(image)
        if scale is None:
            scale = self._uniform(self.min_scale, self.max_scale)
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        height = int(image.shape[1])
        width = int(image.shape[2])
        small_height = max(1, int(round(height * scale)))
        small_width = max(1, int(round(width * scale)))
        batch = image.unsqueeze(0)
        shrunk = F.interpolate(
            batch,
            size=(small_height, small_width),
            mode="bilinear",
            align_corners=False,
        )
        restored = F.interpolate(
            shrunk,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return restored.squeeze(0).clamp(0, 1)

    def jitter(
        self,
        image: torch.Tensor,
        brightness: float | None = None,
        contrast: float | None = None,
    ) -> torch.Tensor:
        """Shift brightness and scale contrast about 0.5, then clamp to ``[0, 1]``."""
        self._validate(image)
        if brightness is None:
            brightness = self._uniform(-self.max_brightness, self.max_brightness)
        if contrast is None:
            contrast = self._uniform(1.0 - self.max_contrast, 1.0 + self.max_contrast)
        adjusted = (image - 0.5) * contrast + 0.5 + brightness
        return adjusted.clamp(0, 1)

    def pad(
        self,
        image: torch.Tensor,
        left: int | None = None,
        right: int | None = None,
    ) -> torch.Tensor:
        """Append white columns on the left and/or the right."""
        self._validate(image)
        if left is None:
            left = self._randint(self.min_pad, self.max_pad)
        if right is None:
            right = self._randint(self.min_pad, self.max_pad)
        if left < 0 or right < 0:
            raise ValueError(f"pad widths must be >= 0, got left={left} right={right}")
        if left == 0 and right == 0:
            return image
        return F.pad(image, (int(left), int(right)), value=1.0)

    def _uniform(self, low: float, high: float) -> float:
        if self.generator is None:
            draw = torch.rand(())
        else:
            draw = torch.rand((), generator=self.generator)
        return low + (high - low) * float(draw.item())

    def _randint(self, low: int, high: int) -> int:
        if low >= high:
            return int(low)
        if self.generator is None:
            draw = torch.randint(low, high + 1, ())
        else:
            draw = torch.randint(low, high + 1, (), generator=self.generator)
        return int(draw.item())

    @staticmethod
    def _validate(image: torch.Tensor) -> None:
        if image.ndim != 3 or int(image.shape[0]) != 1 or int(image.shape[1]) != 128:
            raise ValueError(f"expected one staff of shape (1, 128, W), got {tuple(image.shape)}")
        if not image.is_floating_point():
            raise ValueError(f"expected a float tensor in [0, 1], got {image.dtype}")
        if int(image.shape[2]) < 1:
            raise ValueError(f"expected width >= 1, got {int(image.shape[2])}")


def _gaussian_kernel(
    kernel_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()
