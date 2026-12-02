"""Person 2: recognize Camera-PrIMuS semantic tokens from a PageSlices manifest."""

from __future__ import annotations

from omr.contracts import TokenSequence


def predict_staves(manifest_path: str) -> TokenSequence:
    """Read a PageSlices manifest and return one token list per staff.

    ``manifest_path`` points at PageSlices JSON. Staff strips are variable-width
    grayscale images of height 128. The return value matches TokenSequence.
    """
    raise NotImplementedError("Person 2: predict_staves is not implemented")
