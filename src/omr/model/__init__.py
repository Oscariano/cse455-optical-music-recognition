"""Person 2: STN + CRNN training and inference."""

from omr.model.augment import WebcamAugment
from omr.model.crnn import (
    CRNN,
    CRNNOutput,
    ctc_loss,
    greedy_decode,
    output_length,
    prefix_beam_decode,
)
from omr.model.predict import predict_staves
from omr.model.recognizer import StaffRecognizer, recognizer_param_groups
from omr.model.stn import SpatialTransformer, identity_param_group

# Training names live in ``train`` and are loaded on first use. Importing them
# here would make ``python -m omr.model.train`` execute a module that the
# package had already imported.
_TRAINING = (
    "EpochMetrics",
    "load_checkpoint",
    "run_epoch",
    "save_checkpoint",
    "symbol_error_rate",
)

__all__ = [
    "CRNN",
    "CRNNOutput",
    "EpochMetrics",
    "StaffRecognizer",
    "SpatialTransformer",
    "WebcamAugment",
    "ctc_loss",
    "greedy_decode",
    "identity_param_group",
    "load_checkpoint",
    "output_length",
    "predict_staves",
    "prefix_beam_decode",
    "recognizer_param_groups",
    "run_epoch",
    "save_checkpoint",
    "symbol_error_rate",
]


def __getattr__(name: str):
    if name not in _TRAINING:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from omr.model.train import (
        EpochMetrics,
        load_checkpoint,
        run_epoch,
        save_checkpoint,
        symbol_error_rate,
    )

    values = {
        "EpochMetrics": EpochMetrics,
        "load_checkpoint": load_checkpoint,
        "run_epoch": run_epoch,
        "save_checkpoint": save_checkpoint,
        "symbol_error_rate": symbol_error_rate,
    }
    globals().update(values)
    return values[name]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
