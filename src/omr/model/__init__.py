"""Person 2: STN + CRNN inference."""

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

__all__ = [
    "CRNN",
    "CRNNOutput",
    "StaffRecognizer",
    "SpatialTransformer",
    "ctc_loss",
    "greedy_decode",
    "identity_param_group",
    "output_length",
    "predict_staves",
    "prefix_beam_decode",
    "recognizer_param_groups",
]
