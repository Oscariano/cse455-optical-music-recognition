"""Person 2: STN + CRNN inference."""

from omr.model.predict import predict_staves
from omr.model.stn import SpatialTransformer, identity_param_group

__all__ = ["SpatialTransformer", "identity_param_group", "predict_staves"]
