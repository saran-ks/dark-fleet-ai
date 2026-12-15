"""Dark Fleet: vessel behaviour classification from AIS tracks under geographic domain shift."""

from .constants import CLASSES, N_CLASSES
from .decision import decide, decided_proba, decision_level_ensemble, macro_f1
from .errors import DarkFleetError, MissingContextError, ModelIntegrityError, ModelNotFoundError, SchemaError
from .model import CoreModel, Prediction
from .schema import FeatureSchema, validate_features

__version__ = "1.0.0"

__all__ = [
    "CLASSES",
    "N_CLASSES",
    "CoreModel",
    "Prediction",
    "FeatureSchema",
    "validate_features",
    "decide",
    "decided_proba",
    "decision_level_ensemble",
    "macro_f1",
    "DarkFleetError",
    "MissingContextError",
    "ModelIntegrityError",
    "ModelNotFoundError",
    "SchemaError",
]
