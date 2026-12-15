"""Learners: ``fit(model, train, val=None) -> FitResult``, see ``Learner``."""

from .backprop import Backprop
from .chain import Chain
from .features import cache_features
from .force import FORCE
from .lms import LMS
from .plasticity import IntrinsicPlasticity
from .protocol import (
    FitResult,
    Learner,
)
from .quantile_bias import QuantileBias
from .ridge import Ridge
from .rls import RLS
from .scoring import evaluate
from .structural import StructuralPlasticity
from .synaptic import SynapticPlasticity

__all__ = [
    "FORCE",
    "LMS",
    "RLS",
    "Backprop",
    "Chain",
    "FitResult",
    "IntrinsicPlasticity",
    "Learner",
    "QuantileBias",
    "Ridge",
    "StructuralPlasticity",
    "SynapticPlasticity",
    "cache_features",
    "evaluate",
]
