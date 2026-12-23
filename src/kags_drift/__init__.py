"""kags-drift: behavioral drift kinematics for early account-takeover warning."""
from .engine import DriftEngine, ScoreResult
from .state import ClientState, InvalidEventError, OutOfOrderError

__version__ = "0.8.0"
__all__ = ["ClientState", "DriftEngine", "ScoreResult", "InvalidEventError", "OutOfOrderError"]
