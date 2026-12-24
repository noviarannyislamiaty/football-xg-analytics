"""Expected goals (xG) analytics for the fictional Coral Coast Premier League."""

__version__ = "1.0.0"

from .constants import PITCH_LENGTH, PITCH_WIDTH, GOAL_WIDTH  # noqa: F401
from .features import (  # noqa: F401
    shot_distance,
    shot_angle,
    build_feature_frame,
)
