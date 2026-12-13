"""Time-stamped Gaussian beliefs and planar uncertainty propagation."""

from .gaussian import Gaussian, predict_velocity, project_point

__all__ = ["Gaussian", "predict_velocity", "project_point"]
