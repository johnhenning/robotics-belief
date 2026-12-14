from collections.abc import Sequence
from typing import TypedDict

import numpy as np

class _Result(TypedDict):
    mean: list[float]
    cov: list[list[float]]
    fixes: int
    nis: list[float]
    planner_margin: float
    localized: bool

class PlanarFilter:
    def __init__(
        self,
        initial_mean: Sequence[float] | np.ndarray,
        initial_variance: float,
        length: float,
        wall: float,
        estimation: str,
        belief: str,
    ) -> None: ...
    def step(self, ns: int, delta: Sequence[float] | np.ndarray, scan: np.ndarray) -> _Result: ...
