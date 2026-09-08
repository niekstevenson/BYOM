"""Shared Huang--Wand declaration with counted factor-graph sites."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from framework.model import Array, HuangWandModel, frozen
from framework.model import Site as _Site

__all__ = ["Array", "HuangWandModel", "Site", "frozen"]


@dataclass(frozen=True, slots=True)
class Site(_Site):
    """One deterministic site, with its underlying observation count."""

    observation_count: int = 1

    def __post_init__(self) -> None:
        _Site.__post_init__(self)
        if (
            not isinstance(self.observation_count, Integral)
            or isinstance(self.observation_count, (bool, np.bool_))
            or self.observation_count < 1
        ):
            raise ValueError("site observation_count must be a positive integer")
        object.__setattr__(self, "observation_count", int(self.observation_count))
