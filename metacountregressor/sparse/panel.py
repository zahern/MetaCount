"""Panel geometry, flattening and base rates for the risk surface.

A risk panel is always ``(n_fixtures, n_posts, n_buckets)``.  ``PanelGeometry``
owns that contract and ``RiskPanel`` wraps validated values, exposes the
``(n_fixtures, n_panels)`` seam and derives ``(n_posts, n_buckets)`` base rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PanelGeometry:
    """The declared post-by-bucket layout of a risk panel."""

    n_posts: int
    n_buckets: int

    def __post_init__(self):
        if (
            isinstance(self.n_posts, bool)
            or not isinstance(self.n_posts, (int, np.integer))
            or self.n_posts <= 0
        ):
            raise ValueError("n_posts must be a positive integer")
        if (
            isinstance(self.n_buckets, bool)
            or not isinstance(self.n_buckets, (int, np.integer))
            or self.n_buckets <= 0
        ):
            raise ValueError("n_buckets must be a positive integer")

    def __setstate__(self, state):
        object.__setattr__(self, "__dict__", state)
        self.__post_init__()

    @property
    def n_panels(self) -> int:
        return self.n_posts * self.n_buckets

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_posts, self.n_buckets

    def validate(self, values: np.ndarray) -> np.ndarray:
        """Require exactly ``(n_fixtures, n_posts, n_buckets)``."""
        values = np.asarray(values)
        if values.ndim != 3:
            raise ValueError(
                "risk_panel must be 3-D "
                f"(n_fixtures, n_posts, n_buckets); got shape {values.shape}"
            )
        if values.shape[1:] != self.shape:
            raise ValueError(
                f"risk_panel must have shape (n_fixtures, {self.n_posts}, "
                f"{self.n_buckets}) for this panel geometry; got {values.shape}"
            )
        if values.shape[0] == 0:
            raise ValueError("risk_panel must contain at least one fixture")
        return values

    def wrap(self, values) -> "RiskPanel":
        """Return a validated ``RiskPanel`` for this geometry."""
        if isinstance(values, RiskPanel):
            if values.geometry != self:
                raise ValueError(
                    f"RiskPanel geometry {values.geometry} does not match {self}"
                )
            self.validate(values.values)
            return values
        return RiskPanel(values, geometry=self)

    def wrap_for(self, values, n_fixtures: int) -> "RiskPanel":
        """Wrap values and require the fixture count of the design frame."""
        panel = self.wrap(values)
        if panel.n_fixtures != n_fixtures:
            raise ValueError(
                f"risk_panel has {panel.n_fixtures} fixtures but "
                f"fixtures_df has {n_fixtures}"
            )
        return panel

    def flatten(self, values: np.ndarray) -> np.ndarray:
        """``(n_fixtures, n_posts, n_buckets)`` -> ``(n_fixtures, n_panels)``."""
        values = self.validate(values)
        return values.reshape(values.shape[0], self.n_panels)

    def unflatten(self, values: np.ndarray) -> np.ndarray:
        """``(n_fixtures, n_panels)`` -> ``(n_fixtures, n_posts, n_buckets)``."""
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != self.n_panels:
            raise ValueError(
                f"flattened risk_panel must have shape (n_fixtures, "
                f"{self.n_panels}); got {values.shape}"
            )
        return values.reshape(values.shape[0], self.n_posts, self.n_buckets)

    def unflatten_samples(self, samples: np.ndarray) -> np.ndarray:
        """``(n_fixtures, n_samples, n_panels)`` -> panel-shaped samples."""
        samples = np.asarray(samples)
        if samples.ndim != 3 or samples.shape[2] != self.n_panels:
            raise ValueError(
                "posterior samples must have shape (n_fixtures, n_samples, "
                f"{self.n_panels}); got {samples.shape}"
            )
        return samples.reshape(
            samples.shape[0],
            samples.shape[1],
            self.n_posts,
            self.n_buckets,
        )


class RiskPanel:
    """Validated panel values plus their derived base rates.

    A panel always carries a declared geometry; this is what prevents a
    3x4 layout and a 4x3 layout from both validating.  Use
    ``PanelGeometry.wrap`` to construct one.
    """

    def __init__(self, values: np.ndarray, geometry: PanelGeometry):
        if not isinstance(geometry, PanelGeometry):
            raise TypeError("geometry must be a PanelGeometry")
        values = np.array(values, dtype=float, copy=True)
        values.setflags(write=False)
        self.geometry = geometry
        self._values = geometry.validate(values)

    @property
    def values(self) -> np.ndarray:
        """A read-only view of the validated values."""
        return self._values

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._values.shape

    @property
    def n_fixtures(self) -> int:
        return self._values.shape[0]

    @property
    def n_posts(self) -> int:
        return self.geometry.n_posts

    @property
    def n_buckets(self) -> int:
        return self.geometry.n_buckets

    @property
    def n_panels(self) -> int:
        return self.geometry.n_panels

    @property
    def base_rates(self) -> np.ndarray:
        """Mean risk per panel across fixtures, shape ``(n_posts, n_buckets)``."""
        values = self.geometry.validate(self._values)
        return values.mean(axis=0)

    def flatten(self) -> np.ndarray:
        return self.geometry.flatten(self._values)

    def unflatten(self, values: np.ndarray) -> np.ndarray:
        return self.geometry.unflatten(values)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not isinstance(self.geometry, PanelGeometry):
            raise TypeError("geometry must be a PanelGeometry")
        raw_values = getattr(self, "_values", None)
        if raw_values is None:
            raw_values = self.__dict__.pop("values", None)
        if raw_values is None:
            raise ValueError("pickled RiskPanel has no values")
        values = np.array(raw_values, dtype=float, copy=True)
        values.setflags(write=False)
        self._values = self.geometry.validate(values)
