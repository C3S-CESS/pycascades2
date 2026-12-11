import numpy as np
from pycascades.core.system.aggregators import (
    TreeAggregator,
    FULL_NORM,
    TEMP_FEEDBACK,
)
from pycascades.core.system.system import forced_leaf
from typing import Callable


class lotka_volterra_leaf(forced_leaf):
    """Leaf node: Lotka-Volterra base behavior.

    dx/dt = x (r - (rx)/10 - fv * F) + ia

    with r as reproduction rate, fv forcing vulnerability, forcing F and interactions ia.

    Carrying capacity is fixed to 10.

    No normalization of the state is provided by default.

    Parameters
    ----------
    r : float
        Reproduction rate of the species. Negative for predator species, positive for prey.
    forcing_vuln : float
        Vulnerability of this species to forcing.
    forcing : Callable
        Optional local forcing function. Allows this leaf to be run standalone
        via ``f(x, t)`` without a parent network. Defaults to zero.
    event_aggregator : TreeAggregator
        Which norm is used when evaluating registered events on this leaf.
        Defaults to ``FULL_NORM`` (which is just x itself here).
    """

    def __init__(
        self,
        r: float = 0.1,
        forcing_vuln: float = 0.1,
        forcing: Callable = lambda t: 0,
        event_aggregator: TreeAggregator = FULL_NORM,
    ):
        super().__init__(
            norm_func=None,
            deriv_norm_func=None,
            feedback=0,
            feedback_norm=None,
            event_aggregator=event_aggregator,
        )
        self._par = {
            "r": r,
            "fv": forcing_vuln,
        }
        self._forcing = forcing
        self._tree_cache: dict = {}

    def size(self) -> int:
        return 1

    def f(self, x, t) -> list:
        """Standalone entry point for a leaf used outside a network."""
        cache = {}
        forcing = self._forcing(t) + self.aggregate(
            np.atleast_1d(x), TEMP_FEEDBACK, cache
        )
        return self.f_forced(float(x[0]), t, forcing, 0.0, cache)

    def f_forced(
        self,
        x: float,
        t: float,
        forcing: float,
        interactions: float,
        _cache: dict,
    ) -> list:
        p = self._par
        if x <= 0:
            return 0
        # carrying capacity of 10, as x² scales by factor 10 slower than pop. growth
        return interactions + x * (
            p["r"] - ((abs(p["r"]) / 10) * x) - p["fv"] * forcing
        )

    def fix_tree(self):
        """No derived quantities to compute — state space is fixed by
        convention."""
        pass

    def get_initial_state(self) -> np.ndarray:
        return np.array([0.5])

    def _default_deriv_norm(self, node, dx, _cache=None):
        return float(dx)

    def _default_norm(self, node, x, _cache=None):
        return float(x)
