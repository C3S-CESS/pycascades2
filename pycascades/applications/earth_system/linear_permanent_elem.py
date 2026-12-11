from typing import Callable, Optional
from pycascades.core.system.system import (
    linear_elem,
)
from pycascades.core.system.aggregators import (
    FULL_NORM,
    TreeAggregator,
)


class linear_permanent_elem(linear_elem):
    """For permanent feedback effects of e.g. permafrost"""

    def __init__(
        self,
        a: float = 1.0,
        equilibrium: Callable = lambda t, x, F: 0.0,
        timescale_0: float = 10,
        timescale_func: Callable = (
            lambda x, F, timescale_0, tree_cache: timescale_0
        ),
        forcing: Callable = lambda t: 0,
        feedback: float = 0,
        feedback_norm: Optional[str | Callable] = None,
        event_aggregator: TreeAggregator = FULL_NORM,
    ):
        super().__init__(
            a=a,
            equilibrium=equilibrium,
            timescale_0=timescale_0,
            timescale_func=timescale_func,
            forcing=forcing,
            feedback=feedback,
            feedback_norm=feedback_norm,
            event_aggregator=event_aggregator,
        )

        def _lin_norm(node, x, _cache):
            return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

        self._norm_func: Callable = _lin_norm
        self._deriv_norm_func: Callable = lambda node, dx, _cache: float(dx)
        self._feedback_func: Callable = feedback_norm or _lin_norm

    def f_forced(
        self,
        x: float,
        t: float,
        forcing: float,
        interactions: float,
        _cache: dict,
    ) -> list:
        p = self._par
        F = forcing + interactions
        tau = p["timescale_func"](x, F, p["timescale_0"], self._tree_cache)
        return [max(0, (1.0 / tau) * p["a"] * (p["equilibrium"](t, x, F) - x))]
