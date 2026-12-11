import numpy as np
from abc import ABC, abstractmethod
from typing import Any


class TreeAggregator(ABC):
    """Defines how one named quantity is collected across the node tree.

    To add a new aggregatable quantity, subclass this, implement ``leaf_value``
    and ``combine``, and expose a module-level singleton if stateless.
    If stateful, make sure to override split_for_children appropriately.
    """

    def split_for_children(
        self, n_children: int, **kwargs
    ) -> list["TreeAggregator"]:
        """Default: same aggregator instance for every child."""
        return [self] * n_children

    @abstractmethod
    def leaf_value(self, node, x, _cache: dict | None = None) -> Any:
        """Value contributed by a single leaf node given its state slice
        ``x``."""
        ...

    @abstractmethod
    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> Any:
        """Combine children's values at a composite node.

        Parameters
        ----------
        child_values : list
            One entry per child, each the result of a recursive ``aggregate``
              call.
        node : network
            The composite node (available for e.g. ``node._aggregation``).
        x : array-like
            Full state slice of ``node``.
        """
        ...


class FullNorm(TreeAggregator):
    """Scalar in [0, 1]: aggregated norm across the network,
    following the norm_aggregators (network) and norm_func (leaf)
    of the systems"""

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._norm_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> float:
        return node.norm_aggregator.combine(
            child_values, node, x, _cache=_cache
        )


class DepthNorm(TreeAggregator):
    """List of children states up to a maximum depth. Mainly for aggregating
    results after execution."""

    def __init__(self, max_depth: int, leaves_only=True):
        self.max_depth = max_depth
        self.leaves_only = leaves_only

    def split_for_children(self, n_children, **kwargs):
        return [
            type(self)(
                max_depth=self.max_depth - 1, leaves_only=self.leaves_only
            )
        ] * n_children

    def leaf_value(self, node, x, _cache: dict | None = None) -> list:
        return node._norm_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> list:
        if self.max_depth <= 0:
            return node.norm_aggregator.combine(
                child_values, node, x, _cache=_cache
            )
        child_values = [
            c
            for v in child_values
            for c in (v if isinstance(v, list) else [v])
        ]
        if not self.leaves_only:
            child_values.append(
                node.aggregate(x, node.norm_aggregator, _cache=_cache)
            )
        return child_values


class NameAggregator(TreeAggregator):
    """List of node names following the DepthNorm, for labelling"""

    def __init__(self, max_depth: int, leaves_only=True):
        self.max_depth = max_depth
        self.leaves_only = leaves_only

    def split_for_children(self, n_children, **kwargs):
        return [
            type(self)(
                max_depth=self.max_depth - 1, leaves_only=self.leaves_only
            )
        ] * n_children

    def leaf_value(self, node, x, _cache: dict | None = None) -> list:
        return ["__leaf__"]

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> list:
        if self.max_depth <= 0:
            return ["__network__"]
        modified_names = [
            (
                child_v
                if not (child_v == "__leaf__" or child_v == "__network__")
                else node._element_names[i]
            )
            for i, child in enumerate(child_values)
            for child_v in child
        ]
        if not self.leaves_only:
            modified_names.append("__network__")
        return modified_names


class AvgNorm(TreeAggregator):
    """Scalar in [0, 1]: average norm value across all children."""

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._norm_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> float:
        return sum(child_values) / len(child_values)


class MinNorm(TreeAggregator):
    """Scalar in [0, 1]: minimum norm value across all children."""

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._norm_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> float:
        return np.min(np.array(child_values, dtype=float))


class MaxNorm(TreeAggregator):
    """Scalar in [0, 1]: maximum norm value across all children."""

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._norm_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> float:
        return np.max(np.array(child_values, dtype=float))


class StateNorm(TreeAggregator):
    """Flat list of per-leaf normalised state values."""

    def leaf_value(self, node, x, _cache: dict | None = None) -> list:
        return [node._norm_func(node, x, _cache=_cache)]

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> list:
        return [v for sublist in child_values for v in sublist]


class TempFeedback(TreeAggregator):
    """Summed climate feedback across the tree, including each network's own
    term."""

    def leaf_value(self, node, x, _cache: dict | None = None) -> float | list:
        if node._feedback == 0:
            return 0.0 if isinstance(x, float) else [0.0] * len(x)
        return node._feedback * node._feedback_func(node, x, _cache=_cache)

    def combine(
        self, child_values: list, node, x, _cache: dict | None = None
    ) -> float:
        fb = node._feedback
        if fb == 0:
            return sum(child_values)
        return (
            sum(child_values)
            + node._feedback_aggr(node, x, _cache=_cache) * fb
        )


class DerivNorm(TreeAggregator):
    """Normalised derivative for use in derivative couplings.

    Stateful: carries the raw ``dx`` for the node being queried.
    Instantiate fresh per source element: ``DerivNorm(dx=d_i)``.

    Leaves normalise ``dx`` via their own ``_deriv_norm_func``; composite
    nodes return ``dx`` unchanged (their state is already dimensionless).
    """

    def __init__(self, dx, combine=True):
        self.dx = dx
        self._combine = combine

    def split_for_children(self, n_children, **kwargs):
        if np.ndim(self.dx) == 0:
            return [self] * n_children
        if "slices" not in kwargs or "sizes" not in kwargs:
            raise ValueError(
                "Derivative requires child sizes and index slices"
            )
        slices = kwargs.pop("slices", [])
        sizes = kwargs.pop("sizes", [])
        return [
            type(self)(dx=float(self.dx[sl.start]) if sz == 1 else self.dx[sl])
            for sl, sz in zip(slices, sizes)
        ]

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._deriv_norm_func(node, self.dx, _cache=_cache)

    def combine(self, child_values: list, node, x, _cache: dict | None = None):
        if self._combine:
            return node.norm_aggregator.combine(
                child_values, node, x, _cache=_cache
            )
        return child_values


class DerivPostNorm(TreeAggregator):
    """Normalised derivative for use in derivative couplings.

    Stateful: carries the raw ``dx`` for the node being queried.
    Instantiate fresh per source element: ``DerivNorm(dx=d_i)``.

    Leaves normalise ``dx`` via their own ``_deriv_norm_func``; composite
    nodes return ``dx`` unchanged (their state is already dimensionless).
    """

    def __init__(self, dx, skip_combine=True):
        self.dx = dx
        self.skip_combine = skip_combine

    def split_for_children(self, n_children, **kwargs):
        if np.ndim(self.dx) == 0:
            return [self] * n_children
        if "slices" not in kwargs or "sizes" not in kwargs:
            raise ValueError(
                "Derivative requires child sizes and index slices"
            )
        slices = kwargs.pop("slices", [])
        sizes = kwargs.pop("sizes", [])
        return [
            type(self)(
                dx=float(self.dx[sl.start]) if sz == 1 else self.dx[sl],
                skip_combine=False,
            )
            for sl, sz in zip(slices, sizes)
        ]

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._deriv_norm_func(node, self.dx, _cache=_cache)

    def combine(self, child_values: list, node, x, _cache: dict | None = None):
        if self.skip_combine:
            return child_values
        return node.norm_aggregator.combine(child_values, node, x, _cache)


class WeightedNorm(TreeAggregator):
    """Weighted normalization of children. User needs to ensure that weights
    sum to 1, if the standard normalization approach is desired."""

    def __init__(self, weights):
        self.weights = weights

    def leaf_value(self, node, x, _cache: dict | None = None) -> float:
        return node._norm_func(node, x, _cache=_cache)

    def combine(self, child_values: list, node, x, _cache: dict | None = None):
        return np.dot(self.weights, np.array(child_values))


# initialization of stateless aggregators
FULL_NORM = FullNorm()
STATE_NORM = StateNorm()
TEMP_FEEDBACK = TempFeedback()
AVG_NORM = AvgNorm()
MIN_NORM = MinNorm()
MAX_NORM = MaxNorm()
