import math
import numpy as np
import abc

from pycascades.core.system.aggregators import (
    FULL_NORM,
    DerivNorm,
    DerivPostNorm,
)


class coupling(metaclass=abc.ABCMeta):
    """Abstract coupling class defining the data flow to and from couplings.
    New coupling implementations should extend this class, and might need to
    edit or override ``source_view`` or ``fold_result``.
    """

    normalized = False
    # if post_norm is true, it overrides normalized, since values need to
    # remain in vector shape before normalization after some operation.
    post_norm = False
    derivative = False

    def source_view(self, node, x_slice, _cache=None):
        """What this coupling receives as x_from."""
        if not self.derivative:
            return (
                node.aggregate(x_slice, FULL_NORM, _cache=_cache)
                if self.normalized and not self.post_norm
                else x_slice
            )
        else:
            return (
                node.aggregate(
                    np.zeros(np.atleast_1d(x_slice).shape),
                    DerivPostNorm(dx=x_slice),
                    _cache=_cache,
                )
                if self.post_norm
                else node.aggregate(
                    np.zeros(np.atleast_1d(x_slice).shape),
                    DerivNorm(dx=x_slice),
                    _cache=_cache,
                )
            )

    def fold_result(self, contrib, source_element, _cache=None):
        """Post-process contrib before adding to target — e.g. post-norm."""
        if self.derivative:
            if (not self.post_norm) or not hasattr(
                source_element, "norm_aggregator"
            ):
                return contrib
            else:
                return source_element.norm_aggregator.combine(
                    contrib.tolist(),
                    source_element,
                    np.zeros(contrib.shape),
                    _cache,
                )
        else:
            return (
                source_element.aggregate(contrib, FULL_NORM, _cache)
                if self.post_norm
                else contrib
            )

    @abc.abstractmethod
    def f(self, t, x_from, x_to):
        """Compute the coupling's impact on x_to"""
        raise NotImplementedError


class norm_derivative_coupling_elementwise(coupling):
    """For derivative couplings that require element-wise clipping (e.g.,
    meltwater only has an impact when melt rate is >=0).
    If weighted, the weighing is applied afterwards through post_norm.
    Note that this only skips the very last step of aggregation, in order to
    clip before that, but does have leaves apply their "deriv_norm_func",
    and potential aggregations at lower levels.
    """

    def __init__(self, strength, max_eff=np.inf, min_eff=-np.inf):
        self._strength = strength
        # True if the returned interaction values need to be normalized
        # according to the source element's norm aggregator afterwards
        self.post_norm = True
        self.derivative = True
        # True if inputs x_from, x_to should be normalized into one float.
        self.normalized = False
        self.min_eff = min_eff
        self.max_eff = max_eff

    def f(self, t, x_from, x_to):
        return self._strength * np.maximum(
            np.minimum(x_from, self.max_eff), self.min_eff
        )


class norm_derivative_coupling(coupling):
    """For derivative couplings that require normalized values. Thresholding is
    applied to the normalized value.
    """

    def __init__(self, strength, max_eff=np.inf, min_eff=-np.inf):
        self._strength = strength
        # True if inputs x_from, x_to should be normalized into one float.
        self.derivative = True
        self.normalized = True
        self.post_norm = False
        self.min_eff = min_eff
        self.max_eff = max_eff

    def f(self, t, x_from, x_to):
        # here, x_from is dx_from
        return self._strength * max(min(x_from, self.max_eff), self.min_eff)


class norm_coupling(coupling):
    """Linear coupling on normalized source value.

    x_to += strength * x_from_norm"""

    def __init__(self, strength):
        self._strength = strength
        self.normalized = True
        self.post_norm = False
        self.derivative = False

    def f(self, t, x_from, x_to):
        return self._strength * x_from


class linear_coupling(coupling):
    """Linear coupling directly on source value.

    x_to += strength * x_from_norm"""

    def __init__(self, strength):
        self._strength = strength
        self.normalized = False
        self.post_norm = False
        self.derivative = False

    def f(self, t, x_from, x_to):
        return self._strength * x_from[0]


class linear_average_coupling(coupling):
    """Linear coupling to the average of x_from. Same behavior as a network
    with ``child_aggregator=AVG_NORM`` with ``norm_coupling``."""

    sizes = (None, None)

    def __init__(self, strength, fromSize, toSize):
        self._strength = strength
        self.sizes = (fromSize, toSize)
        self.normalized = False

    def f(self, t, x_from, x_to):
        return (
            (np.ones(self.sizes) * self._strength / self.sizes[0]).T * x_from
        ).T


class multiplicative_coupling(coupling):
    """Multiplicative coupling of scalar or vector systems. No normalization
    before or after the operation.

    x_to += strength * x_from * x_to"""

    def __init__(self, strength):
        self._strength = strength
        self.normalized = False

    def f(self, t, x_from, x_to):
        # can also do vectorized multiplication
        return self._strength * np.asarray(x_from) * np.asarray(x_to)


class indexed_multiplicative_coupling(coupling):
    """This coupling is multiplicative between the index i of the from-system,
    and the index j of the to-system, essentially crossing the system layers.

    x_to[index_from] += strength * x_from[index_from] * x_to[index_to]"""

    def __init__(self, strength, index_from, index_to):
        self.strength = strength
        self.index_from = index_from
        self.index_to = index_to
        self.normalized = False

    def source_view(self, node, x_slice, _cache=None):
        """What this coupling receives as x_from."""
        return x_slice

    def fold_result(self, contrib, source_element, _cache=None):
        """Post-process contrib before adding to target — e.g. post-norm."""
        return contrib

    def f(self, t, x_from, x_to):
        return x_from[self.index_from] * x_to[self.index_to] * self.strength


class hopf_to_cusp(coupling):

    def __init__(self, strength, frequency, shift):
        self._strength = strength
        self._frequency = frequency
        self._shift = shift
        self.normalized = False

    def f(self, t, x_from, x_to):
        return (
            self._strength
            * x_from
            * math.sin(self._frequency * t + self._shift)
        )


class hopf_to_hopf(coupling):

    def __init__(self, strength, frequency, shift):
        self._strength = strength
        self._frequency = frequency
        self._shift = shift
        self.normalized = False

    def f(self, t, x_from, x_to):
        return (
            self._strength
            * x_to
            * x_from
            * math.sin(self._frequency * t + self._shift)
        )
