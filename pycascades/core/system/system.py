import numpy as np
import abc
from pycascades.core.system.coupling import coupling
import pycascades.core.system.system_utils as sysUtils
from pycascades.core.system.aggregators import (
    MAX_NORM,
    DepthNorm,
    NameAggregator,
    TreeAggregator,
    FULL_NORM,
    TEMP_FEEDBACK,
    AVG_NORM,
    MAX_NORM,
)
from typing import Any, Callable, Optional


def collect_events_from(node, out, offset):
    for key, f in getattr(node, "_events", {}).items():

        def make_event(node, f, offset, size):
            def event(t, y):
                return f(node, y[offset : offset + size])

            event.terminal = getattr(f, "terminal", False)
            event.direction = getattr(f, "direction", 0)
            return event

        out.append((key, make_event(node, f, offset, node.size())))
    for el, idx in zip(
        getattr(node, "_elements", []), getattr(node, "_indices", [])
    ):
        collect_events_from(el, out, offset + idx)


class system(metaclass=abc.ABCMeta):
    """Baseclass for systems (generic implementation).

    Subclass from network or leaf rather than system, unless making substantial
    changes to the framework.

    Every system must implement: ``size``, ``f``, ``aggregate``.

    Event registration + detection provided on the base.
    """

    @classmethod
    def __subclasshook__(cls, subclass):
        return (
            hasattr(subclass, "size")
            and callable(subclass.size)
            and hasattr(subclass, "f")
            and hasattr(subclass, "f")
            and callable(subclass.f)
            and hasattr(subclass, "aggregate")
            and callable(subclass.aggregate)
            and hasattr(subclass, "collect_events")
            and callable(subclass.collect_events)
            or NotImplemented
        )

    @abc.abstractmethod
    def size(self):
        """Number of numerically integrated variables owned by this system."""
        raise NotImplementedError

    @abc.abstractmethod
    def f(self, x, t):
        """The numerically integrated function, returning a derivative vector
        of length `size(self).`"""
        raise NotImplementedError

    @abc.abstractmethod
    def aggregate(self, x, aggregator: TreeAggregator, **kwargs) -> Any:
        """Walk this node's subtree collecting the quantity defined by
        ``aggregator``. Aggregators follow a visitor-pattern, s.t. nodes only
        pass them downwards.

        Parameters
        ----------
        x : float or np.ndarray
            State vector
        aggregator : TreeAggregator
            The aggregator currently visiting this node."""
        raise NotImplementedError

    def register_event(self, f: Callable, event_name: str):
        """Register a Callable as a state-based integration event.

        Parameters
        ----------
        f : Callable
            Event function with signature (node, x), with x as the node's
            state variable(s).
        event_name : str
            Name for identification in numeric integration results.
        """
        self._events[event_name] = f

    def collect_events(self) -> list:
        """Returns all events registered on this tree (node itself and below)

        Returns:
            list: Events in the shape [(name, event)]
        """
        out = []
        collect_events_from(self, out, 0)
        return out


class network(system):
    """Composite node coupling an ordered list of child
    ``system`` nodes.

    Parameters
    ----------
    child_aggregator : TreeAggregator
        Aggregator to combine child values into a ``FULL_NORM``.
        Defaults to AVG_NORM.
    """

    def __init__(self, child_aggregator=AVG_NORM):
        self._elements: list[system] = []
        self._indices = []
        self._couplings = []
        self._events: dict = {}
        self.norm_aggregator = child_aggregator

    def size(self):
        return np.sum([element.size() for element in self._elements])

    def add_element(self, element: system):
        """Introduce a new system as a direct child of this network. `element`
        must not be the child of this or another system yet.

        Parameters
        ----------
        element : system
            New element to be added as a child.
        """
        self._elements.append(element)
        if len(self._indices) > 0 and len(self._elements) > 1:
            self._indices.append(self._indices[-1] + self._elements[-2].size())
        else:
            self._indices.append(0)

    def add_coupling(
        self, from_coupling: int, to_coupling: int, coupling: coupling
    ):
        """Add a new coupling between indices of elements on this node.

        Parameters
        ----------
        from_coupling : int
            index of source element
        to_coupling : int
            index of target element
        coupling : coupling
            coupling object
        """
        self._couplings.append((from_coupling, to_coupling, coupling))

    def f(self, x, t):
        n = self.size()
        result = np.zeros(n)

        # interactions additive
        for i, j, val in self._couplings:
            sizeFrom, sizeTo = (
                self._elements[i].size(),
                self._elements[j].size(),
            )
            target_slice = slice(self._indices[j], self._indices[j] + sizeTo)
            xFrom = val.source_view(
                self._elements[i],
                x[self._indices[i] : self._indices[i] + sizeFrom],
            )
            contrib = np.atleast_1d(
                val.fold_result(
                    val.f(
                        t,
                        xFrom,
                        x[target_slice],
                    ),
                    self,
                )
            )
            if contrib.shape == (sizeFrom, sizeTo):
                result[target_slice] += contrib.sum(axis=0)
            else:
                result[target_slice] += np.broadcast_to(contrib, (sizeTo,))

        # determine the self-dynamics of each subsystem recursively
        for i, element in enumerate(self._elements):
            idx = self._indices[i]
            sz = element.size()
            result[idx : idx + sz] += (
                element.f(x[idx], t)
                if sz == 1
                else element.f(x[idx : idx + sz], t)
            )

        return result

    def aggregate(self, x, aggregator: TreeAggregator, **kwargs) -> Any:
        # first walk all children and collect their values
        child_aggs = aggregator.split_for_children(len(self._elements))
        child_values = [
            el.aggregate(x[sl:sl_end], child_agg)
            for el, sl, sl_end, child_agg in zip(
                self._elements,
                self._indices,
                np.array(self._indices)
                + np.array([el.size() for el in self._elements]),
                child_aggs,
            )
        ]
        # second, combine the children values and return
        return aggregator.combine(child_values, self, x)


class leaf(system):
    """Leaf node managing one or more integrated variables.

    Parameters
    ----------
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x) -> float | np.ndarray``.
    """

    def __init__(self, norm_func=None):
        self._events: dict = {}
        self._norm_func = norm_func or self._default_norm

    def _default_norm(self, node, x, **kwargs):
        """Default norm function to be overridden by subclasses of `leaf`.
        Serves as a fallback for ``_norm_func``, unless specified.

        Parameters
        ----------
        node : forced_leaf
            The leaf node itself, for full information access
        x : float | np.ndarray
            Current state

        Returns:
            float | np.ndarray: normalized state value
        """
        return x

    def aggregate(self, x, aggregator: TreeAggregator, **kwargs) -> Any:
        return aggregator.leaf_value(self, x[0])


class double_fold(leaf):
    """Leaf node: cusp/fold normal form.

    dx/dt = (1 / τ) · [ a·(x−x₀)³ + b·(x−x₀) + c(t) ],

    Parameters
    ----------
    a, b : float
        Polynomial coefficients of the normal form.
    c : Callable
        Function of time to return the offset of the fold, incl. forcing.
    x_0 : float
        State offset (centre of the fold).
    timescale : float
        Base timescale passed as third argument to ``timescale_func``.
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x) -> float | np.ndarray``.
    """

    def __init__(
        self,
        a=-1,
        b=1,
        c=lambda t: 0,
        x_0=0.0,
        timescale=1,
        norm_func=None,
    ):
        self._par = {}
        self._par["a"] = a
        self._par["b"] = b
        self._par["c"] = c
        self._par["x_0"] = x_0
        self._par["timescale"] = timescale
        super().__init__(norm_func)

    def size(self):
        return 1

    def f(self, x, t):
        return np.array(
            (1 / self._par["timescale"])
            * (
                self._par["a"] * pow(x - self._par["x_0"], 3)
                + self._par["b"] * (x - self._par["x_0"])
                + self._par["c"].__call__(t)
            )
        )


class dynamic_double_fold(leaf):
    """Leaf node: cusp/fold normal form with dynamic timescales.

    dx/dt = (1 / τ(t, f(t))) · [ a·(x−x₀)³ + b·(x−x₀) + c + f(t) ],

    Parameters
    ----------
    a, b, c : float
        Polynomial coefficients of the normal form.
    x_0 : float
        State offset (centre of the fold).
    f : Callable
        Forcing as a function of time.
    timescale : Callable
        Timescale of the dynamics as callable of (time, forcing).
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x) -> float | np.ndarray``.
    """

    def __init__(
        self,
        a=-1,
        b=1,
        c=0,
        x_0=0.0,
        f=lambda t: 0,
        timescale=lambda t, forcing: 10,
        norm_func=None,
    ):
        self._par = {}
        self._par["a"] = a
        self._par["b"] = b
        self._par["c"] = c
        self._par["x_0"] = x_0
        self._par["f"] = f
        self._par["timescale"] = timescale
        super().__init__(norm_func)

    def size(self):
        return 1

    def f(self, x, t):
        return np.array(
            (1 / self._par["timescale"](t, self._par["f"](t)))
            * (
                self._par["a"] * pow(x - self._par["x_0"], 3)
                + self._par["b"] * (x - self._par["x_0"])
                + self._par["c"]
                + self._par["f"](t)
            )
        )


class vectorized_double_fold(leaf):
    """For vectorized double folds with only linear interactions.

    Parameters
    ----------
    a, b, c : np.ndarray
        Polynomial coefficients of the normal form.
    x_0 : np.ndarray
        State offset (centre of the folds).
    interaction_matrix: np.ndarray
        Interaction matrix multiplied with state x gives
        the vector of effects on variables, as ``interaction_matrix @ x``.
    f : Callable
        Forcing as a function of time, returns float or np.ndarray.
    timescale : Callable
        Timescale as a function of (time, forcing), returns float or
        np.ndarray.
        The shape of ``forcing`` is the shape of the return of ``f`` (defaults
        to float 0).
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x) -> float | np.ndarray``.
    norm_aggregator : TreeAggregator
        Aggregator to combine child values into a ``FULL_NORM``.
        Defaults to ``AVG_NORM``.
    """

    """Since this combines multiple leaves, it uses leaf_value AND combine with
    aggregators, so additionally to leaf properties it exposes
    norm_aggregator."""

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        x_0: np.ndarray,
        interaction_matrix: np.ndarray,
        f: Callable = lambda t: 0,
        timescale: Callable = lambda t, f: 1,
        norm_func: Optional[str | Callable] = None,
        norm_aggregator: TreeAggregator = AVG_NORM,
    ):
        self._par = {
            "a": a,
            "b": b,
            "c": c,
            "f": f,
            "x_0": x_0,
            "timescale": timescale,
            "interact": interaction_matrix,
        }
        self.norm_aggregator = norm_aggregator
        super().__init__(norm_func)

    def size(self) -> int:
        return len(self._par["a"])

    def f(self, x, t) -> list:
        p = self._par
        # determine linear interactions, additive to other forcing and
        # interactions
        ia = p["interact"] @ x
        dx = x - p["x_0"]
        # here interaction and forcing are simply additive, user needs to know
        # whether initialization is at +1 or -1 and adapt interaction signs
        # accordingly
        return np.atleast_1d(
            (1.0 / p["timescale"](t, p["f"](t)))
            * (p["a"] * dx**3 + p["b"] * dx + p["c"] + ia + p["f"](t))
        )


class pitchfork(leaf):
    """Leaf node: Pitchfork bifurcation.
    Can also be used as polar representation of hopf.

    dx/dt = ax · (c−x²)

    Parameters
    ----------
    a, c: float
        Polynomial coefficients of the normal form.
    """

    def __init__(self, a, c):
        self._par["a"] = a
        self._par["c"] = c
        super().__init__(None)

    def size(self):
        return 1

    def f(self, x, t):
        return np.array((self._par["c"] - pow(x, 2)) * x * self._par["a"])


class forced_system(metaclass=abc.ABCMeta):
    """Abstract base for all nodes (leaf and composite) in the advanced
    implementation.

    Every forced system must implement: ``size``, ``f``, ``f_forced``,
    ``aggregate``, ``fix_tree``, ``get_initial_state``.

    Event registration + detection provided on the base.
    Convenience methods provided on the base: ``aggregate_many``,
    ``get_normalized_states``.
    """

    @classmethod
    def __subclasshook__(cls, subclass):
        return (
            hasattr(subclass, "size")
            and callable(subclass.size)
            and hasattr(subclass, "f")
            and callable(subclass.f)
            and hasattr(subclass, "f_forced")
            and callable(subclass.f_forced)
            and hasattr(subclass, "aggregate")
            and callable(subclass.aggregate)
            and hasattr(subclass, "fix_tree")
            and callable(subclass.fix_tree)
            and hasattr(subclass, "collect_events")
            and callable(subclass.collect_events)
            and hasattr(subclass, "register_event")
            and callable(subclass.register_event)
            and hasattr(subclass, "get_initial_state")
            and callable(subclass.get_initial_state)
            or NotImplemented
        )

    @abc.abstractmethod
    def size(self) -> int:
        """Number of numerically integrated variables owned by this system."""
        raise NotImplementedError

    @abc.abstractmethod
    def f(self, x, t) -> list:
        """Top-level ODE entry point — no parent forcing or interactions.

        Creates a fresh step cache and delegates to ``f_forced``.
        Concrete implementations should add their own forcing here before
        calling ``f_forced``.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def f_forced(
        self, x, t: float, forcing: float, interactions, _cache: dict
    ) -> list:
        """Compute time derivatives given accumulated forcing and interactions.

        Parameters
        ----------
        x : float or np.ndarray
            State vector
        t : float
            Time
        forcing : float
            Scalar external forcing passed down the tree.
        interactions : float or np.ndarray
            Accumulated coupling signals, same shape as x.
        _cache : dict
            Shared per-step cache created by the root ``f()`` call.
            Keyed by ``(type(aggregator), id(node))``. Never store across
            steps.

        Returns list of floats, length ``self.size()``.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def aggregate(self, x, aggregator: TreeAggregator, _cache: dict) -> Any:
        """Walk this node's subtree collecting the quantity defined by
        ``aggregator``. Aggregators follow a visitor-pattern, s.t. nodes only
        pass them downwards.

        Parameters
        ----------
        x : float or np.ndarray
            State vector
        aggregator : TreeAggregator
            The aggregator currently visiting this node.
        _cache : dict
            Shared cache — pass the same dict across multiple ``aggregate``
            calls on the same ``x`` to avoid redundant leaf walks.
            Pass ``{}`` for one-off diagnostic calls.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def fix_tree(self):
        """Prepare the node for integration for the first time.

        Call once after the tree is fully constructed and before the first
        ``f()`` call. Freezes any derived structural quantities (size,
        derivative order, children sizes, etc.) that are expensive to recompute
        at every step. The tree must not be structurally modified after this.
        """
        raise NotImplementedError

    def register_event(self, f: Callable, event_name: str):
        """Register a Callable as a state-based integration event.

        Parameters
        ----------
        f : Callable
            Event function with signature (node, x), with x as the node's
            state variable(s).
        event_name : str
            Name for identification in numeric integration results.
        """
        self._events[event_name] = f

    def collect_events(self) -> list:
        """Returns all events registered on this tree (node itself and below)

        Returns:
            list: Events in the shape [(name, event)]
        """
        out = []
        collect_events_from(self, out, 0)
        return out

    @abc.abstractmethod
    def get_initial_state(self) -> np.ndarray:
        """Return the natural initial state for this node as a flat array.

        For leaf nodes: (usually) "intact state" at zero forcing.
        For networks: concatenation of all children's initial states.

        Requires ``fix_tree()`` to have been called first.
        """
        raise NotImplementedError

    def aggregate_many(self, x, aggregators: list) -> list:
        """Convenience method:

        Evaluate multiple aggregators over ``x`` sharing one cache.

        Useful for post-hoc diagnostics: leaf norm calls are not duplicated
        across aggregators evaluated over the same ``x``.

        Parameters
        ----------
        x : float or np.ndarray
        aggregators : list[TreeAggregator]
        """
        cache = {}
        return [self.aggregate(x, agg, cache) for agg in aggregators]

    def get_normalized_states(self, x, get_names=True):
        """Convenience method:

        Gets the normalized state of all variables from a non-normalized
        integrator result.
        By default also returns the names of the corresponding elements, i.e.
        (norm_states, names), otherwise just norm_states.

        This is a wrapper for a DepthNorm and name aggregation of depth 1,
        each returning only leaf values.

        Parameters
        ----------
        x : float or np.ndarray
        get_names : bool
        """
        valueAgg = DepthNorm(max_depth=1, leaves_only=True)
        nameAgg = NameAggregator(max_depth=1, leaves_only=True)
        values, names = self.aggregate_many(x, [valueAgg, nameAgg])
        if get_names:
            return values, names
        return values


# ---------------------------------------------------------------------------
# Composite networks
# ---------------------------------------------------------------------------


class forced_network(forced_system):
    """Composite node coupling an ordered list of child
    ``forced_system`` nodes.

    Parameters
    ----------
    forcing : callable(t) -> float
        Global external forcing applied at the top level.
    feedback : float
        Scale of temperature feedback multiplied with the norm determined by
        ``feedback_norm``.
    feedback_norm : str | Callable | None (default None)
        Feedback normalization function. Passing None resolves to
        ``FULL_NORM``, but can be overridden by callables.
    norm_aggregator : TreeAggregator
        Aggregator to combine child values into a ``FULL_NORM``.
        Defaults to ``AVG_NORM``.
    event_aggregator : TreeAggregator
        Aggregator to evaluate registered events on this node.
        Defaults to ``MAX_NORM`` (i.e., maximally degraded child system).
    """

    def __init__(
        self,
        forcing: Callable = lambda t: 0,
        feedback: float = 0,
        feedback_norm=None,
        norm_aggregator: TreeAggregator = AVG_NORM,
        event_aggregator: TreeAggregator = MAX_NORM,
    ):
        self._elements: list[forced_system] = []
        self._element_names: list[str] = []
        self._indices: list[int] = []
        self._couplings: list[tuple] = []  # (from_idx, to_idx, coupling)
        self._derivCouplings: dict[int, list[tuple]] = (
            {}
        )  # src -> [(tgt, cpl), ...]
        self._derivOrder: list[int] = []

        self._forcing = forcing
        self._feedback = feedback
        self.norm_aggregator = norm_aggregator
        self.event_aggregator = event_aggregator
        self._events: dict = {}
        self._tree_cache: dict = {}  # populated by fix_tree()
        # feedback_func signature: (node, x, _cache) -> float
        # Default: FULL_NORM aggregation across children.
        # callable: user-supplied, same signature.
        if feedback_norm is None:
            self._feedback_aggr: Callable = (
                lambda node, x, _cache: node.aggregate(x, FULL_NORM, _cache)
            )
        elif callable(feedback_norm):
            self._feedback_aggr: Callable = feedback_norm
        else:
            raise ValueError(f"Unknown feedback_norm: {feedback_norm!r}")

    # ------------------------------------------------------------------
    # Tree construction
    # ------------------------------------------------------------------

    def size(self) -> int:
        v = self._tree_cache.get("size")
        if v is None:
            v = int(sum(e.size() for e in self._elements))
        return v

    def add_element(self, element: forced_system, name: str = ""):
        """Introduce a new system as a direct child of this network. `element`
        must not be the child of this or another system yet.

        Parameters
        ----------
        element : forced_system
            New element to be added as a child.
        name : str
            Element name for labelling.
        """
        self._indices.append(
            self._indices[-1] + self._elements[-1].size()
            if self._elements
            else 0
        )
        self._elements.append(element)
        self._element_names.append(name)
        self._tree_cache.pop("size", None)

    def add_named_coupling(
        self,
        from_name: str,
        to_name: str,
        coupling,
        deriv_coupling: bool = False,
    ):
        """Add a new coupling between names of elements on this node.

        Parameters
        ----------
        from_coupling : str
            index of source element
        to_coupling : str
            index of target element
        coupling : coupling
            coupling object
        deriv_coupling : bool
            True if coupled to the derivative of the source element.
        """
        from_idx = self._element_names.index(from_name)
        to_idx = self._element_names.index(to_name)
        self.add_coupling(from_idx, to_idx, coupling, deriv_coupling)

    def add_coupling(
        self,
        from_idx: int,
        to_idx: int,
        coupling,
        deriv_coupling: bool = False,
    ):
        """Register a coupling between two child elements.

        Parameters
        ----------
        from_idx : int
        to_idx : int
        coupling : coupling
        deriv_coupling : bool
            True if coupled to the derivative of the source element.
        """
        if deriv_coupling:
            self._derivCouplings.setdefault(from_idx, []).append(
                (to_idx, coupling)
            )
        else:
            self._couplings.append((from_idx, to_idx, coupling))

    # ------------------------------------------------------------------
    # ODE evaluation
    # ------------------------------------------------------------------

    def f(self, x, t, diagnostic=False) -> list:
        cache = {}
        if diagnostic:
            cache["cache_miss"] = 0
            cache["cache_hit"] = 0
        forcing = self._forcing(t) + self.aggregate(x, TEMP_FEEDBACK, cache)
        result = self.f_forced(x, t, forcing, np.zeros(self.size()), cache)
        if diagnostic:
            return result, cache
        return result

    def f_forced(
        self, x, t: float, forcing: float, interactions, _cache: dict
    ) -> list:
        x = np.atleast_1d(x)
        # get all standard interactions (non-derivative)
        interactions_full = np.atleast_1d(interactions)
        for i, j, cpl in self._couplings:
            idx_j = self._indices[j]
            source_size = self._element_sizes[i]
            target_size = self._element_sizes[j]
            xFrom = cpl.source_view(
                self._elements[i],
                x[self._indices[i] : self._indices[i] + source_size],
                _cache,
            )
            contrib = np.asarray(
                cpl.fold_result(
                    cpl.f(
                        t,
                        xFrom,
                        x[self._indices[j] : self._indices[j] + target_size],
                    ),
                    self._elements[i],
                    xFrom,
                )
            )
            interactions_full[idx_j : idx_j + target_size] += contrib
        # in the order of derivative dependencies, resolve for full derivative
        # values for every network element ("depth first")
        order = (
            self._derivOrder
            if self._derivOrder
            else range(len(self._elements))
        )
        diag_buf = np.zeros(self._tree_cache["size"])

        for i in order:
            el = self._elements[i]
            idx = self._indices[i]
            source_size = self._element_sizes[i]
            x_i = x[idx : idx + source_size]
            ia_i = interactions_full[idx : idx + source_size]
            # 1. depth first, get the derivatives in sub-network of element el
            diag_buf[idx : idx + source_size] = (
                el.f_forced(float(x_i[0]), t, forcing, float(ia_i[0]), _cache)
                if source_size == 1
                else el.f_forced(x_i, t, forcing, ia_i, _cache)
            )
            # 2. then calculate all outgoing derivatives.
            if i in self._derivCouplings:
                raw_dx = (
                    float(diag_buf[idx])
                    if source_size == 1
                    else diag_buf[idx : idx + source_size]
                )
                for j, cpl in self._derivCouplings[i]:
                    target_size = self._element_sizes[j]
                    idx_j = self._indices[j]
                    x_to = x[idx_j : idx_j + target_size]
                    dx = cpl.source_view(
                        self._elements[i],
                        raw_dx,
                        _cache,
                    )
                    # x_to remains unused here in all current implementations,
                    # the empty argument of fold_result is x_from
                    contrib = np.asarray(
                        cpl.fold_result(
                            cpl.f(
                                t,
                                dx,
                                x_to,
                            ),
                            self._elements[i],
                            _cache,
                        )
                    )
                    interactions_full[idx_j : idx_j + target_size] += contrib

        return diag_buf

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self, x, aggregator: TreeAggregator, _cache: dict) -> Any:
        key = (type(aggregator), id(self))
        if key not in _cache:
            child_aggs = aggregator.split_for_children(
                len(self._elements),
                slices=self._element_slices,
                sizes=self._element_sizes,
            )
            child_values = [
                el.aggregate(x[sl], child_agg, _cache)
                for el, sl, child_agg in zip(
                    self._elements, self._element_slices, child_aggs
                )
            ]
            _cache[key] = aggregator.combine(child_values, self, x, _cache)
            if "cache_miss" in _cache:
                _cache["cache_miss"] += 1
        elif "cache_hit" in _cache:
            _cache["cache_hit"] += 1
        return _cache[key]

    # ------------------------------------------------------------------
    # Tree initialisation
    # ------------------------------------------------------------------

    def fix_tree(self):
        n = len(self._elements)
        if self._derivCouplings:
            deriv_matrix = np.zeros((n, n), dtype=int)
            for src, targets in self._derivCouplings.items():
                for tgt, _ in targets:
                    deriv_matrix[tgt, src] = 1
            calc_ord = sysUtils.topological_order_from_matrix(deriv_matrix)
            if calc_ord is None:
                raise RuntimeError(
                    "Derivative coupling graph contains a cycle."
                )
            self._derivOrder = calc_ord
        self._tree_cache["size"] = int(sum(e.size() for e in self._elements))
        self._element_sizes = [el.size() for el in self._elements]
        self._element_slices = [
            slice(idx, idx + sz)
            for idx, sz in zip(self._indices, self._element_sizes)
        ]
        for el in self._elements:
            el.fix_tree()

    def get_initial_state(self) -> np.ndarray:
        return np.concatenate(
            [el.get_initial_state() for el in self._elements]
        )


class forced_leaf(forced_system):
    """Leaf node managing one or more integrated variables.

    Parameters
    ----------
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x, _cache) -> float | np.ndarray``.
    deriv_norm_func : Callable | None (default None)
        Derivative normalization function. Defaults to ``_default_deriv_norm``.
        callable signature: ``(node, dx, _cache) -> float | np.ndarray``.
    feedback : float
        Amplitude of max. temperature feedback, to be multiplied with the norm
        determined by ``feedback_norm``.
    feedback_norm : Callable | None (default None)
        Feedback normalization function. Passing None resolves to
        ``_default_norm``, but can be overridden by callables.
        callable signature: ``(node, x, _cache) -> float | np.ndarray``.
    event_aggregator : TreeAggregator
        Which norm is used when evaluating registered events on this leaf.
        Defaults to ``FULL_NORM``.
    """

    def __init__(
        self,
        norm_func=None,
        deriv_norm_func=None,
        feedback=0,
        feedback_norm=None,
        event_aggregator=FULL_NORM,
    ):
        self._par = {}
        self._events = {}
        self._feedback = feedback
        self._norm_func = norm_func or self._default_norm
        self._deriv_norm_func = deriv_norm_func or self._default_deriv_norm
        self._feedback_func = feedback_norm or self._norm_func
        self.event_aggregator = event_aggregator

    def aggregate(self, x, aggregator: TreeAggregator, _cache: dict) -> Any:
        key = (type(aggregator), id(self))
        if key not in _cache:
            _cache[key] = aggregator.leaf_value(self, x[0], _cache)
            if "cache_miss" in _cache:
                _cache["cache_miss"] += 1

        elif "cache_hit" in _cache:
            _cache["cache_hit"] += 1
        return _cache[key]

    def _default_norm(self, node, x, _cache=None):
        """Default norm function to be overridden by subclasses of `leaf`.
        Serves as a fallback for ``_norm_func``, unless specified.
        Implementations usually normalize to [0,1] space.

        Parameters
        ----------
        node : forced_leaf
            The leaf node itself, for full information access
        x : float | np.ndarray
            Current state
        _cache : dict, optional
            Cache object, by default None

        Returns:
            float | np.ndarray: normalized state value
        """
        raise NotImplementedError

    def _default_deriv_norm(self, node, dx, _cache=None):
        """Default derivative norm function to be overridden by subclasses of
        `leaf`. Serves as a fallback for ``_deriv_norm_func``, unless
        specified. The derivative is normalized with respect to the state
        space, i.e., usually the fraction of [0,1] space crossed within one
        unit of time.


        Parameters
        ----------
        node : forced_leaf
            The leaf node itself, for full information access
        x : float | np.ndarray
            Current derivative of state
        _cache : dict, optional
            Cache object, by default None

        Returns:
            float | np.ndarray: normalized derivative value
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Leaf node — double-fold (cusp) bifurcation
# ---------------------------------------------------------------------------


class forced_double_fold(forced_leaf):
    """Leaf node: forced cusp/fold normal form.

    dx/dt = (1 / τ(x, F)) · [ a·(x−x₀)³ + b·(x−x₀) + c + F ],

    where F = forcing(t) + interactions and τ = timescale_func(x, F,
    timescale_0).

    Parameters
    ----------
    a, b, c : float
        Polynomial coefficients of the normal form.
    x_0 : float
        State offset (centre of the fold).
    timescale_0 : float
        Base timescale passed as third argument to ``timescale_func``.
    timescale_func : callable(x, F, timescale_0) -> float
        Returns the effective, forcing-dependent timescale. Default is
        constant: returns timescale_0.
    forcing : callable(t) -> float
        Optional local forcing function. Allows this leaf to be run standalone
        via ``f(x, t)`` without a parent network. Defaults to zero.
    feedback : float
        Amplitude of max. temperature feedback, to be multiplied with the norm
        determined by ``feedback_norm``.
    norm_func : Callable | None (default None)
        Sets the norm for state, and feedback simultaneously. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x, _cache) -> float | np.ndarray``.
    deriv_norm_func : Callable | None (default None)
        Overrides derivative normalisation only. Defaults to
        ``_default_deriv_norm``.
        callable signature: ``(node, dx, _cache) -> float | np.ndarray``.
    feedback_norm : Callable | None (default None)
        Overrides feedback norm. Defaults to match ``norm_func``.
        callable signature: ``(node, x, _cache) -> float | np.ndarray``.
    event_aggregator : TreeAggregator
        Which norm is used when evaluating registered events on this leaf.
        Defaults to ``FULL_NORM``.
    """

    def __init__(
        self,
        a: float = -1,
        b: float = 1,
        c: float = 0,
        x_0: float = 0.0,
        timescale_0: float = 10,
        timescale_func: Callable = (
            lambda x, forcing, timescale, tree_cache: timescale
        ),
        forcing: Callable = lambda t: 0,
        forcing_transform: Callable = lambda F: F,
        feedback: float = 0,
        norm_func: Optional[str | Callable] = None,
        deriv_norm_func: Optional[str | Callable] = None,
        feedback_norm: Optional[str | Callable] = None,
        event_aggregator: TreeAggregator = FULL_NORM,
    ):
        super().__init__(
            norm_func=norm_func,
            deriv_norm_func=deriv_norm_func,
            feedback=feedback,
            feedback_norm=feedback_norm,
            event_aggregator=event_aggregator,
        )
        self._par = {
            "a": a,
            "b": b,
            "c": c,
            "x_0": x_0,
            "timescale_0": timescale_0,
            "timescale_func": timescale_func,
            "forcing_transform": forcing_transform,
        }
        self._forcing = forcing
        self._tree_cache: dict = {}

    def size(self) -> int:
        return 1

    def f(self, x, t) -> list:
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
        # starts at ~ +1, so forcing is subtractive
        p = self._par
        F = p["forcing_transform"](forcing + interactions)
        tau = p["timescale_func"](x, F, p["timescale_0"], self._tree_cache)
        dx = x - p["x_0"]
        return [(1.0 / tau) * (p["a"] * dx**3 + p["b"] * dx + p["c"] - F)]

    def fix_tree(self):
        x_min, x_max = sysUtils.min_max_cusp(
            self._par["a"], self._par["b"], self._par["c"], self._par["x_0"]
        )
        f_tipToDegraded, f_tipToIntact = sysUtils.f_tip_cusp(
            self._par["a"], self._par["b"], self._par["c"]
        )
        x_tipToDegraded, x_tipToIntact = sysUtils.x_tip_cusp(
            self._par["a"], self._par["b"], self._par["c"], self._par["x_0"]
        )
        self._tree_cache["x_min"] = x_min
        self._tree_cache["x_max"] = x_max
        self._tree_cache["f_tipToDegraded"] = f_tipToDegraded
        self._tree_cache["f_tipToIntact"] = f_tipToIntact
        self._tree_cache["x_tipToDegraded"] = x_tipToDegraded
        self._tree_cache["x_tipToIntact"] = x_tipToIntact

    def get_initial_state(self) -> np.ndarray:
        """Return the intact equilibrium at zero forcing (x_max).

        Requires ``fix_tree()`` to have been called first.
        """
        x_max = self._tree_cache.get("x_max")
        if x_max is None:
            raise ValueError(
                "No equilibrium found, or fix_tree() not yet called."
            )
        return np.array([x_max])

    def _default_deriv_norm(self, node, dx, _cache=None) -> float:
        """Deriv norm: normalise by calibrated bistable width."""
        x_min = node._tree_cache.get("x_min")
        x_max = node._tree_cache.get("x_max")
        return dx / (x_min - x_max)

    def _default_norm(self, node, x, _cache=None) -> float:
        """State norm: 0 as intact, 1 as degraded at tipping forcing."""
        x_min = node._tree_cache.get("x_min")
        x_max = node._tree_cache.get("x_max")
        v = (x - x_max) / (x_min - x_max)
        return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


# ---------------------------------------------------------------------------
# Leaf node — linear element in normalised [0, 1] state space
# ---------------------------------------------------------------------------


class linear_elem(forced_leaf):
    """Leaf node: linear degradation in normalised state space.

    dx/dt = (1 / τ(x, F)) · a · (equilibrium(t, x, F) − x)

    States lie in [0, 1] by convention:
        0 — fully intact
        1 — fully degraded

    The ``equilibrium`` function defines the equilibrium at any forcing (and
    time), expressed in the same [0, 1] space.

    Because the state is already normalised, no norm_func is needed — the
    default norm is simply ``x`` itself, clipped to [0, 1].

    Parameters
    ----------
    a : float
        Restoring strength (stiffness). Positive means x is attracted to
        equilibrium.
    equilibrium : callable(t, x, F) -> float
        Target state in [0, 1] as a function of time, current state, and
        total forcing F = forcing + interactions.
    timescale_0 : float
        Base timescale passed as third argument to ``timescale_func``.
    timescale_func : callable(x, F, timescale_0) -> float
        Returns the effective timescale. Default is constant: returns
        ``timescale_0``.
    forcing : callable(t) -> float
        Optional local forcing function. Allows this leaf to be run standalone
        via ``f(x, t)`` without a parent network. Defaults to zero.
    feedback : float
        Amplitude of max. temperature feedback, to be multiplied with the norm
        determined by ``feedback_norm``.
    event_aggregator : TreeAggregator
        Which norm is used when evaluating registered events on this leaf.
        Defaults to ``FULL_NORM`` (which is just x itself here).
    """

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
            norm_func=None,
            deriv_norm_func=None,
            feedback=feedback,
            feedback_norm=feedback_norm,
            event_aggregator=event_aggregator,
        )
        self._par = {
            "a": a,
            "equilibrium": equilibrium,
            "timescale_0": timescale_0,
            "timescale_func": timescale_func,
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
        F = forcing + interactions
        tau = p["timescale_func"](x, F, p["timescale_0"], self._tree_cache)
        return [(1.0 / tau) * p["a"] * (p["equilibrium"](t, x, F) - x)]

    def fix_tree(self):
        """No derived quantities to compute — state space is fixed by
        convention."""
        pass

    def get_initial_state(self) -> np.ndarray:
        """Return the fully intact state: 0.0 in normalised [0, 1] space."""
        return np.array([0.0])

    def _default_deriv_norm(self, node, dx, _cache=None):
        return float(dx)

    def _default_norm(self, node, x, _cache=None):
        return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class vectorized_forced_double_fold(forced_leaf):
    """For vectorized double cusps with only linear interactions and
    constant timescale.

    Parameters
    ----------
    a, b, c : np.ndarray
        Polynomial coefficients of the normal form.
    x_0 : np.ndarray
        State offset (centre of the folds).
    timescale_0 : np.ndarray
        Timescales as vector of floats (fixed).
    interaction_matrix: np.ndarray
        Interaction matrix multiplied with state x gives
        the vector of effects on variables, as ``interaction_matrix @ x``.
    forcing : Callable
        Forcing as a function of time, returns float or np.ndarray.
    feedback : float
        Amplitude of max. temperature feedback, to be multiplied with the norm
        determined by ``feedback_norm``.
    norm_func : Callable | None (default None)
        Normalization function for ``FULL_NORM``. Defaults to
        ``_default_norm``.
        callable signature: ``(node, x) -> float | np.ndarray``.
    deriv_norm_func : Callable | None (default None)
        Overrides derivative normalisation only. Defaults to
        ``_default_deriv_norm``.
        callable signature: ``(node, dx, _cache) -> float | np.ndarray``.
    feedback_norm : Callable | None (default None)
        Overrides feedback norm. Defaults to match ``norm_func``.
        callable signature: ``(node, x, _cache) -> float | np.ndarray``.
    event_aggregator : TreeAggregator
        Which norm is used when evaluating registered events on this leaf.
        Defaults to ``FULL_NORM``.
    norm_aggregator : TreeAggregator
        Aggregator to combine child values into a ``FULL_NORM``.
        Defaults to ``AVG_NORM``.
    """

    """Since this combines multiple nodes, it uses leaf_value and combine with
    aggregators, so additionally to ``forced_leaf`` properties it exposes:
    - norm_aggregator
    - _feedback_aggr
    - element_names.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        x_0: np.ndarray,
        timescale_0: np.ndarray,
        interaction_matrix: np.ndarray,
        forcing: Callable = lambda t: 0,
        # e.g. a y = mx+b linear transformation of forcing (°C) to precip.
        forcing_transform: Callable = lambda F: F,
        feedback: float = 0,
        norm_func: Optional[str | Callable] = None,
        deriv_norm_func: Optional[str | Callable] = None,
        feedback_norm: Optional[str | Callable] = None,
        event_aggregator: TreeAggregator = FULL_NORM,
        norm_aggregator: TreeAggregator = AVG_NORM,
    ):
        super().__init__(
            norm_func=norm_func,
            deriv_norm_func=deriv_norm_func,
            feedback=feedback,
            feedback_norm=feedback_norm,
            event_aggregator=event_aggregator,
        )
        self._par = {
            "a": a,
            "b": b,
            "c": c,
            "x_0": x_0,
            "timescale_0": timescale_0,
            "interact": interaction_matrix,
            "forcing_transform": forcing_transform,
        }
        self._forcing = forcing
        self.norm_aggregator = norm_aggregator
        self._tree_cache: dict = {}

        # manual override of feedback aggregation function,
        # such that feedback is only from the feedback_func, not from the
        # combining
        self._feedback_aggr: Callable = lambda node, x, _cache: 0

    def size(self) -> int:
        return len(self._par["a"])

    def f(self, x, t) -> list:
        cache = {}
        forcing = self._forcing(t) + self.aggregate(
            np.atleast_1d(x), TEMP_FEEDBACK, cache
        )
        return self.f_forced(x, t, forcing, 0.0, cache)

    def f_forced(
        self,
        x: float,
        t: float,
        forcing: float,
        interactions: float,
        _cache: dict,
    ) -> list:
        p = self._par
        # determine linear interactions, additive to other forcing and
        # interactions
        ia = p["interact"] @ x
        # y = mx+b linear transformation of forcing (°C) to precip.
        forc = p["forcing_transform"](forcing)
        F = ia + forc + interactions
        dx = x - p["x_0"]
        # starts at x_max, so ~ +1, therefore forcing F is negative
        return np.atleast_1d(
            (1.0 / p["timescale_0"])
            * (p["a"] * dx**3 + p["b"] * dx + p["c"] - F)
        )

    def fix_tree(self):
        self._element_names = ["vec_" + str(i) for i in range(self.size())]
        (
            x_min,
            x_max,
            f_tipToDegraded,
            f_tipToIntact,
            x_tipToDegraded,
            x_tipToIntact,
        ) = (np.zeros(self.size()) for _ in range(6))
        for i in range(self.size()):
            x_min[i], x_max[i] = sysUtils.min_max_cusp(
                self._par["a"][i],
                self._par["b"][i],
                self._par["c"][i],
                self._par["x_0"][i],
            )
            f_tipToDegraded[i], f_tipToIntact[i] = sysUtils.f_tip_cusp(
                self._par["a"][i], self._par["b"][i], self._par["c"][i]
            )
            x_tipToDegraded[i], x_tipToIntact[i] = sysUtils.x_tip_cusp(
                self._par["a"][i],
                self._par["b"][i],
                self._par["c"][i],
                self._par["x_0"][i],
            )
        self._tree_cache["x_min"] = x_min
        self._tree_cache["x_max"] = x_max
        self._tree_cache["f_tipToDegraded"] = f_tipToDegraded
        self._tree_cache["f_tipToIntact"] = f_tipToIntact
        self._tree_cache["x_tipToDegraded"] = x_tipToDegraded
        self._tree_cache["x_tipToIntact"] = x_tipToIntact

    def get_initial_state(self) -> np.ndarray:
        """Return the intact equilibrium at zero forcing (x_max).

        Requires ``fix_tree()`` to have been called first.
        """
        x_max = self._tree_cache.get("x_max")
        if x_max is None:
            raise ValueError(
                "No equilibrium found, or fix_tree() not yet called."
            )
        return x_max

    def _default_deriv_norm(self, node, dx, _cache=None) -> float:
        """Deriv norm: normalise by calibrated bistable width."""
        x_min = node._tree_cache.get("x_min")
        x_max = node._tree_cache.get("x_max")
        return dx / (x_min - x_max)

    def _default_norm(self, node, x, _cache=None) -> float:
        """State norm: 0 as intact, 1 as degraded at tipping forcing."""
        x_min = node._tree_cache.get("x_min")
        x_max = node._tree_cache.get("x_max")
        v = (x - x_max) / (x_min - x_max)
        return np.clip(v, 0.0, 1.0)

    def aggregate(self, x, aggregator: TreeAggregator, _cache: dict) -> Any:
        key = (type(aggregator), id(self))
        if key not in _cache:
            result = aggregator.leaf_value(self, x, _cache)
            _cache[key] = aggregator.combine(result, self, x, _cache)
            if "cache_miss" in _cache:
                _cache["cache_miss"] += 1

        elif "cache_hit" in _cache:
            _cache["cache_hit"] += 1
        return _cache[key]
