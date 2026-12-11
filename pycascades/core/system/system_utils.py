import numpy as np
from collections import deque


def topological_order_from_matrix(C: np.ndarray, tol: float = 0.0):
    """
    Create a topological order from a dependency matrix C, where C[i,j] != 0
    indicates x_i' depends on x_j'.
    Returns a permutation list `order` such that dependencies go from earlier
    entries to later entries, or returns None if graph has cycles.
    """
    n = C.shape[0]
    # Build adjacency list and in-degree counts
    adj = [[] for _ in range(n)]
    indeg = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if abs(C[i, j]) > tol:
                # edge j -> i  (j is prerequisite for i)
                adj[j].append(i)
                indeg[i] += 1

    # Kahn's algorithm
    q = deque([i for i in range(n) if indeg[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) != n:
        return None  # cycle detected
    return order


def _real_roots(coeffs: list) -> list:
    """Return sorted real roots of a polynomial with given coefficients."""
    roots = np.roots(coeffs)
    return sorted(r.real for r in roots if np.isclose(r.imag, 0, atol=1e-8))


def x_tip_cusp(
    a: float, b: float, c: float, x_0: float
) -> tuple[float, float]:
    """State values at which the system tips.

    Returns
    -------
    x_tip_to_degraded : float
        x at which forward tipping (intact -> degraded) occurs.
    x_tip_to_intact : float
        x at which recovery (degraded -> intact) occurs.
    """
    roots = _real_roots([3 * a, 0, b])
    if len(roots) != 2:
        raise ValueError(
            "System does not admit two tipping points — check a, b."
        )
    return roots[1] + x_0, roots[0] + x_0


def f_tip_cusp(a: float, b: float, c: float) -> tuple[float, float]:
    """External forcing values required to tip the system.

    Returns
    -------
    f_tip_to_degraded : float
        Forcing at which forward tipping (intact -> degraded) occurs.
    f_tip_to_intact : float
        Forcing at which recovery (degraded -> intact) occurs.
    """
    roots = _real_roots([3 * a, 0, b])
    if len(roots) != 2:
        raise ValueError(
            "System does not admit two tipping points — check a, b."
        )
    x_fwd, x_bwd = roots[1], roots[0]
    return (a * x_fwd**3 + b * x_fwd + c), (a * x_bwd**3 + b * x_bwd + c)


def min_max_cusp(
    a: float, b: float, c: float, x_0: float
) -> tuple[float, float]:
    """Physical state range of the cusp element.

    The intact state (x_max) is the highest stable equilibrium at zero
    forcing. The degraded state (x_min) is the lowest stable equilibrium
    at the forward tipping forcing — the state the system lands in
    immediately after tipping.

    Returns
    -------
    x_min : float  — fully degraded state (at tipping forcing)
    x_max : float  — fully intact state (at zero forcing)
    """
    # intact state: highest root of f(x) = 0 (zero forcing)
    roots = _real_roots([a, 0, b, c])
    x_max = roots[-1]

    # forward tipping forcing
    f_fwd, _ = f_tip_cusp(a, b, c)

    # degraded state: lowest root of f(x) + f_fwd = 0
    roots = _real_roots([a, 0, b, c - f_fwd])
    x_min = roots[0]

    return x_min + x_0, x_max + x_0
