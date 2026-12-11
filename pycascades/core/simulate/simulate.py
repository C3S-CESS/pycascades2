from scipy.integrate import solve_ivp
import numpy as np


def _simulate(
    network,
    initial_state,
    t_eval,
    t_span,
    solver_strategy=None,
    **solver_options,
):
    """Integrate a network over a specified time interval.

    This is the internal simulation routine used by the public simulation
    methods. It supports either SciPy's LSODA solver or a user-provided
    solver strategy.

    Parameters
    ----------
    network : system | forced_system
        Network defining the system dynamics through its ``f`` method.
    initial_state : array_like
        Initial state of the network.
    t_eval : array_like
        Times at which the solution is evaluated. Must be strictly
        increasing and lie within ``t_span``.
    t_span : pair of float
        Start and end times of the integration interval.
    solver_strategy : callable, optional
        Custom integration strategy. If provided, it is called with
        ``network.f``, ``t_eval``, ``t_span``, ``initial_state``, and
        ``solver_options``. If None, SciPy's LSODA solver is used.
    **solver_options
        Additional options passed to the numerical solver or custom
        solver strategy.

    Returns
    -------
    OdeResult
        Numerical solution containing the evaluation times and
        corresponding system states.
    """
    if t_span[0] >= t_span[1]:
        raise ValueError("t_span start must be strictly smaller than end")

    if len(t_eval) == 0:
        raise ValueError("t_eval must contain at least one time point")

    if np.any(np.diff(t_eval) <= 0):
        raise ValueError("t_eval must be strictly increasing")

    if t_eval[0] < t_span[0] or t_eval[-1] > t_span[1]:
        raise ValueError("t_eval must lie within t_span")

    if solver_strategy:
        sol = solver_strategy(
            network.f,
            t_eval,
            t_span,
            initial_state,
            solver_options,
        )
    else:
        sol = solve_ivp(
            lambda t, x: network.f(x, t),
            t_span,
            initial_state,
            t_eval=t_eval,
            method="LSODA",
            **{k: v for k, v in solver_options.items() if k != "strategy"},
        )
    return sol


def simulate(
    network, initial_state, t_span, dt, solver_strategy=None, **solver_options
):
    """Simulate a network over a time interval.

    The solution is evaluated at regularly spaced time points determined
    by the time step ``dt``.

    Parameters
    ----------
    network : system | forced_system
        Network defining the system dynamics.
    initial_state : array_like
        Initial state of the network at t_span[0].
    t_span : pair of float
        Start and end times of the simulation.
    dt : float
        Time step between consecutive output points.
    solver_strategy : callable, optional
        Custom integration strategy. If provided, it is called with
        ``network.f``, ``t_eval``, ``t_span``, ``initial_state``, and
        ``solver_options``. If None, SciPy's LSODA solver is used.
    **solver_options
        Additional options passed to the numerical solver or custom
        solver strategy.

    Returns
    -------
    OdeResult or object
        Numerical solution containing the evaluation times and
        corresponding system states.
    """
    t_eval = np.arange(
        t_span[0],
        t_span[1] + dt,
        dt,
    )
    t_eval = t_eval[t_eval <= t_span[1]]
    return _simulate(
        network,
        initial_state,
        t_eval,
        t_span,
        solver_strategy,
        **solver_options,
    )


def simulate_at(
    network, initial_state, t_eval, solver_strategy=None, **solver_options
):
    """Simulate a tipping network at specified evaluation times.

    Unlike ``simulate``, which generates regularly spaced output times,
    this function allows the user to specify the exact times at which
    the solution should be returned. In turn, integration always starts at t=0
    with initial_state.

    Parameters
    ----------
    network : system | forced_system
        Network defining the system dynamics.
    initial_state : array_like
        Initial state of the network at t = 0.
    t_eval : array_like
        Explicitly specified, strictly increasing evaluation times.
        The integration starts at time zero and ends at the last
        evaluation time.
    solver_strategy : callable, optional
        Custom integration strategy. If provided, it is called with
        ``network.f``, ``t_eval``, ``t_span``, ``initial_state``, and
        ``solver_options``. If None, SciPy's LSODA solver is used.
    **solver_options
        Additional options passed to the numerical solver or custom
        solver strategy.

    Returns
    -------
    OdeResult or object
        Numerical solution containing the evaluation times and
        corresponding system states.
    """
    t_span = [0, t_eval[-1]]
    return _simulate(
        network,
        initial_state,
        t_eval,
        t_span,
        solver_strategy,
        **solver_options,
    )


def simulate_with_interventions(
    network, initial_state, t_span, dt, interventions=(), **solver_options
):
    """Simulate a tipping network while applying interventions.

    The network is simulated over the specified time interval. At each
    intervention time, the current system state is passed to the
    corresponding intervention function. The modified state is then
    used as the initial condition for the subsequent integration segment.

    The returned solution contains states evaluated on a globally
    equidistant time grid (following ``t_span`` and ``dt``).
    Intervention times that do not coincide with grid points are used
    internally but are not included in the returned evaluation times.

    Parameters
    ----------
    network : system | forced_system
        Network defining the system dynamics.
    initial_state : array_like
        Initial state of the network.
    t_span : pair of float
        Start and end times of the simulation.
    dt : float
        Time step defining the global output grid.
    interventions : sequence of tuple, optional
        Sequence of interventions specified as ``(time, action)`` pairs, where
        ``time`` is the intervention time and ``action`` is a function that
        takes the current state and returns the modified state. For example:
        ``[(10, lambda x: x * 0.5), (20, lambda x: x + 1)]``. Multiple
        interventions may happen at the same time step, in the order provided
        by the user.
    **solver_options
        Additional options passed to the numerical solver or custom
        solver strategy.

    Returns
    -------
    OdeResult or object
        Combined numerical solution containing the globally equidistant
        evaluation times and corresponding system states.
    """
    t_start, t_end = t_span
    interventions = sorted(interventions, key=lambda x: x[0])

    # Check intervention times
    for t, _ in interventions:
        if not t_start <= t <= t_end:
            raise ValueError(f"Intervention time {t} outside t_span")

    ts = []
    ys = []

    y = np.asarray(initial_state, dtype=float)

    current_time = t_start

    grid = np.arange(t_start, t_end + dt, dt)
    grid = grid[grid <= t_end]

    for t_event, action in interventions + [(t_end, lambda y: y)]:
        if current_time == t_event:
            y = action(y.copy())
            continue

        segment_times = np.unique(
            np.append(
                grid[(grid >= current_time) & (grid < t_event)],
                t_event,
            )
        )

        sol = _simulate(
            network,
            y,
            segment_times,
            (current_time, t_event),
            **solver_options,
        )

        # Keep only global-grid points
        mask = np.isin(sol.t, grid)
        ts.extend(sol.t[mask])
        ys.append(sol.y[:, mask])

        # State at the actual event time
        y = action(sol.y[:, -1].copy())
        current_time = t_event

    result = sol
    result.t = np.asarray(ts)
    result.y = np.concatenate(ys, axis=1)

    return result


def make_equilibrium_event(network, tol):
    def event(t, x):
        return np.max(np.abs(network.f(x, t))) - tol

    event.terminal = True
    event.direction = -1
    return event


def is_equilibrium(f, t, x, tol):
    """Check if the system is in an equilibrium state, e.g. if the
    absolute value of all elements of f (f is dxdt) is less than tolerance.
    If True the state can be considered as close to a fixed point"""
    dxdt = f(x, t)
    n = len(dxdt)
    fix = np.less(np.abs(dxdt), tol * np.ones(n))

    if fix.all():
        return True
    else:
        return False


def is_stable(jacobian, t, x):
    """Check stability of current system state by calculating the
    eigenvalues of the jacobian (all eigenvalues < 0 => stable)."""
    jac_values = jacobian(x, t)
    n = len(jac_values)
    val, vec = np.linalg.eig(jac_values)
    stable = np.less(val, np.zeros(n))

    if stable.all():
        return True
    else:
        return False
