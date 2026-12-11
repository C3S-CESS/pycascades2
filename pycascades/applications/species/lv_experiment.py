import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

import pycascades.applications.species.species_network as sn
import pycascades.utils.networks as netw
import pycascades.core.simulate.simulate as ev
import pycascades.applications.species.lv_utils as lv

from mpi4py import MPI

import sys
import traceback

from pycascades.core.system.aggregators import (
    DepthNorm,
    NameAggregator,
    TEMP_FEEDBACK,
)

from pycascades.applications.earth_system.temperature_series import (
    temperature_series,
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
default_figsize = (120 / 25.4, 80 / 25.4)

"""Experiment run for the paper by Lohmann et al. 
run_from_stable contains the main simulation logic and documentation."""


def foodweb(n_species, rng, plot=False, ax=None, size_multi=1.0):
    while True:
        species_predation, order = sn.generate_cascade_foodweb(
            n_species, seed=rng, return_order=True
        )
        prey, predator = lv.get_predator_prey(species_predation)
        if len(prey) > n_species / 5:
            break
    if plot:
        lv.plot_foodweb(species_predation, order, ax=ax, size_multi=size_multi)
    return species_predation, lv.get_predator_prey(species_predation)


def get_dispersion_mat(
    n_patches_X,
    n_patches_Y,
    net_type="lattice",
    plot=False,
    get_G=False,
):
    if net_type == "lattice":
        G = lv.generate_lattice_graph(
            n_patches_X,
            n_patches_Y,
            orthogonal_strength=1,
            diagonal_strength=0,
            distance2_strength=0,
        )
    elif net_type == "small-world":
        G = netw.directed_watts_strogatz_graph(
            n_patches_X * n_patches_Y,
            min(n_patches_Y * n_patches_X, 2),
            0.5,
            [],
            [],
            return_G=True,
        )
    if plot:
        pos = {node: node for node in G.nodes}

        nx.draw(
            G, pos, node_size=30, width=[G[u][v]["weight"] for u, v in G.edges]
        )

        plt.axis("equal")
        plt.savefig("dispersion_" + str(net_type) + ".pdf")
    if get_G:
        return nx.to_numpy_array(G), G
    return nx.to_numpy_array(G)


def normalize_data(network, sol):
    valueAgg = DepthNorm(max_depth=1, leaves_only=True)
    nameAgg = NameAggregator(max_depth=1, leaves_only=True)
    names = network.aggregate(sol.y[:, -1], nameAgg, {})
    states = np.zeros((len(names), sol.y.shape[1]))
    fbs = np.zeros(sol.y.shape[1])
    for i in range(sol.y.shape[1]):
        states[:, i] = network.aggregate(sol.y[:, i], valueAgg, {})
        fbs[i] = network.aggregate(sol.y[:, i], TEMP_FEEDBACK, {})
    return names, states, fbs


def full_data(network, sol):
    nameAgg = NameAggregator(max_depth=20, leaves_only=True)
    names = network.aggregate(sol.y[:, -1], nameAgg, {})
    return names, sol.y


extinction_threshold = 1e-4


def run(rng, n_species, n_patches, net, init, time):
    sol = ev.simulate(
        net, init, [0, time], 1, atol=extinction_threshold / 10, rtol=1e-4
    )
    # sol = ev.integrate(net, init, [0, time], 1, atol=1e-6, rtol=1e-5)
    names, norm_states, feedbacks = normalize_data(net, sol)
    indiv_names, indiv_states = full_data(net, sol)
    extinct_no = np.sum(norm_states[:, -1] < extinction_threshold)
    extinct_frac = extinct_no / n_species
    return (
        names,
        norm_states,
        indiv_names,
        indiv_states,
        extinct_no,
        extinct_frac,
    )


def run_DOP853(rng, n_species, n_patches, net, init, time):
    from scipy.integrate import solve_ivp

    strategy = lambda func, t_span, init, opts: solve_ivp(
        lambda t, x: func(x, t),
        t_span,
        init,
        t_eval=np.arange(t_span[0], t_span[1], step=1),
        events=opts.get("events", None),
        method="DOP853",
        rtol=1e-5,
        atol=1e-6,
        max_step=0.05,
    )
    sol = ev.simulate(net, init, [0, time], 1, solver_strategy=strategy)
    print(sol)
    names, norm_states, feedbacks = normalize_data(net, sol)
    indiv_names, indiv_states = full_data(net, sol)
    extinct_no = np.sum(norm_states[:, -1] < extinction_threshold)
    extinct_frac = extinct_no / n_species
    return (
        names,
        norm_states,
        indiv_names,
        indiv_states,
        extinct_no,
        extinct_frac,
    )


def run_RK4_manual(rng, n_species, n_patches, net, init, time):
    dt = 0.1
    dt_inv = 10
    steps = int(time / dt)

    class solution(object):
        pass

    sol = solution()
    sol.y = np.zeros((len(init), time))
    x = init
    for k in range(steps - 1):
        k1 = net.f(x, k * dt)
        k2 = net.f(x + dt * k1 / 2, k * dt)
        k3 = net.f(x + dt * k2 / 2, k * dt)
        k4 = net.f(x + dt * k3, k * dt)

        x += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if max(abs(x)) > 1e5:
            print("Extremely large values in x: ", x)
        if k % dt_inv == 0:
            sol.y[:, int(k / dt_inv)] = x

    names, norm_states, feedbacks = normalize_data(net, sol)
    indiv_names, indiv_states = full_data(net, sol)
    extinct_no = np.sum(norm_states[:, -1] < extinction_threshold)
    extinct_frac = extinct_no / n_species
    return (
        names,
        norm_states,
        indiv_names,
        indiv_states,
        extinct_no,
        extinct_frac,
    )


def sample_species(
    rng,
    n_species,
    species_predation,
    prey,
    predator,
):
    species_names = [str(i) for i in range(n_species)]
    # how well does a piece of prey translate to predator reproduction,
    # see Vafaie et al section IV.A.
    predating_efficiency = 0.5
    # prey is negatively affected by predators
    species_mat = species_predation * rng.uniform(
        -0.1, 0, size=(n_species, n_species)
    )
    # predators are positively affected by prey
    species_mat = species_mat + (predating_efficiency * -1 * species_mat.T)

    # natural reproduction rate, positive for prey
    species_birth = np.ones((n_species)) * rng.uniform(
        0.1, 1, size=(n_species)
    )
    # negative for predators
    species_birth[predator] *= -1
    species_matrix = np.diag(species_birth) + species_mat

    # species sensitivity to forcing
    forcing_exposures = rng.uniform(0, 1, size=(n_species))

    # total dispersal rate per species, "affinity for dispersal"
    dispersal_rates = rng.uniform(0, 1, size=(n_species))

    return species_names, species_matrix, forcing_exposures, dispersal_rates


def sample_dispersal(
    rng,
    n_species,
    n_patches,
    dispersion_matrix,
    dist=None,
):
    if dist is None:
        # dispersion affects 0-10% of population per timestep
        dispersion_matr = dispersion_matrix * rng.uniform(
            0, 0.1, size=dispersion_matrix.shape
        )
    else:
        dispersion_matr = dispersion_matrix * dist(
            size=dispersion_matrix.shape
        )
    dispersal_matrices = np.zeros((n_species, n_patches, n_patches))
    for i in range(n_species):
        # each species gets a +- 10% randomization in the dispersion matrix
        dispersal_matrices[i] = dispersion_matr * rng.uniform(
            0.9, 1.1, size=dispersion_matr.shape
        )
        # each spot is left by as many invidiuals as are added to the outgoing
        diagonal = np.diag(-np.sum(dispersal_matrices[i], axis=1))
        dispersal_matrices[i] += diagonal

    return dispersal_matrices


def sample_net(
    dispersal_matrices,
    species_info,
    plot=False,
    forcing=lambda t: 0,
    drop_species=None,
):
    species_names, species_matrix, forcing_exposures, dispersal_rates = (
        species_info
    )
    net = sn.get_species_network(
        species_names,
        species_matrix,
        dispersal_matrices,
        dispersal_rates,
        forcing_exposures,
        forcing=forcing,
        drop_species=drop_species,
    )
    if plot:
        G = netw.to_nxgraph(net)
        lv.plot_DiGraph(G)
    return net


def run_from_stable(
    rng,
    n_species,
    n_patches_X,
    n_patches_Y,
    species_info,
    dispersal_matrices=None,
    network_type="lattice",
    plot=False,
    return_full_dat=False,
    run_override=None,
):
    """
    Main simulation function.
    Simulate a spatial species network to an initial equilibrium, followed by
    a stochastic environmental disturbance, and measure species extinctions.

    The network is first simulated for 100 time units to establish an equilibrium.
    Species below the extinction threshold are removed before the surviving
    network is subjected to stochastic environmental forcing for 500 time units.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator used for sampling initial conditions, dispersal,
        and environmental forcing.
    n_species : int
        Number of species in the network. Must be positive.
    n_patches_X : int
        Number of spatial patches along the x-axis. Must be positive.
    n_patches_Y : int
        Number of spatial patches along the y-axis. Must be positive.
    species_info : tuple[list[str], numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Species information as returned by `sample_species`: species names,
        interaction matrix, forcing exposures, and dispersal rates.
    dispersal_matrices : numpy.ndarray or None, optional
        Dispersal matrices of shape (n_species, n_patches, n_patches).
        If None, they are generated based on `network_type`.
    network_type : str, optional
        Spatial network topology used to generate dispersal matrices.
        Supported values are "lattice" and "small-world". Defaults to "lattice".
    plot : bool, optional
        If True, save plots of the equilibrium, disturbance, and forcing.
        Defaults to False.
    return_full_dat : bool, optional
        If True, return simulation data instead of extinction counts.
        Defaults to False.
    run_override : Callable or None, optional
        Alternative simulation function accepting
        `(rng, n_species, n_patches, net, init, time)` and returning
        `(names, norm_states, indiv_names, indiv_states, extinct_no, extinct_frac)`.
        If None, the default `run` function is used.

    Returns
    -------
    tuple
        If `return_full_dat` is False:
            `(extinct_no, extinct_total)`, the number of species extinct at
            equilibrium and the total number extinct after the disturbance.
        If `return_full_dat` is True:
            `(names, norm_states, norm_states_new, time_series, equilib_time,
            continue_time, dt, living_spec)`, containing species names, normalized
            abundance trajectories before and after disturbance, the forcing
            time series, simulation durations, forcing time step, and a boolean
            mask identifying species that survived equilibration.

        Returns `(numpy.nan, numpy.nan)` if either simulation phase fails.

    Notes
    -----
    Species with every single-spot abundance below `extinction_threshold` (1e-4)
    are considered extinct and cannot recover during the disturbance simulation.
    If `dispersal_matrices` is provided, `network_type` is ignored.
    """
    if run_override is not None:
        run_local = run_override
    else:
        run_local = run

    forcing = temperature_series(lambda t: 0)

    n_patches = n_patches_X * n_patches_Y
    if dispersal_matrices is None:
        dispersion_matrix = get_dispersion_mat(
            n_patches_X, n_patches_Y, net_type=network_type
        )
        dispersal_matrices = sample_dispersal(
            rng, n_species, n_patches, dispersion_matrix
        )
    net = sample_net(
        dispersal_matrices=dispersal_matrices,
        species_info=species_info,
        forcing=forcing,
    )
    init = rng.uniform(1, 10, size=n_species * n_patches)
    equilib_time = 100
    try:
        (
            names,
            norm_states,
            indiv_names,
            indiv_states,
            extinct_no,
            extinct_frac,
        ) = run_local(rng, n_species, n_patches, net, init, equilib_time)
    except Exception:
        print(
            "Error in network: "
            + str(net)
            + str(net._elements)
            + str(net._elements[0]._elements),
            file=sys.stderr,
        )
        traceback.print_exc()
        return np.nan, np.nan
    print("Eq. run done")
    init = indiv_states[:, -1]
    # extinct species remain extinct.
    living_spec = norm_states[:, -1] >= extinction_threshold
    for specie in range(n_species):
        if norm_states[specie, -1] < extinction_threshold:
            init[n_patches * specie : n_patches * (specie + 1)] = np.nan
    net = sample_net(
        dispersal_matrices=dispersal_matrices,
        species_info=species_info,
        forcing=forcing,
        drop_species=~living_spec,
    )
    init = init[~np.isnan(init)]
    # introduce noise
    sigma = lambda t: 0.1
    dt = 0.1
    continue_time = 500
    # buffer of 10 time units to prevent any jumping beyond integration end
    # of solve_ivp
    time_series = lv.get_OU(rng, dt, int((continue_time + 10) / dt), 10, sigma)
    forcing.update(
        lambda t: (
            time_series[int(t / dt)]
            if t / dt < len(time_series)
            else time_series[-1]
        )
    )
    try:
        (
            _,
            norm_states_new,
            _,
            indiv_states_new,
            extinct_no_new,
            extinct_frac_new,
        ) = run_local(rng, n_species, n_patches, net, init, continue_time)
    except Exception:
        print(
            "Error in network: "
            + str(net)
            + str(net._elements)
            + str(net._elements[0]._elements),
            file=sys.stderr,
        )
        traceback.print_exc()
        return np.nan, np.nan
    print("Disturbance run done")
    if plot:
        lv.plot_run(equilib_time, norm_states, names, "./out/LV/equil.pdf")
        lv.plot_run(
            continue_time,
            norm_states_new[living_spec],
            np.array(names)[living_spec],
            "./out/LV/continue.pdf",
        )
        lv.plot_forcing(time_series, dt, "./out/LV/forcing.pdf")
    if return_full_dat:
        return (
            names,
            norm_states,
            norm_states_new,
            time_series,
            equilib_time,
            continue_time,
            dt,
            living_spec,
        )
    print(norm_states_new[:, -1])
    return extinct_no, extinct_no_new + extinct_no


spatial_sizes = [1, 2, 3, 4, 5]


def spatial_size_experiments():
    n_species = 30
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    random_runs = 100
    network_types = ["lattice", "small-world"]
    spatials = len(spatial_sizes)
    networks = len(network_types)
    results = {
        "extinction_eq": np.full((networks, spatials, random_runs), np.nan),
        "extinction_disturb": np.full(
            (networks, spatials, random_runs), np.nan
        ),
    }
    random_arr = np.arange(random_runs)
    tasks = [
        (random, spatial, network_type)
        for random in random_arr
        for spatial in range(spatials)
        for network_type in range(networks)
    ]
    my_samples = tasks[rank::size]
    for random, s, net_ind in my_samples:
        spatial_size = spatial_sizes[s]
        network_type = network_types[net_ind]
        rng = np.random.default_rng(seed=42 + random)
        # with a fixed food web, run the experiment at different spatial sizes
        species_predation, (prey, predator) = foodweb(n_species, rng)
        species_info = sample_species(
            rng,
            n_species,
            species_predation=species_predation,
            prey=prey,
            predator=predator,
        )

        n_patches_X = spatial_size
        n_patches_Y = spatial_size
        ext, ext_new = run_from_stable(
            rng,
            n_species,
            n_patches_X,
            n_patches_Y,
            species_info=species_info,
            network_type=network_type,
            plot=False,
            run_override=run_RK4_manual,
        )
        print(
            f"Rank {rank}: finished random run {random}, size {spatial_size}, net {network_type}",
            flush=True,
        )
        results["extinction_eq"][net_ind, s, random] = ext
        results["extinction_disturb"][net_ind, s, random] = ext_new
    # MPI serialization
    all_results = comm.gather(results, root=0)
    if rank == 0:
        final_results = {
            "extinction_eq": np.full(
                (networks, spatials, random_runs), np.nan
            ),
            "extinction_disturb": np.full(
                (networks, spatials, random_runs), np.nan
            ),
        }

        for res in all_results:
            for key in final_results:
                mask = ~np.isnan(res[key])
                final_results[key][mask] = res[key][mask]

        np.savez("./out/LV/exp.npz", **final_results)


heterogeneities = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
network_types = ["lattice", "small-world"]


def spatial_heterogeneity_experiments():
    n_species = 30
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    rng = np.random.default_rng(seed=42 + rank)
    random_runs = 100
    het_len = len(heterogeneities)
    networks = len(network_types)
    n_patches_X = 3
    n_patches_Y = 3
    n_patches = n_patches_X * n_patches_Y
    results = {
        "extinction_eq": np.full((networks, het_len, random_runs), np.nan),
        "extinction_disturb": np.full(
            (networks, het_len, random_runs), np.nan
        ),
    }
    random_arr = np.arange(random_runs)
    tasks = [
        (random, het, network_type)
        for random in random_arr
        for het in range(het_len)
        for network_type in range(networks)
    ]
    my_samples = tasks[rank::size]
    for random, het_ind, net_ind in my_samples:
        heterogen = heterogeneities[het_ind]
        network_type = network_types[net_ind]
        rng = np.random.default_rng(seed=42 + random)
        # with a fixed food web, run the experiment at different spatial sizes
        species_predation, (prey, predator) = foodweb(n_species, rng)
        species_info = sample_species(
            rng,
            n_species,
            species_predation=species_predation,
            prey=prey,
            predator=predator,
        )
        dispersion_matrix = get_dispersion_mat(
            n_patches_X, n_patches_Y, net_type=network_type
        )

        gen = lambda size: np.minimum(
            np.maximum(0, rng.normal(0.1, heterogen, size=size)), 0.5
        )
        dispersal_matrices = sample_dispersal(
            rng,
            n_species,
            n_patches,
            dispersion_matrix,
            dist=gen,
        )
        ext, ext_new = run_from_stable(
            rng,
            n_species,
            n_patches_X,
            n_patches_Y,
            species_info=species_info,
            dispersal_matrices=dispersal_matrices,
            plot=False,
            run_override=run_RK4_manual,
        )
        print(
            f"Rank {rank}: finished random run {random}, heterogen. {heterogen}, net {network_type}",
            flush=True,
        )
        results["extinction_eq"][net_ind, het_ind, random] = ext
        results["extinction_disturb"][net_ind, het_ind, random] = ext_new
    # MPI serialization
    all_results = comm.gather(results, root=0)
    if rank == 0:
        final_results = {
            "extinction_eq": np.full((networks, het_len, random_runs), np.nan),
            "extinction_disturb": np.full(
                (networks, het_len, random_runs), np.nan
            ),
        }

        for res in all_results:
            for key in final_results:
                mask = ~np.isnan(res[key])
                final_results[key][mask] = res[key][mask]

        np.savez("./out/LV/exp_het.npz", **final_results)


x_axis_name_lookup = {
    "spatial": "Grid side length",
    "heterogen": "Dispersal heterogeneity (σ)",
}

variable_lookup = {
    "spatial": spatial_sizes,
    "heterogen": heterogeneities,
}

exp_name_lookup = {
    "spatial": "size_",
    "heterogen": "heterogeneity_",
}


def eval_experiments():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import pandas as pd
    from scipy.stats import norm

    in_files = ["./out/LV/exp.npz", "./out/LV/exp_het.npz"]
    path = "./out/LV/"
    out_files = [
        "extinction_stats.pdf",
        "extinction_stats_het.pdf",
    ]
    for in_file, out_file, variable in zip(
        in_files,
        out_files,
        ["spatial", "heterogen"],
    ):
        strengths = variable_lookup[variable]
        x_axis_name = x_axis_name_lookup[variable]
        results = np.load(in_file)
        ext_eq = results["extinction_eq"]
        ext_dist = results["extinction_disturb"]

        if np.sum(np.isnan(ext_eq)) > 0 or np.sum(np.isnan(ext_dist)) > 0:
            print("Encountered NaN in experiment results")
        for i in range(ext_eq.shape[0]):
            net_type = network_types[i]
            ext_eq_net = ext_eq[i]
            ext_dist_net = ext_dist[i]
            ext_diff = ext_dist_net - ext_eq_net
            n_species = 30
            ext_frac = ext_diff / (n_species - ext_eq_net)

            df = pd.DataFrame()
            df["entered"] = (n_species - ext_eq_net).flatten()
            df["died"] = (ext_diff).flatten()
            df["prop"] = df["died"] / df["entered"]
            df["matrix_id"] = np.array(
                [
                    np.arange(ext_frac.shape[1])
                    for i in range(ext_frac.shape[0])
                ]
            ).flatten()
            df["strength"] = np.array(
                [strengths for i in np.arange(ext_frac.shape[1])]
            ).T.flatten()

            result = smf.glm(
                "prop ~ strength",
                data=df,
                family=sm.families.Binomial(),
                var_weights=df["entered"],
            ).fit(cov_type="cluster", cov_kwds={"groups": df["matrix_id"]})

            beta = result.params["strength"]
            p = result.pvalues["strength"]
            ci99 = result.conf_int(alpha=0.01).loc["strength"]
            print(out_file, net_type)

            print(f"Coefficient: {beta:.4f}")
            print(f"99% CI: [{ci99[0]:.4f}, {ci99[1]:.4f}]")
            print(f"Two-sided p-value: {p:.4g}")
            if beta < 0 and p < 0.01:
                print("The effect is significantly negative at the 1% level.")
            else:
                print("No significant negative effect at the 1% level.")

            x = strengths
            pred_df = pd.DataFrame({"strength": x, "matrix_id": 0})
            predict = np.array(result.predict(pred_df))

            x_pos = np.arange(ext_frac.shape[0]) + 1

            # ---- figure: 1 row, 2 columns ----
            fig, axes = plt.subplots(1, 2, figsize=default_figsize)

            # ===== RIGHT PANEL: ext_frac boxplot + inset showing the two lines =====
            ax = axes[1]
            bp = ax.boxplot(ext_frac.T, patch_artist=True)
            ax.set_ylabel("Extinction likelihood\n under disturbance")
            ax.set_xlabel(x_axis_name)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(label) for label in strengths])

            obs_avg = np.average(ext_frac, axis=1)

            ax.plot(
                x_pos,
                obs_avg,
                color="red",
                linewidth=2,
                alpha=0.7,
                zorder=3,
            )
            ax.plot(
                x_pos,
                predict,
                color="green",
                linewidth=2,
                alpha=0.7,
                linestyle="--",
                zorder=3,
            )

            # inset axes placed above the parent axes (y0 > 1)
            ax_inset = ax.inset_axes([0.1, 1.05, 0.8, 0.3])
            ax_inset.plot(
                x_pos,
                obs_avg,
                color="red",
                marker="o",
                markersize=2,
                linewidth=1,
                zorder=3,
                label="Obs. Avg.",
            )
            ax_inset.plot(
                x_pos,
                predict,
                color="green",
                marker="s",
                markersize=2,
                linewidth=1,
                linestyle="--",
                zorder=4,
                label="Binomial fit",
            )
            ax_inset.fill_between(
                x_pos, obs_avg, predict, color="gray", alpha=0.15
            )

            y_all = np.concatenate([obs_avg, predict])
            pad = 0.1 * (y_all.max() - y_all.min() + 1e-9)
            ax_inset.set_ylim(y_all.min() - pad, y_all.max() + pad)
            ax_inset.set_xlim(ax.get_xlim())  # match x-range with main plot
            ax_inset.set_xticks(x_pos)
            ax_inset.set_xticklabels([])  # avoid duplicate x labels
            ax_inset.tick_params(axis="y")
            ax_inset.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=2,
                frameon=False,
            )
            # optional: draw a box + connector lines showing what region
            # of the main axes the inset corresponds to
            ax.indicate_inset_zoom(ax_inset, edgecolor="gray", alpha=0.5)

            # ===== LEFT PANEL: ext_eq_net and ext_dist_net side-by-side =====
            ax = axes[0]
            width = 0.35
            pos_eq = x_pos - width / 2
            pos_dist = x_pos + width / 2

            bp_eq = ax.boxplot(
                ext_eq_net.T,
                positions=pos_eq,
                widths=width,
                patch_artist=True,
            )
            bp_dist = ax.boxplot(
                ext_dist_net.T,
                positions=pos_dist,
                widths=width,
                patch_artist=True,
            )

            for box in bp_eq["boxes"]:
                box.set_facecolor("steelblue")
                box.set_alpha(0.7)
            for box in bp_dist["boxes"]:
                box.set_facecolor("darkorange")
                box.set_alpha(0.7)

            ax.plot(
                pos_eq,
                np.average(ext_eq_net, axis=1),
                color="steelblue",
                zorder=3,
                alpha=0.9,
            )
            ax.plot(
                pos_dist,
                np.average(ext_dist_net, axis=1),
                color="darkorange",
                zorder=3,
                alpha=0.9,
            )

            ymin = np.min(ext_eq_net) - 0.5
            ymax = np.max(ext_dist_net) + 0.5
            ax.set_ylim(ymin, ymax)
            ax.set_ylabel("Extinctions")
            ax.set_xlabel(x_axis_name)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(label) for label in strengths])

            # legend via proxy patches since boxplot doesn't auto-label
            from matplotlib.patches import Patch

            ax.legend(
                handles=[
                    Patch(
                        facecolor="steelblue",
                        alpha=0.7,
                        label="Equilibrium",
                    ),
                    Patch(
                        facecolor="darkorange",
                        alpha=0.7,
                        label="Total (disturbed)",
                    ),
                ],
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=2,
                frameon=False,
            )

            def panel_label(
                fig, ax, label, x_offset=0.06, y_offset=-0.02, **kwargs
            ):
                bbox = ax.get_position()
                fig.text(
                    bbox.x0 - x_offset,
                    bbox.y1 - y_offset,
                    "(" + label + ")",
                    fontsize=plt.rcParams["font.size"],
                    ha="left",
                    va="top",
                    **kwargs,
                )

            for ax, lab, offsets in zip(
                [axes[0], ax_inset, axes[1]],
                "abc",
                [
                    (0.08, 0.1),
                    (0.2, 0.035),
                    (0.15, 0.0),
                ],
            ):
                panel_label(
                    fig,
                    ax,
                    lab,
                    y_offset=offsets[0],
                    x_offset=offsets[1],
                )

            plt.subplots_adjust(
                top=0.72,
                wspace=0.4,
                right=0.99,
                left=0.1,
                bottom=0.13,
            )
            plt.savefig(
                path + exp_name_lookup[variable] + network_types[i] + ".pdf"
            )
            print(
                "Saved to",
                path + exp_name_lookup[variable] + network_types[i] + ".pdf",
            )


def performance_test():
    n_species = 20
    rng = np.random.default_rng(seed=42)
    random_runs = 1
    n_patches_X = 1
    n_patches_Y = 1
    n_patches = n_patches_X * n_patches_Y
    # with a fixed food web, run the experiment at different spatial sizes
    species_predation, (prey, predator) = foodweb(n_species, rng)
    species_info = sample_species(
        rng,
        n_species,
        species_predation=species_predation,
        prey=prey,
        predator=predator,
    )
    dispersion_matrix = get_dispersion_mat(n_patches_X, n_patches_Y)

    gen = lambda size: np.minimum(
        np.maximum(0, rng.normal(0.1, 0.1, size=size)), 0.5
    )
    dispersal_matrices = sample_dispersal(
        rng,
        n_species,
        n_patches,
        dispersion_matrix,
        dist=gen,
    )
    import time

    start_time = time.process_time_ns()
    ext, ext_new = run_from_stable(
        rng,
        n_species,
        n_patches_X,
        n_patches_Y,
        species_info=species_info,
        dispersal_matrices=dispersal_matrices,
        plot=False,
        run_override=run_RK4_manual,
    )
    end_time = time.process_time_ns()
    print("RK4_manual", end_time - start_time)
    print(ext, ext_new)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise Exception("Requires argument: run, run_heterogen, eval or perf")
    if sys.argv[1] == "run":
        spatial_size_experiments()
    elif sys.argv[1] == "run_heterogen":
        spatial_heterogeneity_experiments()
    elif sys.argv[1] == "eval":
        eval_experiments()
    elif sys.argv[1] == "perf":
        performance_test()
    else:
        raise Exception("Requires argument: run, run_heterogen, eval or perf")
