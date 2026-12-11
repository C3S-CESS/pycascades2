import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

import pycascades.applications.species.species_network as sn
import pycascades.utils.networks as netw
import pycascades.core.simulate.simulate as ev

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.size"] = 7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
default_figsize = (120 / 25.4, 80 / 25.4)


def plot_DiGraph(G, filename="./out/LV/graph.pdf"):
    fig, ax = plt.subplots(figsize=(6, 4))

    # Choose a layout
    pos = nx.spring_layout(G, 1)

    # Draw graph on the axis
    nx.draw(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color="lightblue",
        node_size=150,
        arrows=True,
        arrowsize=5,
    )

    plt.savefig(filename)


def plot_dispersal_weighted(
    arr,
    pos_arr,
    col_min=0,
    col_max=0,
    filename="./out/LV/weighted_graph.pdf",
    ax=None,
    legend=True,
    cmap=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    G = nx.from_numpy_array(arr, create_using=nx.DiGraph)

    G.remove_edges_from(nx.selfloop_edges(G))

    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])

    # Normalize for colorin
    if col_min == col_max and col_max == 0:
        norm = plt.Normalize(weights.min(), weights.max())
    else:
        norm = plt.Normalize(col_min, col_max)
    if cmap is None:
        edge_colors = plt.cm.viridis(norm(weights))
        cmap = "viridis"
    else:
        edge_colors = cmap(norm(weights))

    # Scale widths (adjust factors as desired)
    edge_widths = 0.5 + 2 * norm(weights)

    node_size = 80
    nx.draw_networkx_nodes(
        G,
        pos_arr,
        node_color="lightblue",
        node_size=node_size,
        ax=ax,
        edgecolors="black",
        linewidths=0.3,
    )

    nx.draw_networkx_labels(
        G,
        pos_arr,
        ax=ax,
        font_size=plt.rcParams["font.size"],
        horizontalalignment="center",
        verticalalignment="center",
    )

    nx.draw_networkx_edges(
        G,
        pos_arr,
        ax=ax,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=10,
        node_size=node_size,
        connectionstyle="arc3,rad=0.15",
    )
    if legend:
        plt.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            label="Edge weight",
        )

    plt.savefig(filename)


from collections import deque


def trophic_levels(G):
    # Basal species
    tops = [n for n in G.nodes if G.in_degree(n) == 0]

    level = {n: 0 for n in tops}
    q = deque(tops)

    while q:
        u = q.popleft()
        for v in G.successors(u):  # predator -> prey
            new_level = level[u] + 1
            if new_level > level.get(v, -1):
                level[v] = new_level
                q.append(v)

    return level


def plot_foodweb(
    A, order, filename="./out/LV/foodweb.pdf", ax=None, size_multi=1.0
):
    G = nx.from_numpy_array(A, create_using=nx.DiGraph)

    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))

    levels = trophic_levels(G)

    pos = {}
    for l in sorted(set(levels.values())):
        nodes = [n for n in G.nodes if levels[n] == l]

        xs = np.linspace(-1, 1, len(nodes)) + np.random.uniform(
            -0.1, 0.1, size=len(nodes)
        )
        for x, node in zip(xs, nodes):
            pos[node] = (x, l)

    colors = []
    for node in G.nodes:
        indeg = G.in_degree(node)  # number of predators
        outdeg = G.out_degree(node)  # number of prey

        if outdeg == 0:
            colors.append("#ff8f8f")  # basal/prey species
        elif indeg == 0:
            colors.append("#63ceff")  # top predator
        else:
            colors.append("#33cc33")  # intermediate predator
    save = False
    if ax is None:
        save = True
        fig, ax = plt.subplots(figsize=(120 / 25.4, 120 / 25.4))
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=colors,
        node_size=200 * size_multi,
        edgecolors="black",
        linewidths=1,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        ax=ax,
        font_size=plt.rcParams["font.size"],
        horizontalalignment="center",
        verticalalignment="center",
    )

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        node_size=200 * size_multi,
        arrowsize=8 * size_multi,
        width=size_multi,
    )
    # nx.draw_networkx(
    #     G,
    #     pos,
    #     node_color=colors,
    #     node_size=200,
    #     arrows=True,
    #     with_labels=True,
    #     edge_color="gray",
    #     arrowsize=12,
    # )
    ax.axis("off")
    if save:
        plt.savefig(filename)


def get_predator_prey(A):
    G = nx.from_numpy_array(A, create_using=nx.DiGraph)
    prey = []
    predator = []
    for node in G.nodes:
        indeg = G.in_degree(node)  # number of predators
        outdeg = G.out_degree(node)  # number of prey

        if outdeg == 0:
            prey.append(node)  # fully prey
        elif indeg == 0:
            predator.append(node)  # top predator
        else:
            predator.append(
                node
            )  # intermediate predator, might differentiate?
    return prey, predator


def generate_lattice_graph(
    n,
    m,
    orthogonal_strength=1.0,
    diagonal_strength=0.0,
    distance2_strength=0.0,
    periodic=False,
):
    """
    Generate a weighted 2D lattice graph.

    Parameters
    ----------
    n, m : int
        Lattice dimensions.

    orthogonal_strength : float
        Weight of nearest horizontal/vertical neighbors.

    diagonal_strength : float
        Weight of diagonal neighbors (sqrt(2) distance).

    distance2_strength : float
        Weight of nodes two steps away horizontally/vertically.

    periodic : bool
        If True, apply periodic boundary conditions.

    Returns
    -------
    G : nx.Graph
        Weighted lattice graph.
        Nodes are indexed as (i,j).
    """

    G = nx.Graph()

    # Add nodes
    for i in range(n):
        for j in range(m):
            G.add_node((i, j))

    directions = []

    # nearest neighbors
    if orthogonal_strength != 0:
        directions += [
            ((1, 0), orthogonal_strength),
            ((-1, 0), orthogonal_strength),
            ((0, 1), orthogonal_strength),
            ((0, -1), orthogonal_strength),
        ]

    # diagonals
    if diagonal_strength != 0:
        directions += [
            ((1, 1), diagonal_strength),
            ((1, -1), diagonal_strength),
            ((-1, 1), diagonal_strength),
            ((-1, -1), diagonal_strength),
        ]

    # distance-2 neighbors
    if distance2_strength != 0:
        directions += [
            ((2, 0), distance2_strength),
            ((-2, 0), distance2_strength),
            ((0, 2), distance2_strength),
            ((0, -2), distance2_strength),
        ]

    def wrap(x, size):
        return x % size

    for i in range(n):
        for j in range(m):
            for (di, dj), weight in directions:

                ni = i + di
                nj = j + dj

                if periodic:
                    ni = wrap(ni, n)
                    nj = wrap(nj, m)
                else:
                    if not (0 <= ni < n and 0 <= nj < m):
                        continue

                # avoid self-loops from small periodic lattices
                if (ni, nj) != (i, j):
                    G.add_edge((i, j), (ni, nj), weight=weight)

    return G


def plot_forcing(time_series, dt, filename: str, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=default_figsize)
    x = [t * dt for t in range(len(time_series))]
    ax.plot(x, time_series)
    plt.savefig(filename)


def plot_run(
    time: int,
    states,
    species_names,
    filename: str,
    ax=None,
    ylims=None,
    colors=None,
):
    save = True
    if ax is None:
        save = False
        fig, ax = plt.subplots(figsize=default_figsize)
    x = np.linspace(0, time + 1, states.shape[1])
    for i, name in enumerate(species_names):
        if colors is None:
            ax.plot(x, states[i], label=name)
        else:
            ax.plot(x, states[i], label=name, color=colors[i])
    # ax.legend()
    if ylims is not None:
        ax.set_ylim(ylims[0], ylims[1])
    if save:
        plt.savefig(filename)


def get_OU(rng, dt, steps, tau, sigma=lambda t: 0.1):
    multi = 1
    while dt / tau > 0.1:
        dt /= 2
        multi *= 2
        steps *= 2
    f = np.zeros(steps)
    for t in range(steps - 1):
        f[t + 1] = (
            f[t] - dt * f[t] / tau + sigma(dt * t) * np.sqrt(dt) * rng.normal()
        )
    return f[::multi]
