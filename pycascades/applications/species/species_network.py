import numpy as np
from pycascades.applications.species.lotka_volterra_leaf import (
    lotka_volterra_leaf,
)
from pycascades.core.system.aggregators import MAX_NORM
from pycascades.core.system.system import (
    forced_network,
)
from pycascades.core.system.coupling import (
    multiplicative_coupling,
    linear_coupling,
)
import numpy as np


def generate_cascade_foodweb(n, c=3.72, seed=None, return_order=False):
    """
    Generate a food web using the cascade model.

    Parameters
    ----------
    n : int
        Number of species.
    c : float, default=3.72
        Expected linkage parameter. Each allowed edge is included
        with probability p = c / n.
    seed : int or numpy.random.Generator, optional
        Random seed or existing RNG.
    return_order : bool, default=False
        If True, also return the trophic ordering.

    Returns
    -------
    A : (n, n) ndarray of int
        Adjacency matrix where
            A[i, j] = 1
        means species i consumes species j.

    order : ndarray, optional
        Permutation giving species ordered from lowest to highest
        trophic rank.
    """

    if isinstance(seed, np.random.Generator):
        rng = seed
    else:
        rng = np.random.default_rng(seed)

    # Random trophic ordering
    order = rng.permutation(n)

    # Rank of each species in the ordering
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)

    p = c / n
    p = min(max(p, 0.0), 1.0)

    A = np.zeros((n, n), dtype=np.int8)

    # Predator can only eat species below it in the ordering
    for predator in range(n):
        for prey in range(n):
            if rank[predator] > rank[prey]:
                if rng.random() < p:
                    A[predator, prey] = 1

    if return_order:
        return A, order

    return A


def get_species_network(
    species_names,
    species_matrix,
    dispersal_matrices,
    dispersal_rates,
    forcing_exposures,
    forcing=lambda t: 0,
    drop_species=None,
):
    """Get a Lotka-Volterra competition patch model.

    Args:
        species_names (list(str)): Names of species for evaluation
        species_matrix (nxn): Matrix of competition rates between species, with
        reproduction rates of species on the diagonal (without diffusion)
        dispersal_matrices (nxmxm): For each specie, a matrix of dispersal between
        cells of the grid. The diagonal must contain the negative sum of that row
        dispersal_rates (float): multiplicative specie factor of dispersal
        forcing_exposures (n): How sensitive a specie is to external forcing
        forcing (t -> float): Global external forcing on the system
        drop_species (bool, n): Extinct species can be dropped from the network for runtime optimization
    """
    if drop_species is not None:
        living_species = ~drop_species
        species_names = np.array(species_names)[living_species]
        species_matrix = species_matrix[living_species][:, living_species]
        dispersal_matrices = dispersal_matrices[living_species]
        dispersal_rates = dispersal_rates[living_species]
        forcing_exposures = forcing_exposures[living_species]

    n_species = len(species_names)
    n_patches = dispersal_matrices.shape[1]
    assert n_species > 1
    assert species_matrix.shape == (n_species, n_species)
    assert dispersal_matrices.shape == (n_species, n_patches, n_patches)
    assert dispersal_rates.shape == (n_species,)

    net = forced_network(forcing=forcing)
    if n_species == 0:
        net.fix_tree()
        return net
    for i, name in enumerate(species_names):
        species_net = forced_network(norm_aggregator=MAX_NORM)
        net.add_element(species_net, name)
        for patch_ind in range(n_patches):
            total_rate = species_matrix[i, i] - (
                dispersal_rates[i]
                * dispersal_matrices[i, patch_ind, patch_ind]
            )
            lv = lotka_volterra_leaf(total_rate, forcing_exposures[i])
            species_net.add_element(lv, name + "_p_" + str(patch_ind))
        for ind_from in range(n_patches):
            for ind_to in range(n_patches):
                if (
                    ind_from == ind_to
                    or abs(
                        dispersal_matrices[i, ind_from, ind_to]
                        * dispersal_rates[i]
                    )
                    < 1e-5
                ):
                    continue
                co = linear_coupling(
                    dispersal_matrices[i, ind_from, ind_to]
                    * dispersal_rates[i]
                )
                species_net.add_coupling(ind_from, ind_to, co)
    for spec_from in range(n_species):
        for spec_to in range(n_species):
            if (
                spec_from == spec_to
                or abs(species_matrix[spec_from, spec_to]) < 1e-5
            ):
                continue
            co = multiplicative_coupling(species_matrix[spec_from, spec_to])
            net.add_coupling(spec_from, spec_to, co)

    net.fix_tree()
    return net
