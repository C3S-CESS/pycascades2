from typing import Callable

import numpy as np
import pycascades.applications.earth_system.tipem_data as tip_dat
from pycascades.applications.earth_system.linear_permanent_elem import (
    linear_permanent_elem,
)
from pycascades.core.system.system import (
    forced_network,
    forced_double_fold,
    linear_elem,
    forced_system,
)
from pycascades.core.system.aggregators import (
    WeightedNorm,
)
from pycascades.core.system.coupling import (
    norm_derivative_coupling_elementwise,
    norm_coupling,
)
from pycascades.core.system.system_utils import _real_roots, f_tip_cusp


# Parameter Space Transformation Functions
def grisT_from_GMT(gmt):
    """get the Greenland regional temperature from the global mean temperature, factor 1.19 following Bochow et al.\n
    The fixed addition of 0.5° global warming from the corresponding paper was added to the parameter c of the
    corresponding tipping elements to start correctly at preindustrial warming level
    """
    return 1.19 * gmt


def GMT_from_grisT(grisT):
    return grisT / 1.19


def freshwaterForcing_from_GMT(gmt):
    return gmt / 9.17


def GMT_from_freshwaterForcing(fr):
    return fr * 9.17


deforest_historic = tip_dat.deforestation_historic


# passing a lot of values as default to make sure they are fixed
# regardless of the context at time of calling the function
def amazon_deforest(
    deforest_final,
    time_final,
    simulation_start_year,
    deforest_historic=deforest_historic,
):
    deforest_start = 1950
    deforest_data_end = 2023
    delta_start = deforest_start - simulation_start_year
    delta_today = deforest_data_end - simulation_start_year
    delta_t = time_final - deforest_data_end
    linear_interpol = np.linspace(
        deforest_historic[-1], 1 - (deforest_final / 100), delta_t + 1
    )

    def deforest(
        t,
        delta_start=delta_start,
        time_final=time_final,
        start_year=simulation_start_year,
        delta_today=delta_today,
        linear_interpol=linear_interpol,
        deforest_final=deforest_final,
        deforest_historic=deforest_historic,
    ):
        # data starts in 1950 at 100% amazon rainforest (approximation)
        # and ends in 2023
        # time_final could be e.g. 2100, then deforest_final is reached in that year, with linear interpol. towards it
        if t < delta_start:
            return 0
        if t > time_final - start_year:
            return deforest_final
        if t > delta_today:
            return (1 - linear_interpol[int(t - delta_today)]) * 100
        else:
            return (1 - deforest_historic[int(t - delta_start)]) * 100

    return deforest


def amazon_2d_kroenke(verbose=False):
    lut = np.array(tip_dat.lut_amazon)
    tMax = 10  # degrees celsius
    dMax = 48.08  # deforestation percent

    def grid_interpolate(t, d, grid=lut):
        if t < 0:
            return d / 100.0
        if verbose and (t > tMax or d < 0 or d > dMax):
            print(
                "Warning: Temp. or deforestation clipped to supported range, current value not supported for Amazon rainforest: Temp. "
                + str(t)
                + ", Deforest. "
                + str(d)
            )
        if t > tMax:
            t = tMax
        if d < 0:
            d = 0
        elif d > dMax:
            d = dMax
        n_t, n_d = grid.shape  # should be (21, 21)

        # Normalize to grid index space
        t_norm = (t / tMax) * (n_t - 1)
        d_norm = (d / dMax) * (n_d - 1)

        # Clamp to valid range
        t_norm = np.clip(t_norm, 0, n_t - 1)
        d_norm = np.clip(d_norm, 0, n_d - 1)

        # Integer indices of surrounding grid points
        t0 = int(np.floor(t_norm))
        t1 = min(t0 + 1, n_t - 1)

        d0 = int(np.floor(d_norm))
        d1 = min(d0 + 1, n_d - 1)

        # Fractional distances
        wt = t_norm - t0
        wd = d_norm - d0

        # Bilinear interpolation
        value = (
            (1 - wt) * (1 - wd) * grid[t0, d0]
            + wt * (1 - wd) * grid[t1, d0]
            + (1 - wt) * wd * grid[t0, d1]
            + wt * wd * grid[t1, d1]
        )

        return value

    return grid_interpolate


def build_tipem_from_dict(
    params: dict,
    temperature_series: Callable,
    start_year: int,
    enable_clim_fb: bool = True,
    fine_grain_events: bool = True,
    verbose: bool = False,
) -> forced_system:
    """Constructs and returns the Tip'Em model from the supplied parameter dictionary.
    For variable naming, refer to this function's source code.

    Parameters
    ----------
    params : dict
        Dictionary with all variable values.
    temperature_series : Callable
        A function of time that returns the temperature in the corresponding year, with t in years since simulation start.
    start_year : int
        Start year of the simulation, for historical deforestation, with deforestation starting in 1950. In more artificial settings, set this to
        2100 to have the fixed deforestation ``deforest_amaz`` for the entire run.
    enable_clim_fb : bool, optional
        Toggle temperature feedbacks in the model on or off, by default True
    fine_grain_events : bool, optional
        Toggle to enable additional tipping event tracking at the lower level of individual basins, by default True
    verbose : bool, optional
        Toggle for call time and integration time warnings to be printed, by default False

    Returns
    -------
    forced_system
        Full network model to be numerically integrated with net.f(...)
    """
    return build_tipem(
        gis_time=params["gris_time"],
        amoc_time=params["amoc_time"],
        wais_time=params["wais_time"],
        amaz_time=params["amaz_time"],
        perm_time=params["perm_time"],
        limits_gis=params["gris_crit"],
        limits_amoc=params["amoc_crit"],
        limits_wais=params["wais_crit"],
        deforest_amaz=params["amaz_deforest"],
        limits_perm=params["perm_crit"],
        gis_fb=params["gris_fb"],
        amoc_fb=params["amoc_fb"],
        wais_fb=params["wais_fb"],
        amaz_fb=params["amaz_fb"],
        perm_fb=params["perm_fb"],
        str_amoc_to_gis=params["amoc_to_gris"],
        str_amoc_to_wais=params["amoc_to_wais"],
        str_gis_to_amoc=params["gris_to_amoc"],
        str_wais_to_amoc=params["wais_to_amoc"],
        str_amoc_to_amaz=params["amoc_to_amaz"],
        str_amoc_to_perm=params["amoc_to_perm"],
        temperature_series=temperature_series,
        amoc_mode=params["amoc_type"],
        gis_mode=params["gris_type"],
        enable_clim_fb=enable_clim_fb,
        start_year=start_year,
        fine_grain_events=fine_grain_events,
        verbose=verbose,
    )


def build_tipem(
    gis_time: float,
    amoc_time: float,
    wais_time: float,
    amaz_time: float,
    perm_time: float,
    limits_gis: float,
    limits_amoc: float,
    limits_wais: float,
    deforest_amaz: float,
    limits_perm: float,
    str_amoc_to_gis: float,
    str_gis_to_amoc: float,
    str_wais_to_amoc: float,
    str_amoc_to_wais: float,
    str_amoc_to_amaz: float,
    str_amoc_to_perm: float,
    temperature_series: Callable,
    gis_mode: str,
    amoc_mode: str,
    gis_fb: float,
    amoc_fb: float,
    wais_fb: float,
    amaz_fb: float,
    perm_fb: float,
    start_year: int,
    enable_clim_fb: bool = True,
    fine_grain_events: bool = True,
    verbose: bool = False,
) -> forced_system:
    """Constructs and returns the Tip'Em model from the supplied parameter list.

    Parameters
    ----------
    gis_time, amoc_time, wais_time, amaz_time, perm_time : float
        Characteristic time scale of the element as sampled from Armstrong McKay et al.
    limits_gis, limits_amoc, limits_wais : float
        Critical threshold for first fold bifurcation of each element
    deforest_amaz : float
        Final deforestation in 2100 (fixed from then), in percent (0-100)
    limits_perm : float
        Fully thawed permafrost temperature
    str_amoc_to_gis, str_gis_to_amoc, str_wais_to_amoc, str_amoc_to_wais, str_amoc_to_amaz, str_amoc_to_perm : float
        Interaction strengths between elements
    temperature_series : Callable
        A function of time that returns the temperature in the corresponding year, with t in years since simulation start.
    gis_mode : str
        Hysteresis fit model, either "YELMO", "PISM" or "SICOPOLIS".
    amoc_mode : str
        Hysteresis fit model, either "LOHMANN", "WESTEN", or "WESTEN_HR".
    gis_fb, amoc_fb, wais_fb, amaz_fb, perm_fb : float
        Temperature feedbacks of tipping elements at fully tipped state.
    start_year : int
        Start year of the simulation, for historical deforestation, with deforestation starting in 1950. In more artificial settings, set this to
        2100 to have the fixed deforestation ``deforest_amaz`` for the entire run.
    enable_clim_fb : bool, optional
        Toggle temperature feedbacks in the model on or off, by default True
    fine_grain_events : bool, optional
        Toggle to enable additional tipping event tracking at the lower level of individual basins, by default True
    verbose : bool, optional
        Whether warnings should be printed, by default False

    Returns
    -------
    forced_system
        Full network model to be numerically integrated with net.f(...)
    """

    if np.any(
        np.array([gis_time, amoc_time, wais_time, amaz_time, perm_time]) <= 0
    ):
        raise ValueError("Time scales must be positive and greater than 0.")

    if deforest_amaz < 0 or deforest_amaz > 100:
        raise ValueError("Amazon deforestation must be between 0 and 100 [%].")

    if verbose and deforest_amaz < 1 and deforest_amaz > 0:
        print(
            "Argument warning: Amazon deforestation should be given in percentages, not between 0 and 1."
            "If you intendeded to have deforestation between 0 and 1%, ignore this message."
        )

    # select from YELMO, PISM, SICOPOLIS
    gis_yelmo = gis_mode == "YELMO"
    gis_pism = gis_mode == "PISM"
    gis_sicopolis = gis_mode == "SICOPOLIS"

    if not (gis_yelmo or gis_pism or gis_sicopolis):
        raise ValueError("Invalid Greenland model name")

    amoc_loh = amoc_mode == "LOHMANN"
    amoc_westen = amoc_mode == "WESTEN"
    amoc_westen_hr = amoc_mode == "WESTEN_HR"

    if not (amoc_loh or amoc_westen or amoc_westen_hr):
        raise ValueError("Invalid Antarctica model name")

    def tip_detect(node, x):
        return node.aggregate(x, node.event_aggregator, {}) - 0.5

    # timescale normalization based on experiments with 1°C over the threshold
    wais_time = wais_time / tip_dat.wais1_timenorm
    wais_time2 = wais_time / tip_dat.wais2_timenorm
    if gis_yelmo:
        gis_time = gis_time / tip_dat.gris_yelmo_timenorm
    elif gis_pism:
        gis_time = gis_time / tip_dat.gris_pism_timenorm
    elif gis_sicopolis:
        gis_time = gis_time / tip_dat.gris_sico1_timenorm
    if amoc_loh:
        amoc_time = amoc_time / tip_dat.amoc_veros_timenorm
    elif amoc_westen:
        amoc_time = amoc_time / tip_dat.amoc_pop_timenorm
    elif amoc_westen_hr:
        amoc_time = amoc_time / tip_dat.amoc_popHR_timenorm
    perm_time = perm_time / tip_dat.perm_timenorm
    amaz_time = amaz_time / tip_dat.amaz_timenorm

    def _second_basin_norm(node, x, x_max, _cache=None) -> float:
        """Physical state norm: 0 at a specific x_max, 1 at degraded at tipping
        forcing (as determined in fix_tree)."""
        x_min = node._tree_cache.get("x_min")
        v = (x - x_max) / (x_min - x_max)
        return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

    def _second_basin_deriv_norm(node, dx, x_max, _cache=None) -> float:
        """Physical deriv norm: normalise by calibrated bistable width."""
        x_min = node._tree_cache.get("x_min")
        return dx / (x_min - x_max)

    # WAIS
    # Parameters and basin weights according to Bochow et al.
    wais1a, wais1b, wais1c, wais1x0 = (
        tip_dat.wais1_a,
        tip_dat.wais1_b,
        tip_dat.wais1_c,
        tip_dat.wais1_x0,
    )
    wais2a, wais2b, wais2c, wais2x0 = (
        tip_dat.wais2_a,
        tip_dat.wais2_b,
        tip_dat.wais2_c,
        tip_dat.wais2_x0,
    )
    weight_wais_1 = tip_dat.weight_wais_1
    weight_wais_2 = tip_dat.weight_wais_2
    # Adapt c so the first basin tips at forcing = limits_wais
    f_tipToDegraded1, _ = f_tip_cusp(wais1a, wais1b, wais1c)
    wais1c = wais1c + limits_wais - f_tipToDegraded1
    wais2c = wais2c + limits_wais - f_tipToDegraded1
    wais2_handoff_celsius_GMT = tip_dat.wais2_handoff
    wais2_roots = _real_roots(
        [
            wais2a,
            0,
            wais2b,
            wais2c - wais2_handoff_celsius_GMT,
        ]
    )
    wais2_xmax = wais2_roots[-1] + wais2x0
    wais2_norm = (
        lambda node, x, _cache=None, xmax=wais2_xmax: _second_basin_norm(
            node, x, xmax, _cache
        )
    )
    wais2_deriv_norm = lambda node, dx, _cache=None, xmax=wais2_xmax: _second_basin_deriv_norm(
        node, dx, xmax, _cache
    )
    # Construct sub-basins and put together into a network
    wais1 = forced_double_fold(
        a=wais1a,
        b=wais1b,
        c=wais1c,
        x_0=wais1x0,
        timescale_0=wais_time,
    )
    wais2 = forced_double_fold(
        a=wais2a,
        b=wais2b,
        c=wais2c,
        x_0=wais2x0,
        timescale_0=wais_time2,
        norm_func=wais2_norm,
        deriv_norm_func=wais2_deriv_norm,
    )
    waisWeights = WeightedNorm([weight_wais_1, weight_wais_2])
    waisNet = forced_network(
        feedback=wais_fb if enable_clim_fb else 0, norm_aggregator=waisWeights
    )
    if fine_grain_events:
        wais1.register_event(tip_detect, "WAIS1")
        wais2.register_event(tip_detect, "WAIS2")
    waisNet.add_element(wais1, "WAIS1")
    waisNet.add_element(wais2, "WAIS2")
    waisNet.register_event(tip_detect, "WAIS")

    # Construction of GIS, either as double fold or network of two double folds.
    # Since these are treated identically, "gis" object is the final return.
    if gis_yelmo or gis_pism:
        if gis_yelmo:
            gis1a, gis1b, gis1c, gis1x0 = (
                tip_dat.gris_yelmo_a,
                tip_dat.gris_yelmo_b,
                tip_dat.gris_yelmo_c + grisT_from_GMT(0.5),
                tip_dat.gris_yelmo_x0,
            )
        if gis_pism:
            gis1a, gis1b, gis1c, gis1x0 = (
                tip_dat.gris_pism_a,
                tip_dat.gris_pism_b,
                tip_dat.gris_pism_c + grisT_from_GMT(0.5),
                tip_dat.gris_pism_x0,
            )
        f_tipToDegraded, _ = f_tip_cusp(gis1a, gis1b, gis1c)
        gis1c = gis1c + grisT_from_GMT(limits_gis) - f_tipToDegraded
        gis_forcing_transform = grisT_from_GMT
        gis = forced_double_fold(
            a=gis1a,
            b=gis1b,
            c=gis1c,
            x_0=gis1x0,
            timescale_0=gis_time,
            feedback=gis_fb if enable_clim_fb else 0,
            forcing_transform=gis_forcing_transform,
        )
        str_amoc_to_gis = GMT_from_grisT(str_amoc_to_gis)

    elif gis_sicopolis:
        gis1a, gis1b, gis1c, gis1x0 = (
            tip_dat.gris_sico1_a,
            tip_dat.gris_sico1_b,
            tip_dat.gris_sico1_c,
            tip_dat.gris_sico1_x0,
        )
        gis2a, gis2b, gis2c, gis2x0 = (
            tip_dat.gris_sico2_a,
            tip_dat.gris_sico2_b,
            tip_dat.gris_sico2_c,
            tip_dat.gris_sico2_x0,
        )
        f_tipToDegraded1, _ = f_tip_cusp(gis1a, gis1b, gis1c)
        gis1c = gis1c + limits_gis - f_tipToDegraded1
        gis2c = gis2c + limits_gis - f_tipToDegraded1
        gis2_handoff_celsius_GMT = tip_dat.gris_sico2_handoff
        gis2_roots = _real_roots(
            [
                gis2a,
                0,
                gis2b,
                gis2c - gis2_handoff_celsius_GMT,
            ]
        )
        gis2_xmax = gis2_roots[-1] + gis2x0
        gis2_norm = (
            lambda node, x, _cache=None, xmax=gis2_xmax: _second_basin_norm(
                node, x, xmax, _cache
            )
        )
        gis2_deriv_norm = lambda node, dx, _cache=None, xmax=gis2_xmax: _second_basin_deriv_norm(
            node, dx, xmax, _cache
        )

        gis1_weight = tip_dat.gris_sico1_weight
        gis2_weight = tip_dat.gris_sico2_weight
        gis1 = forced_double_fold(
            a=gis1a,
            b=gis1b,
            c=gis1c,
            x_0=gis1x0,
            timescale_0=gis_time,
        )

        gis2 = forced_double_fold(
            a=gis2a,
            b=gis2b,
            c=gis2c,
            x_0=gis2x0,
            timescale_0=gis_time,
            norm_func=gis2_norm,
            deriv_norm_func=gis2_deriv_norm,
        )
        gisWeights = WeightedNorm([gis1_weight, gis2_weight])
        gis = forced_network(
            feedback=gis_fb if enable_clim_fb else 0,
            norm_aggregator=gisWeights,
        )
        gis.add_element(gis1, "GIS1")
        gis.add_element(gis2, "GIS2")
        if fine_grain_events:
            gis1.register_event(tip_detect, "GIS1")
            gis2.register_event(tip_detect, "GIS2")
    gis.register_event(tip_detect, "GIS")

    # AMOC construction
    if amoc_loh:
        amoc_a, amoc_b, amoc_c, amoc_x0 = (
            tip_dat.amoc_veros_a,
            tip_dat.amoc_veros_b,
            tip_dat.amoc_veros_c,
            tip_dat.amoc_veros_x0,
        )
    elif amoc_westen_hr:
        amoc_a, amoc_b, amoc_c, amoc_x0 = (
            tip_dat.amoc_popHR_a,
            tip_dat.amoc_popHR_b,
            tip_dat.amoc_popHR_c,
            tip_dat.amoc_popHR_x0,
        )
    elif amoc_westen:
        amoc_a, amoc_b, amoc_c, amoc_x0 = (
            tip_dat.amoc_pop_a,
            tip_dat.amoc_pop_b,
            tip_dat.amoc_pop_c,
            tip_dat.amoc_pop_x0,
        )
    f_tipToDegraded, _ = f_tip_cusp(amoc_a, amoc_b, amoc_c)
    amoc_c = amoc_c + freshwaterForcing_from_GMT(limits_amoc) - f_tipToDegraded
    amoc_forcing_transform = freshwaterForcing_from_GMT
    amoc = forced_double_fold(
        amoc_a,
        amoc_b,
        amoc_c,
        amoc_x0,
        timescale_0=amoc_time,
        forcing_transform=amoc_forcing_transform,
        feedback=amoc_fb if enable_clim_fb else 0,
    )

    amoc.register_event(tip_detect, "AMOC")

    amazon_func = amazon_2d_kroenke()
    deforest_func = amazon_deforest(deforest_amaz, 2100, start_year)
    amaz = linear_elem(
        a=1,
        equilibrium=lambda t, x, F: amazon_func(F, deforest_func(t)),
        timescale_0=amaz_time,
        feedback=amaz_fb if enable_clim_fb else 0,
    )

    amaz.register_event(tip_detect, "AMAZ")

    if enable_clim_fb:
        perm_area = linear_elem(
            a=1,
            equilibrium=lambda t, x, F: 1 / limits_perm * F,
            timescale_0=perm_time,
            feedback=0,
        )
        perm_carbon = linear_permanent_elem(
            # By default, the feedback factor is 1. So we set the state of the
            # element to resemble exactly the feedback size already.
            a=1,
            equilibrium=lambda t, x, F: 1 / limits_perm * F,
            timescale_0=perm_time,
            feedback=perm_fb,
        )
        permWeights = WeightedNorm([1, 0])
        # Bypass the network-level feedback, but element-wise feedback
        # is still added.
        perm = forced_network(
            feedback=0,
            norm_aggregator=permWeights,
            event_aggregator=permWeights,
        )
        perm.add_element(perm_area, "PERM_AREA")
        perm.add_element(perm_carbon, "PERM_CARB")
        perm.register_event(tip_detect, "PERM")
    else:
        perm = linear_elem(
            a=1,
            equilibrium=lambda t, x, F: 1 / limits_perm * F,
            timescale_0=perm_time,
            feedback=0,
        )
        perm.register_event(tip_detect, "PERM")

    superNet = forced_network(forcing=temperature_series)
    superNet.add_element(gis, "GIS")
    superNet.add_element(amoc, "AMOC")
    superNet.add_element(waisNet, "WAIS")
    superNet.add_element(amaz, "AMAZ")
    superNet.add_element(perm, "PERM")

    # interactions
    superNet.add_named_coupling("AMOC", "GIS", norm_coupling(str_amoc_to_gis))
    superNet.add_named_coupling(
        "AMOC", "WAIS", norm_coupling(str_amoc_to_wais)
    )
    superNet.add_named_coupling(
        "AMOC", "AMAZ", norm_coupling(str_amoc_to_amaz)
    )
    superNet.add_named_coupling(
        "AMOC", "PERM", norm_coupling(str_amoc_to_perm)
    )

    superNet.add_named_coupling(
        "GIS",
        "AMOC",
        norm_derivative_coupling_elementwise(str_gis_to_amoc, min_eff=0),
        True,
    )
    superNet.add_named_coupling(
        "WAIS",
        "AMOC",
        norm_derivative_coupling_elementwise(str_wais_to_amoc, min_eff=0),
        True,
    )

    superNet.fix_tree()

    return superNet
