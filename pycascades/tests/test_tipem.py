from pycascades.applications.earth_system.tipem import (
    build_tipem,
)
from pycascades.applications.earth_system.temperature_series import (
    temperature_series,
)
from pycascades.core.system.aggregators import (
    TEMP_FEEDBACK,
    DepthNorm,
    NameAggregator,
)
from pycascades.core.simulate.simulate import simulate_at

import unittest
import numpy as np

np.set_printoptions(precision=18, floatmode="unique")


class TestTipEm(unittest.TestCase):
    # Check that everything is identical to emulator in Lohmann et al.,
    # no feedback effects involved
    def test_emulator_simple(self):
        def temp_func(t):
            return 2

        temp_series = temperature_series(temp_func)
        net = build_tipem(
            gis_time=5000,
            amoc_time=100,
            wais_time=2000,
            amaz_time=75,
            perm_time=100,
            limits_gis=1.5,
            limits_amoc=2.5,
            limits_wais=2.2,
            deforest_amaz=20,
            limits_perm=5,
            str_amoc_to_gis=-2,
            str_amoc_to_wais=0.5,
            str_wais_to_amoc=-1500,
            str_gis_to_amoc=2000,
            str_amoc_to_amaz=-0.3,
            str_amoc_to_perm=-2,
            temperature_series=temp_series,
            amoc_mode="WESTEN_HR",
            gis_mode="SICOPOLIS",
            gis_fb=0.13,
            amoc_fb=0,
            wais_fb=0.05,
            amaz_fb=0.2,
            perm_fb=0.4,
            enable_clim_fb=False,
            fine_grain_events=False,
            start_year=1850,
        )
        years = 50000
        t_eval = np.array([100, 200, 500, 1000, 10000, years])
        init = net.get_initial_state()
        sol = simulate_at(net, init, t_eval, atol=1e-3, rtol=1e-3)
        self.assertTrue(
            np.allclose(
                sol.y[:, -1],
                [
                    0.7637543963978187,
                    1.329392698261595,
                    0.5061750137526345,
                    -1.3155304974315989,
                    0.8242919316197685,
                    0.46597433204305505,
                    0.23392307630888243,
                ],
            )
        )

        # Now updating the temp func and only resetting the internal cache should result in identical results
        # as the original emulator that needs to reconstruct the network each time.
        def temp_func_new(t):
            return 3

        temp_series.update(temp_func_new)
        init = net.get_initial_state()
        sol = simulate_at(net, init, t_eval, atol=1e-3, rtol=1e-3)
        self.assertTrue(
            np.allclose(
                sol.y[:, -1],
                [
                    0.8290596046560604,
                    1.365081020922765,
                    -1.9350196120375123,
                    -1.8221744308024428,
                    -1.3899606093859278,
                    0.5140367016510944,
                    0.2,
                ],
            )
        )

    # Check that everything is identical to emulator in Lohmann et al.,
    # including feedbacks and event detection
    def test_emulator_with_fb(self):
        def temp_func(t):
            return 2

        temp_series = temperature_series(temp_func)
        net = build_tipem(
            gis_time=5000,
            amoc_time=100,
            wais_time=2000,
            amaz_time=75,
            perm_time=100,
            limits_gis=1.5,
            limits_amoc=2.5,
            limits_wais=2.2,
            deforest_amaz=20,
            limits_perm=5,
            str_amoc_to_gis=-2,
            str_amoc_to_wais=0.5,
            str_wais_to_amoc=-1500,
            str_gis_to_amoc=2000,
            str_amoc_to_amaz=-0.3,
            str_amoc_to_perm=-2,
            temperature_series=temp_series,
            amoc_mode="WESTEN_HR",
            gis_mode="SICOPOLIS",
            gis_fb=0.13,
            amoc_fb=0,
            wais_fb=0.05,
            amaz_fb=0.2,
            perm_fb=0.4,
            enable_clim_fb=True,
            fine_grain_events=False,
            start_year=1850,
        )
        years = 50000
        dt = 1
        t_eval = np.arange(0, years, dt)
        init = net.get_initial_state()
        events = net.collect_events()
        event_names, callable_events = zip(*events)
        sol = simulate_at(
            net, init, t_eval, atol=1e-3, rtol=1e-3, events=callable_events
        )
        self.assertTrue(
            np.allclose(
                sol.y[:, -1],
                [
                    0.7596490420899781,
                    1.327326456616766,
                    0.25855410011366536,
                    -1.4849429595338033,
                    0.6516748999032526,
                    0.481395185462639,
                    0.2358151646575532,
                    0.30551369456714667,
                ],
            )
        )
        ordered_tipped = []
        for i, name in enumerate(event_names):
            if len(sol.t_events[i]) > 0:
                for event_time in sol.t_events[i]:
                    ordered_tipped.append([event_time, name])
        ordered_tipped.sort(key=lambda x: x[0])
        self.assertTrue(
            np.allclose(
                [ordered_tipped[0][0], ordered_tipped[1][0]],
                [1050.6573238540532, 2746.481051028595],
            )
        )
        self.assertTrue(
            [ordered_tipped[0][1], ordered_tipped[1][1]] == ["AMOC", "WAIS"]
        )

        def temp_func_new(t):
            return 3

        temp_series.update(temp_func_new)
        init = net.get_initial_state()
        sol = simulate_at(net, init, t_eval, atol=1e-3, rtol=1e-3)
        valueAgg = DepthNorm(max_depth=1, leaves_only=True)
        nameAgg = NameAggregator(max_depth=1, leaves_only=True)
        values, names = net.aggregate_many(sol.y[:, -1], [valueAgg, nameAgg])
        self.assertTrue(
            np.allclose(
                values,
                [
                    0.08173158589210981,
                    1.0,
                    1.0,
                    0.5405497444988278,
                    0.2796556219024596,
                ],
            )
        )
        self.assertEqual(names, ["GIS", "AMOC", "WAIS", "AMAZ", "PERM"])
        values2, names2 = net.get_normalized_states(sol.y[:, -1], True)
        self.assertEqual(names, names2)
        self.assertEqual(values, values2)
        # feedback aggregation of the last time step
        fbs = net.aggregate(sol.y[:, -1], TEMP_FEEDBACK, {})
        self.assertTrue(np.allclose([fbs], [0.3982781102489088]))
