from pycascades.core.simulate.simulate import simulate
from pycascades.applications.tropics.tropics import tropics, tropics_old
from pycascades.applications.tropics.data.preprocess import example_network
import os
import unittest
import numpy as np

# Local threshold values from Flores et al. 2024
FLORES_MIN = 1000
FLORES_MAX = 1800


class TestTropcis(unittest.TestCase):
    def test_tropics(self):
        input_data = example_network()
        coordinates = input_data["coordinates"]
        moisture_flows = input_data["flows"]

        precipitation = [
            lambda t, p=input_data["precipitation"][
                idx
            ]: (  # force early binding
                p - 10 * t
                if t < 80
                else p
                - 800  # continuously reduce annual rainfall in all cells by 10 mm/yr for each year until 100 simulation years
            )
            for idx in range(len(input_data["precipitation"]))
        ]

        threshold_lower = np.ones(len(precipitation)) * FLORES_MIN
        threshold_upper = np.ones(len(precipitation)) * FLORES_MAX

        amazon = tropics(
            coordinates,
            precipitation,
            moisture_flows,
            threshold_lower,
            threshold_upper,
            moisture_flow_threshold=1.0,
            timescale=1.0,
        )

        initial_state = np.zeros(amazon.number_of_cells)
        sol = simulate(amazon, initial_state, [0, 300], 0.1)
        assert np.sum(sol.y[:, -1] > 0.5) == 249

    @unittest.skipUnless(os.environ.get("GITLAB_CI") == "true", "")
    def test_tropics_old(self):
        input_data = example_network()
        coordinates = input_data["coordinates"]
        moisture_flows = input_data["flows"]

        precipitation = [
            lambda t, p=input_data["precipitation"][
                idx
            ]: (  # force early binding
                p
                - 10
                * t  # continuously reduce annual rainfall in all cells by 10 mm/yr for each year
            )
            for idx in range(len(input_data["precipitation"]))
        ]

        threshold_lower = np.ones(len(precipitation)) * FLORES_MIN
        threshold_upper = np.ones(len(precipitation)) * FLORES_MAX

        amazon = tropics_old(
            coordinates,
            precipitation,
            moisture_flows,
            threshold_lower,
            threshold_upper,
            moisture_flow_threshold=1.0,
            timescale=1.0,
        )

        initial_state = np.zeros(amazon.number_of_cells)
        sol = simulate(amazon, initial_state, [0, 300], 0.1)
        assert np.sum(sol.y[:, -1] > 0.5) == 249
