from pycascades.core.system.system import (
    network,
    dynamic_double_fold,
    vectorized_double_fold,
)
from pycascades.core.system.coupling import linear_coupling
import numpy as np


class tropics(vectorized_double_fold):
    def __init__(
        self,
        coordinates=None,
        precipitation=None,
        moisture_flows=None,
        threshold_lower=None,
        threshold_upper=None,
        # Threshold for consideration in mm per year
        moisture_flow_threshold=1.0,
        timescale=1.0,
    ):
        if (
            coordinates is None
            or precipitation is None
            or moisture_flows is None
            or threshold_lower is None
            or threshold_upper is None
        ):
            raise Exception("Input data missing for rainforest generation")

        self.coordinates = coordinates
        self.number_of_cells = len(precipitation)

        a_list = np.ones(self.number_of_cells) * -4.0
        b_list = np.ones(self.number_of_cells)
        control = np.array(
            [
                self._control(a, b, lo, hi, p, 0)
                for a, b, lo, hi, p in zip(
                    a_list,
                    b_list,
                    threshold_lower,
                    threshold_upper,
                    precipitation,
                )
            ]
        )

        f_crit = np.sqrt(-4.0 * b_list / (27.0 * a_list))
        mid = threshold_lower + (threshold_upper - threshold_lower) / 2.0
        precip_0 = np.array([p(0) for p in precipitation])
        scale = 2.0 * f_crit / (threshold_lower - threshold_upper)

        def forcing(t):
            precip_t = np.array([p(t) for p in precipitation])
            return (precip_t - mid) * scale - (precip_0 - mid) * scale

        interaction_scale = (
            2.0
            * np.sqrt(-4.0 * b_list / (27.0 * a_list))
            / (threshold_upper - threshold_lower)
        )
        moisture_flows[moisture_flows < moisture_flow_threshold] = 0.0
        np.fill_diagonal(moisture_flows, 0.0)
        interactions = interaction_scale[:, None] * moisture_flows

        super().__init__(
            a=np.ones(self.number_of_cells) * -4.0,
            b=np.ones(self.number_of_cells),
            c=control,
            x_0=np.ones(self.number_of_cells) * 0.5,
            timescale=lambda t, f: timescale,
            interaction_matrix=interactions,
            f=forcing,
        )

    def _control(self, a, b, min, max, precipitation, time):
        f_crit = np.sqrt(-1 * 4 * b / 27 / a)
        control = (
            (precipitation(time) - (min + (max - min) / 2))
            * 2.0
            * f_crit
            / (min - max)
        )
        return control


class tropics_old(network):
    def __init__(
        self,
        coordinates=None,
        precipitation=None,
        moisture_flows=None,
        threshold_lower=None,
        threshold_upper=None,
        # Threshold for consideration in mm per year
        moisture_flow_threshold=1.0,
        timescale=1.0,
    ):
        if (
            coordinates is None
            or precipitation is None
            or moisture_flows is None
            or threshold_lower is None
            or threshold_upper is None
        ):
            raise Exception("Input data missing for rainforest generation")

        super().__init__()
        self.coordinates = coordinates
        self.number_of_cells = len(precipitation)

        a_list = np.ones(self.number_of_cells) * -4.0
        b_list = np.ones(self.number_of_cells)
        control = [
            self._control(a, b, lo, hi, p, 0)
            for a, b, lo, hi, p in zip(
                a_list, b_list, threshold_lower, threshold_upper, precipitation
            )
        ]
        forcing = [
            lambda t, a=a, b=b, lo=lo, hi=hi, p=p: self._control(
                a, b, lo, hi, p, t
            )
            - self._control(a, b, lo, hi, p, 0)
            for a, b, lo, hi, p in zip(
                a_list, b_list, threshold_lower, threshold_upper, precipitation
            )
        ]

        scale = (
            2.0
            * np.sqrt(-4.0 * b_list / (27.0 * a_list))
            / (threshold_upper - threshold_lower)
        )
        interactions = scale[:, None] * moisture_flows

        # Rainforest network construction
        cells = [
            dynamic_double_fold(
                a=a_list[idx],
                b=b_list[idx],
                c=control[idx],
                x_0=0.5,
                f=forcing[idx],
                timescale=lambda t, f: timescale,
            )
            for idx in range(self.number_of_cells)
        ]

        for cell in cells:
            self.add_element(cell)

        for x_val in range(self.number_of_cells):
            for y_val in range(self.number_of_cells):
                if (
                    moisture_flows[x_val][y_val] > moisture_flow_threshold
                    and x_val != y_val
                ):
                    self.add_coupling(
                        from_coupling=y_val,
                        to_coupling=x_val,
                        coupling=linear_coupling(
                            strength=interactions[x_val, y_val]
                        ),
                    )

    def _control(self, a, b, min, max, precipitation, time):
        f_crit = np.sqrt(-1 * 4 * b / 27 / a)
        control = (
            (precipitation(time) - (min + (max - min) / 2))
            * 2.0
            * f_crit
            / (min - max)
        )
        return control
