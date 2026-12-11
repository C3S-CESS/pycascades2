from pycascades.core.simulate.simulate import (
    simulate,
    simulate_with_interventions,
)
from pycascades.core.system.system import (
    network,
    double_fold,
    vectorized_double_fold,
    vectorized_forced_double_fold,
    forced_network,
    forced_double_fold,
)
from pycascades.core.system.coupling import (
    linear_coupling,
    norm_derivative_coupling,
)

import unittest
import numpy as np


class test_vectorized(unittest.TestCase):
    def test_equality(self):
        sys1 = double_fold(
            a=-4,
            b=1,
            x_0=0.5,
            timescale=1,
        )
        sys2 = double_fold(
            a=-4,
            b=1,
            x_0=0.5,
            timescale=1,
        )
        sys3 = double_fold(
            a=-4,
            b=1,
            x_0=0.5,
            timescale=1,
        )
        sys4 = double_fold(
            a=-4,
            b=1,
            x_0=0.5,
            timescale=1,
        )
        subSys = network()
        subSys.add_element(sys1)
        subSys.add_element(sys2)
        subSys.add_element(sys3)
        subSys.add_coupling(0, 1, linear_coupling(strength=0.05))
        subSys.add_coupling(2, 0, linear_coupling(strength=0.2))
        superSys = network()
        superSys.add_element(subSys)
        superSys.add_element(sys4)
        initial_state = [0.8, 0.8, 0.8, 0.8]
        sol1 = simulate(superSys, initial_state, [0, 100], 0.1)

        # vectorized optimization
        vector_sys = vectorized_double_fold(
            a=np.ones(3) * -4,
            b=np.ones(3),
            c=np.zeros(3),
            x_0=np.ones(3) * 0.5,
            interaction_matrix=np.array(
                [
                    [0.0, 0.0, 0.2],
                    [0.05, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
        )
        superSys2 = network()
        superSys2.add_element(vector_sys)
        superSys2.add_element(sys4)
        initial_state = [0.8, 0.8, 0.8, 0.8]
        sol2 = simulate(superSys2, initial_state, [0, 100], 0.1)
        self.assertTrue(
            np.allclose(
                sol1.y[:, -1],
                sol2.y[:, -1],
            )
        )

    def test_equality_forced(self):
        sys1 = forced_double_fold(
            a=-4,
            b=1,
            c=0,
            x_0=0.5,
            timescale_0=1,
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        sys2 = forced_double_fold(
            a=-4,
            b=1,
            c=0,
            x_0=0.5,
            timescale_0=1,
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        sys3 = forced_double_fold(
            a=-4,
            b=1,
            c=0,
            x_0=0.5,
            timescale_0=1,
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        sys4 = forced_double_fold(
            a=-4,
            b=1,
            c=0,
            x_0=0.5,
            timescale_0=1,
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        subSys = forced_network()
        subSys.add_element(sys1)
        subSys.add_element(sys2)
        subSys.add_element(sys3)
        subSys.add_coupling(0, 1, linear_coupling(strength=0.05))
        subSys.add_coupling(2, 0, linear_coupling(strength=0.2))
        superSys = forced_network()
        superSys.add_element(subSys)
        superSys.add_element(sys4)
        superSys.add_coupling(
            0, 1, norm_derivative_coupling(strength=-1), deriv_coupling=True
        )
        initial_state = [0.8, 0.8, 0.8, 0.8]
        superSys.fix_tree()
        sol1 = simulate(superSys, initial_state, [0, 100], 0.1)

        # vectorized optimization
        vector_sys = vectorized_forced_double_fold(
            a=np.ones(3) * -4,
            b=np.ones(3),
            c=np.zeros(3),
            x_0=np.ones(3) * 0.5,
            timescale_0=np.ones(3),
            interaction_matrix=np.array(
                [
                    [0.0, 0.0, 0.2],
                    [0.05, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        superSys2 = forced_network()
        superSys2.add_element(vector_sys)
        superSys2.add_element(sys4)
        # can still normally interact with derivatives
        superSys2.add_coupling(
            0, 1, norm_derivative_coupling(strength=-1), deriv_coupling=True
        )
        initial_state = [0.8, 0.8, 0.8, 0.8]
        superSys2.fix_tree()
        sol2 = simulate(superSys2, initial_state, [0, 100], 0.1)
        self.assertTrue(
            np.allclose(
                sol1.y[:, -1],
                sol2.y[:, -1],
            )
        )

    def test_interventions(self):
        sys4 = forced_double_fold(
            a=-4,
            b=1,
            c=0,
            x_0=0.5,
            timescale_0=1,
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        vector_sys = vectorized_forced_double_fold(
            a=np.ones(3) * -4,
            b=np.ones(3),
            c=np.zeros(3),
            x_0=np.ones(3) * 0.5,
            timescale_0=np.ones(3),
            interaction_matrix=np.array(
                [
                    [0.0, 0.0, 0.1],
                    [0.05, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            norm_func=lambda node, x, _cache: x - node._par["x_0"],
        )
        superSys = forced_network()
        superSys.add_element(vector_sys)
        superSys.add_element(sys4)
        # can still normally interact with derivatives
        superSys.add_coupling(
            0, 1, norm_derivative_coupling(strength=-1), deriv_coupling=True
        )
        initial_state = [0.9, 0.9, 0.9, 0.9]
        superSys.fix_tree()

        def set_tipped(x, index):
            x[index] = 0
            return x

        events = [
            (50, lambda x: set_tipped(x, 0)),
            (70, lambda x: set_tipped(x, 2)),
        ]
        sol2 = simulate_with_interventions(
            superSys, initial_state, [0, 100], 1, events
        )
        self.assertTrue(
            np.allclose(
                sol2.y[:, ::20],
                [
                    [
                        9.00000000e-01,
                        9.39443366e-01,
                        9.39442564e-01,
                        -4.40170546e-02,
                        3.34303368e-08,
                        2.35932467e-10,
                    ],
                    [
                        9.00000000e-01,
                        9.74613395e-01,
                        9.74613194e-01,
                        1.00109753e00,
                        9.99999990e-01,
                        1.00000000e00,
                    ],
                    [
                        9.00000000e-01,
                        1.00000009e00,
                        1.00000000e00,
                        1.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        9.00000000e-01,
                        1.00000134e00,
                        1.00000005e00,
                        1.00000046e00,
                        1.00000010e00,
                        1.00000000e00,
                    ],
                ],
            )
        )
