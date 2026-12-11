from pycascades.core.simulate.simulate import (
    simulate,
)
from pycascades.core.system.system import (
    network,
    double_fold,
    forced_network,
    forced_double_fold,
)
from pycascades.core.system.coupling import (
    linear_coupling,
    linear_average_coupling,
    norm_coupling,
    norm_derivative_coupling,
)

import unittest
import numpy as np


class TestBasicFunctionality(unittest.TestCase):
    def test_system(self):
        sys1 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        sys2 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        sys = network()
        sys.add_element(sys1)
        sys.add_element(sys2)
        sys.add_coupling(0, 1, linear_coupling(strength=0.05))
        sys.add_coupling(1, 0, linear_coupling(strength=0.2))
        initial_state = [0.1, 0.9]
        sol = simulate(sys, initial_state, [0, 10], 0.1)
        self.assertTrue(
            np.allclose(sol.y[:, -1], np.array([0.24122771, 1.00606535]))
        )

    def test_forced_system(self):
        sys1 = forced_double_fold(a=-4, b=1, c=0, x_0=0.5)
        sys2 = forced_double_fold(a=-4, b=1, c=0, x_0=0.5)
        forcing = lambda t: 0.5
        sys = forced_network(forcing=forcing)
        sys.add_element(sys1)
        sys.add_element(sys2)
        sys.add_coupling(0, 1, norm_coupling(strength=0.05))
        sys.add_coupling(1, 0, norm_coupling(strength=0.2))
        sys.fix_tree()
        initial_state = [0.1, 0.9]
        sol = simulate(sys, initial_state, [0, 10], 0.1)
        self.assertTrue(
            np.allclose(sol.y[:, -1], np.array([-0.17357488, 0.49235499]))
        )

    def test_subsystems(self):
        # a network with two two-element subsystems
        # subsystem interaction impact is the mean of the two elements
        sys1 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        sys2 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        sys3 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        sys4 = double_fold(a=-4, b=1, c=lambda t: 0, x_0=0.5)
        subSys = network()
        subSys.add_element(sys1)
        subSys.add_element(sys2)
        subSys.add_coupling(0, 1, linear_coupling(strength=0.1))
        # subSys.add_coupling(1, 0, linear_coupling(strength=-0.1))
        subSys2 = network()
        subSys2.add_element(sys3)
        subSys2.add_element(sys4)
        subSys2.add_coupling(0, 1, linear_coupling(strength=0.05))
        # subSys2.add_coupling(1, 0, linear_coupling(strength=-0.1))
        superSys = network()
        superSys.add_element(subSys)
        superSys.add_element(subSys2)
        superSys.add_coupling(
            1, 0, linear_average_coupling(strength=0.2, fromSize=2, toSize=2)
        )
        superSys.add_coupling(
            0,
            1,
            norm_coupling(strength=-0.05),
        )
        initial_state = [0.8, 0.8, 0.8, 0.8]
        sol = simulate(superSys, initial_state, [0, 100], 0.1)
        self.assertTrue(
            np.allclose(
                sol.y[:, -1],
                np.array([1.07875569, 1.11190609, 0.96996453, 0.99683587]),
            )
        )

    def test_forced_subsystems(self):
        # a network with two two-element subsystems
        # subsystem interaction impact is the mean of the two elements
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
        subSys.add_coupling(0, 1, norm_coupling(strength=0.1))
        subSys2 = forced_network()
        subSys2.add_element(sys3)
        subSys2.add_element(sys4)
        subSys2.add_coupling(0, 1, norm_coupling(strength=0.05))
        superSys = forced_network()
        superSys.add_element(subSys)
        superSys.add_element(subSys2)
        superSys.add_coupling(1, 0, norm_coupling(strength=0.2))
        superSys.add_coupling(
            0, 1, norm_derivative_coupling(strength=-1), deriv_coupling=True
        )
        initial_state = [0.8, 0.8, 0.8, 0.8]
        superSys.fix_tree()
        sol = simulate(superSys, initial_state, [0, 100], 0.1)
        self.assertTrue(
            np.allclose(
                sol.y[:, -1],
                np.array([0.94042573, 0.90135745, 1.0, 0.98699718]),
            )
        )
