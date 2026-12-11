# pycascades
Python framework for simulating tipping cascades on complex networks, including the modules pycascades:Tip'Em (Tipping Point Emulator) and pycascades:tropics.

This is pycascades version 2.0.0. See CHANGELOG for the version history.

pycascades 2.0 is developed at the Center for Critical Computational Studies (C3S), Goethe University Frankfurt, Frankfurt, Germany, and the Potsdam Institute for Climate Impact Research, Potsdam, Germany.

## Installation

For usage in projects running or extending pycascades or its modules:
```bash
pip install pycascades
```

For modifications of the pycascades software package, we recommend forking from this repository and integrating it as a git submodule for encapsulation. For the local installation, start out with the terminal in the directory of this Readme and run

```bash
pip install -e .
```

## Introduction

**Description paper:** Upcoming - N. Lohmann, J. Krönke, N. Wunderling, pycascades 2.0 - A modelling framework for simulating interacting tipping elements and cascades, in preparation (2026).

With pycascades, the dynamics of tipping elements on complex networks can be simulated and with that the preconditions for the emergence of tipping cascades. pycascades 2.0 follows a multi-level network modelling approach to combine models at different scales in a modular and accessible way. 

Two modules are built with the pycascades 2.0 framework: (i) The tipping point emulator model Tip'Em for Earth system tipping elements, and (ii) pycascades:tropics for cascading transitions in rainforests.

#### Tip'Em

**Model description paper:** Upcoming - N. Lohmann, J.F. Donges, S. Loriani, M. Milkoreit, N. Wunderling, Carbon dioxide removal decisive to limit tipping risks in global warming overshoots, in review (2026). 

Tip'Em is a tipping point emulator for the simulation of interconnected tipping dynamics of five Earth system tipping elements: The Atlantic Meridional Overturning Circulation (AMOC), the Amazon rainforest, the Greenland and West Antarctic ice sheets, and the permafrost. 
Tip'Em is calibrated to Earth system models and other process-resolving models, and offers a Monte-Carlo ensemble based probabilistic approach to tipping risk assessment.

This is Tip'Em version 1.0. Here, the ensemble configuration for Latin Hypercube sampling (LHS) is provided together with the model software. The file test_tipem.py provides an example usage of tipem without LHS. The notebook tipem_run provides the full ensemble approach to reproduce the paper results.

Contact: Niki Lohmann (lohmann@c3s.uni-frankfurt.de), Nico Wunderling (wunderling@c3s.uni-frankfurt.de)

#### pycascades:tropics

The tropics module synthesizes the model structure of several studies on tipping cascades in tropical rainforests based on tropical moisture recycling. It combines local scale multistability and regional scale interactions by moisture recycling with the network framework of pycascades. While parameterizations for local multistability are to be provided by the user, the file test_tropics.py showcases the example presented in the software description paper.

Contact: Jonathan Krönke (jonathan.kroenke@pik-potsdam.de), Nico Wunderling (wunderling@c3s.uni-frankfurt.de)

## Literature

**pycascades:Tip'Em** has been used in analyses supporting the following publications:

1) N. Lohmann, J.F. Donges, S. Loriani, M. Milkoreit, N. Wunderling, Carbon dioxide removal decisive to limit tipping risks in global warming overshoots, in review (2026). 

**pycascades:tropics** has been used in analyses supporting the following publications:

1) N. Wunderling, B. Sakschewski, J. Rockström, B.M. Flores, M. Hirota, A. Staal, [Deforestation-induced drying lowers Amazon climate threshold](https://www.nature.com/articles/s41586-026-10456-0), Nature (2026).

2) J. Krönke, A. Staal, J.F. Donges, J. Rockström, N. Wunderling, [Quantifying the safe operating space for the Amazon rainforest under climate change and deforestation](http://arxiv.org/abs/2604.27681), preprint (2026).

3) N. Wunderling, A. Staal, B. Sakschewski, M. Hirota, O.A. Tuinenburg, J.F. Donges, H.M.J. Barbosa*, R. Winkelmann*, [Recurrent droughts increase risk of cascading tipping events by outpacing adaptive capacities in the Amazon rainforest](https://www.pnas.org/doi/10.1073/pnas.2120777119), Proceedings of the National Academy of Sciences (2022). *These authors jointly supervised this study.

Legacy pycascades 1.0 description paper:

  N. Wunderling, J. Krönke, V. Wohlfarth, J. Kohler, J. Heitzig, A. Staal, S. Willner, R. Winkelmann, J.F. Donges, [Modelling nonlinear dynamics of interacting tipping elements on complex networks: the PyCascades package](https://link.springer.com/article/10.1140/epjs/s11734-021-00155-4), The European Physical Journal Special Topics (2021).

## Funding

The development of pycascades 2.0 has been supported by the Klaus Tschira Foundation (under the grant agreement ID 25545). 

## License

pycascades 2.0 is licensed under the BSD 3-Clause License.
See the `LICENSE` file for further information. 

