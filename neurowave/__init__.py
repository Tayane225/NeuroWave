"""NeuroWave - a deep-learning detector for a two-user downlink NOMA system.

Package layout (one sub-package per project part):

* ``neurowave.system``     Part 1  modulation, channel, superposition, power allocation
* ``neurowave.detection``  Part 2  SIC baseline, joint ML / bit-wise MAP, exact theory
* ``neurowave.dl``         Part 3  datasets, neural detectors, training (needs PyTorch)
* ``neurowave.evaluation`` Part 4  Monte Carlo BER engine, plots, complexity
* ``neurowave.scenarios``  shared experiment configurations
"""
__version__ = "1.0.0"
