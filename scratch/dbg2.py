import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ctmc_prop.poisson import log_poisson_pmf
from ctmc_prop.propagator import SparsePropagator

lpmf, ltail = SparsePropagator._poisson_suffix(23.1, 2)
print('log_pmf:', lpmf)
print('log_tail:', ltail)
print('tails:', np.exp(ltail))
