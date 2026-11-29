import sys, cProfile, pstats, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ctmc_prop import TransitionModel, SparsePropagator, Observation

rng = np.random.default_rng(0)
n, n_edges, n_params = 50_000, 200_000, 200
states = [f's{i}' for i in range(n)]
pids = [f'r{j}' for j in range(n_params)]
params = {p: float(rng.uniform(0, 2)) for p in pids}; params['r0'] = 0.0
src = rng.integers(0, n, n_edges); dst = rng.integers(0, n, n_edges); ep = rng.integers(0, n_params, n_edges)
rates = [(f'e{k}', f's{src[k]}', f's{dst[k]}', pids[ep[k]], float(rng.uniform(.5,1.5)))
         for k in range(n_edges) if src[k] != dst[k]]
p0 = np.zeros(n); p0[0] = 1.0
m = TransitionModel(states, rates, params)
prop = SparsePropagator(m, p0)
obs = [Observation(1.0, (1, 2), 1.5), Observation(2.0, (42,), -0.7)]
pr = cProfile.Profile(); pr.enable()
g = prop.gradient(obs, steps_budget=120, forward_atol=1e-9, gradient_atol=1e-7)
pr.disable()
ps = pstats.Stats(pr).sort_stats('cumulative'); ps.print_stats(14)
