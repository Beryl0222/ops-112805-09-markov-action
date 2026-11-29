import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from scipy.linalg import expm
from ctmc_prop import TransitionModel, SparsePropagator

d = json.load(open('/workspace/examples/cases.json'))
m = TransitionModel(d['states'], d['rates'], d['params'])
p = SparsePropagator(m, d['initial'])
print(p.diagnostics())

Q, _, theta = m.build_generator()
Qd = Q.toarray()
for t in [0.0, 0.25, 1.0, 11.0]:
    ref = np.array(d['initial']) @ expm(t * Qd)
    res = p.forward(t, steps_budget=400, atol=1e-10)
    err = np.abs(res.probs - ref).max()
    inside = np.all(res.lower <= ref + 1e-12) and np.all(ref <= res.upper + 1e-12)
    print(f't={t:5} kind={res.kind:8} steps={res.steps_used:4d} '
          f'tail={res.tail_bound:.2e} maxerr={err:.2e} '
          f'sum={res.probs.sum():.12f} deficit={res.mass_deficit:.2e} covered={inside}')
    assert err < 1e-8, (t, err)
    assert inside
print('forward OK')
