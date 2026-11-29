import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from ctmc_prop import TransitionModel, SparsePropagator, Observation

d = json.load(open('/workspace/examples/cases.json'))
m = TransitionModel(d['states'], d['rates'], d['params'])
prop = SparsePropagator(m, d['initial'])
r = prop.forward(11.0, steps_budget=2, atol=1e-12, keep_history=True)
res = r[0] if isinstance(r, tuple) else r
print('kind:', res.kind, 'steps:', res.steps_used, 'tail:', res.tail_bound, 'atol:', res.atol)
obs = [Observation(0.25, ('storm',), -2.0), Observation(11.0, ('absorbed',), 4.0)]
g = prop.gradient(obs, steps_budget=2, forward_atol=1e-12)
print('handed:', g.handed, 'fwd_kinds:', g.forward_kinds, 'reason:', g.reason)
