import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from ctmc_prop import TransitionModel, SparsePropagator

d = json.load(open('/workspace/examples/cases.json'))
model = TransitionModel(d["states"], d["rates"], d["params"])
prop = SparsePropagator(model, d["initial"])
b = d["budgets"][1]
res = prop.forward(11.0, targets=("absorbed",), steps_budget=b["steps"], atol=b["forward_atol"])
print(res.kind, round(res.target_mass, 10), tuple(round(x, 10) for x in res.target_interval))
print(prop.diagnostics())
obs = model.make_observations(d["observations"])
g = prop.gradient(obs, steps_budget=b["steps"], forward_atol=b["forward_atol"], gradient_atol=1e-6)
print("handed:", g.handed, "updatable:", sorted(g.updatable_params))
print("bounds:", {k: f"{v:.2e}" for k, v in g.error_bounds.items()})
