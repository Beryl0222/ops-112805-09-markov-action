import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ctmc_prop import TransitionModel, SparsePropagator

# 链 A --p1--> B --p2(=0)--> C --p3--> D；D 后接吸收态 E
states = ['A', 'B', 'C', 'D', 'E']
rates = [
    ('e1', 'A', 'B', 'p1', 1.0),
    ('e2', 'B', 'C', 'p2', 1.0),
    ('e3', 'C', 'D', 'p3', 2.0),
]
params = {'p1': 1.0, 'p2': 0.0, 'p3': 0.5}
m = TransitionModel(states, rates, params)
prop = SparsePropagator(m, [1.0, 0, 0, 0, 0])
diag = prop.diagnostics()
print(diag)
assert diag['absorbing'] == ('D', 'E')          # C 有出边，D/E 无出边
assert 'E' in diag['unreachable']                # 拓扑上 E 无入边
assert set(diag['zero_rate_gated']) == {'C', 'D'}
# C 被直接零速率边 p2 门控；D 的门控解释应沿路径带出 p2（上游）
assert diag['zero_rate_gated']['C'] == ('p2',)
assert 'p2' in diag['zero_rate_gated']['D']
# 把 p2 打开后，B/C 变为可达
m.set_params({'p2': 0.7})
diag2 = prop.diagnostics()
print(diag2)
assert 'C' in diag2['reachable'] and 'B' in diag2['reachable']
assert diag2['zero_rate_gated'] == {}

# 零时间：质量精确留在 A，其余为 0，且为 point
r0 = prop.forward(0.0, atol=1e-12)
assert r0.kind == 'point' and r0.probs[0] == 1.0 and r0.probs[1:].sum() == 0.0
# t>0 但 p2=0：C/D 永远拿不到质量（区间下界为 0，上界也为 0，因为结构门控）
m.set_params({'p2': 0.0})
rt = prop.forward(3.0, targets=('C', 'D'), steps_budget=200, atol=1e-10)
print('C,D mass:', rt.target_mass, rt.target_interval)
assert rt.target_mass == 0.0 and rt.target_interval == (0.0, 0.0)
# 吸收态 E 同样恒 0
assert rt.probs[4] == 0.0
print('REACHABILITY/ABSORBING TESTS OK')
