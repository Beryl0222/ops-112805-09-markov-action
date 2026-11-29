import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from scipy.linalg import expm
from ctmc_prop import TransitionModel, SparsePropagator, Observation

d = json.load(open('/workspace/examples/cases.json'))

def build(params):
    return TransitionModel(d['states'], d['rates'], params)

m = build(d['params'])
prop = SparsePropagator(m, d['initial'])

# 观测：不同时间、不同状态子集、带权（含负权）
obs = [
    Observation(0.25, ('storm',), -2.0),
    Observation(11.0, ('absorbed',), 4.0),
    Observation(11.0, ('isolated',), 5.0),
    Observation(0.0, ('clear', 'fog'), 1.0),
]
gres = prop.gradient(obs, steps_budget=300, forward_atol=1e-10, gradient_atol=1e-8)
print('handed:', gres.handed, 'kind:', gres.kind)
print('certified:', gres.certified)
print('bounds:', {k: f'{v:.2e}' for k, v in gres.error_bounds.items()})

# 参考：稠密 Q 的解析导数 dJ/dr = sum_obs w * p0 (d exp(tQ)/dr) w_target
def objective(params):
    mm = build(params)
    Q = mm.build_generator()[0].toarray()
    p0 = np.array(d['initial'])
    total = 0.0
    for o in obs:
        pt = p0 @ expm(o.time * Q)
        idx = [d['states'].index(s) for s in o.targets]
        total += o.weight * pt[idx].sum()
    return total

eps = 1e-6
for pid in d['params']:
    up = dict(d['params']); up[pid] = up[pid] + eps
    lo = dict(d['params'])
    fd = (objective(up) - objective(lo)) / eps  # 零参数 -> 单侧差分
    got = gres.gradients[pid]
    print(f'{pid:9s} adjoint={got: .10f}  FD(+)={fd: .10f}  diff={abs(got-fd):.2e}  bound={gres.error_bounds[pid]:.2e}')
    assert abs(got - fd) < 1e-5, (pid, got, fd)

# 共享参数 front 同时驱动边 a(clear->fog) 和 b(fog->storm)，
# 验证对角流出与流入是联动的（改一个值，两处都应变化）：手动 B_p 校验
mm = build(d['params'])
Q = mm.build_generator()[0].toarray()
p0 = np.array(d['initial'])
# 解析 d p(t)/d r 通过有限差分看 front
up = dict(d['params']); up['front'] += eps
dQ = (build(up).build_generator()[0].toarray() - Q) / eps
print('dQ w.r.t. front =\n', np.array_str(dQ, precision=2, suppress_small=True))
print('gradient OK')
