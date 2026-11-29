import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from scipy.linalg import expm, expm_frechet
from ctmc_prop import TransitionModel, SparsePropagator, Observation

d = json.load(open('/workspace/examples/cases.json'))

def build(params):
    return TransitionModel(d['states'], d['rates'], params)

m = build(d['params'])
prop = SparsePropagator(m, d['initial'])
obs = [Observation(0.25, ('storm',), -2.0),
       Observation(11.0, ('absorbed',), 4.0)]

def analytic_grad(params):
    mm = build(params)
    Q = mm.build_generator()[0].toarray()
    p0 = np.array(d['initial'])
    grad = {pid: 0.0 for pid in params}
    for o in obs:
        idx = [d['states'].index(s) for s in o.targets]
        w = np.zeros(mm.n); w[idx] = o.weight
        for j, pid in enumerate(mm.param_ids):
            B = np.zeros_like(Q)
            for k in range(len(mm.edge_ids)):
                if mm.edge_param[k] != j or mm.self_loop_mask[k]:
                    continue
                s, dd, c = mm.edge_src[k], mm.edge_dst[k], mm.edge_mult[k]
                B[s, dd] += c; B[s, s] -= c
            F = expm_frechet(o.time * Q, o.time * B, compute_expm=False)
            grad[pid] += float(p0 @ F @ w)
    return grad

ref = analytic_grad(d['params'])
gres = prop.gradient(obs, steps_budget=400, forward_atol=1e-12, gradient_atol=1e-12)
for pid in d['params']:
    g, b, r = gres.gradients[pid], gres.error_bounds[pid], ref[pid]
    ok = abs(g - r) <= b + 1e-12
    print(f'{pid:9s} g={g: .12f} exact={r: .12f} err={abs(g-r):.2e} bound={b:.2e} strict={ok}')
    assert ok

# 预算门控：极小步数 -> 前向仅 interval -> 拒绝交接梯度
g2 = prop.gradient(obs, steps_budget=2, forward_atol=1e-12, gradient_atol=1e-9)
print('tight budget handed:', g2.handed, '| reason:', g2.reason)
assert g2.handed is False and g2.gradients == {}

# 前向预算耗尽 -> interval 资格，点估计不可消费，区间仍覆盖真值
r3 = prop.forward(11.0, steps_budget=3, atol=1e-12)
exact_p = np.array(d['initial']) @ expm(11.0 * m.build_generator()[0].toarray())
print('exhausted kind:', r3.kind, 'point_estimate None:', r3.point_estimate is None,
      'covered:', bool(np.all(r3.lower <= exact_p + 1e-15) and np.all(exact_p <= r3.upper + 1e-15)))
assert r3.kind == 'interval' and r3.point_estimate is None
assert np.all(r3.lower <= exact_p + 1e-15) and np.all(exact_p <= r3.upper + 1e-15)

# 风险对比：(a) 区间不相交 -> 可比较；预算松时为 point 资格
c1 = prop.compare_risk(11.0, 'absorbed', 'isolated', steps_budget=200, atol=1e-10)
# (b) 同两状态、极紧预算 -> 区间宽到重叠 -> 不可比较
c2 = prop.compare_risk(11.0, 'absorbed', 'isolated', steps_budget=1, atol=1e-12)
# (c) 可比较但仅 interval 资格（预算中等，尾界 > atol 但区间仍分离）
c3 = prop.compare_risk(11.0, 'absorbed', 'isolated', steps_budget=13, atol=1e-12)
print(c1); print(c2); print(c3)
assert c1.comparable and c1.kind == 'point'
assert not c2.comparable and c2.kind == 'none'
assert c3.comparable and c3.kind == 'interval'
assert c1.difference_interval[0] <= c1.difference <= c1.difference_interval[1]

# 吸收态不被注入余量
r5 = prop.forward(11.0, targets=('absorbed',), steps_budget=400, atol=1e-12)
i = d['states'].index('absorbed')
print('absorbed:', r5.probs[i], 'interval:', r5.interval_for(i), 'tail:', r5.tail_bound)
assert r5.upper[i] <= exact_p[i] + r5.tail_bound + 1e-15

# 非负与总质量：任何预算下
for K in (1, 2, 5, 50):
    rr = prop.forward(1.0, steps_budget=K, atol=None)
    assert np.all(rr.probs >= 0) and rr.probs.sum() <= 1.0 + 1e-12
print('ALL BOUND/GATE TESTS OK')
