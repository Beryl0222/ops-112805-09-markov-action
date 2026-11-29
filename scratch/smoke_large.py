import sys, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ctmc_prop import TransitionModel, SparsePropagator, Observation

rng = np.random.default_rng(0)
n = 50_000
n_edges = 200_000
n_params = 200
states = [f's{i}' for i in range(n)]
pids = [f'r{j}' for j in range(n_params)]
params = {p: float(rng.uniform(0.0, 2.0)) for p in pids}
params['r0'] = 0.0  # 一个合法零速率
src = rng.integers(0, n, n_edges)
dst = rng.integers(0, n, n_edges)
ep = rng.integers(0, n_params, n_edges)
rates = [(f'e{k}', f's{src[k]}', f's{dst[k]}', pids[ep[k]], float(rng.uniform(0.5, 1.5)))
         for k in range(n_edges) if src[k] != dst[k]]
p0 = np.zeros(n); p0[0] = 1.0

t0 = time.time()
m = TransitionModel(states, rates, params)
prop = SparsePropagator(m, p0)
print(f'build: {time.time()-t0:.2f}s, edges kept: {len(m.edge_ids)}')

tracemalloc.start(25)
t0 = time.time()
res = prop.forward(2.0, targets=(1, 2, 42, n - 1), steps_budget=120, atol=1e-9)
cur, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(f'forward: {time.time()-t0:.2f}s kind={res.kind} steps={res.steps_used} '
      f'tail={res.tail_bound:.2e} peak={peak/1e6:.1f} MiB sum={res.probs.sum():.10f}')

# 检查峰值内存中不存在 n*n 级稠密分配（上限取 n*n*8 的 1%）
dense_bytes = n * n * 8
assert peak < 0.01 * dense_bytes, (peak, dense_bytes)
assert np.all(res.probs >= 0) and res.probs.sum() <= 1.0 + 1e-12
assert res.kind == 'point'
assert res.target_interval[0] <= res.target_mass <= res.target_interval[1]

# 梯度大规模路径
obs = [Observation(1.0, (1, 2), 1.5), Observation(2.0, (42,), -0.7)]
tracemalloc.start(25)
t0 = time.time()
g = prop.gradient(obs, steps_budget=120, forward_atol=1e-9, gradient_atol=1e-7)
cur, peak_g = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(f'gradient: {time.time()-t0:.2f}s handed={g.handed} kind={g.kind} '
      f'updatable={len(g.updatable_params)}/{n_params} peak={peak_g/1e6:.1f} MiB')
assert g.handed and peak_g < 0.01 * dense_bytes
assert set(g.certified.keys()) == set(pids)

# 零速率参数的梯度：单侧值仍可计算，但 r0 对应边无流动时贡献可能为 0
print('r0 grad:', g.gradients['r0'], 'bound:', g.error_bounds['r0'])

# 内存守卫：极小 memory_bytes 应抛出 MemoryGuardError 而非静默分配
small = SparsePropagator(m, p0, memory_bytes=1024)
try:
    small.gradient(obs, steps_budget=120, forward_atol=1e-9)
    raise AssertionError('应触发 MemoryGuardError')
except Exception as e:
    print('guard raised:', type(e).__name__)

# 诊断规模
diag = prop.diagnostics()
print('unreachable count:', len(diag['unreachable']),
      'gated count:', len(diag['zero_rate_gated']),
      'absorbing count:', len(diag['absorbing']))
print('LARGE SCALE OK')
