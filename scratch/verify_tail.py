import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import math
import numpy as np
from scipy.stats import poisson
from ctmc_prop.poisson import poisson_tail, poisson_tail_log, log_poisson_pmf

# 核心不变量： ours 必须是真实 sf 的合法上界（允许保守，但严禁低估尾部）。
violations = 0
checked = 0
for lam in [0.01, 0.5, 1.0, 5.0, 23.1, 100.0, 1000.0]:
    for k in [1, 2, 3, max(1, int(lam)), int(lam) + 1, int(2 * lam), int(3 * lam)]:
        if k <= 0:
            continue
        sf = float(poisson.sf(k - 1, lam))
        ours = poisson_tail(lam, k)
        checked += 1
        # 允许一个 double ulp 级别的向下舍入噪声
        if ours + 1e-15 < sf:
            print('VIOLATION', lam, k, sf, ours); violations += 1
for lam, k in [(23.1, 60), (100.0, 200), (50.0, 120), (1000.0, 1300)]:
    sf = float(poisson.sf(k - 1, lam))
    ours = poisson_tail(lam, k)
    print(f'lam={lam:6} k={k:5} scipy_sf={sf:.4e} ours={ours:.4e} '
          f'conservative={ours >= sf}')
    assert ours >= sf
assert poisson_tail(5.0, 0) == 1.0
assert poisson_tail(0.0, 3) == 0.0 and poisson_tail_log(0.0, 3) == -math.inf
for lam in [0.0, 0.3, 7.0, 50.0]:
    lp = log_poisson_pmf(lam, 200)
    assert abs(float(np.exp(np.logaddexp.reduce(lp))) - 1.0) < 1e-12
print(f'checked={checked} violations={violations}')
assert violations == 0
print('POISSON TAIL VERIFIED: always a valid upper bound')
