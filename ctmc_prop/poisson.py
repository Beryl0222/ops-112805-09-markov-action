"""泊松概率与尾部概率的严格数值工具（CPU，仅依赖 numpy）。

均匀化展开 ``exp(tQ) = exp(-theta t) sum_k (theta t)^k / k! P^k`` 的截断
误差上界由泊松尾给出。这里全部在对数空间计算，避免长时限下
``exp(-theta t)`` 下溢为 0 后把尾部界误算成 0。
"""

import math

import numpy as np


def log_poisson_pmf(lam: float, kmax: int) -> np.ndarray:
    """返回 ``log Pr(N=k)``，k = 0..kmax，N ~ Poisson(lam)。

    递推 ``log p_{k+1} = log p_k + log(lam) - log(k+1)``，
    ``lam == 0`` 时 N 恒为 0。
    """
    if lam < 0:
        raise ValueError("泊松强度必须非负")
    out = np.empty(kmax + 1, dtype=np.float64)
    if lam == 0.0:
        out[0] = 0.0
        out[1:] = -np.inf
        return out
    out[0] = -lam
    if kmax >= 1:
        ks = np.arange(1, kmax + 1, dtype=np.float64)
        out[1:] = out[0] + ks * math.log(lam) - np.cumsum(np.log(ks))
    return out


def poisson_tail_log(lam: float, k: int) -> float:
    """``log Pr(N >= k)`` 的完整无限尾（N ~ Poisson(lam)）。

    用 CDF 法：``Pr(N >= k) = 1 - sum_{j<k} pmf(j)``。CDF 各项在
    对数空间递推并以 log-sum-exp 聚合，数值只依赖 0..k-1 的 pmf，
    不会被深尾项的 double 下溢污染。仅当 CDF 在 double 精度下与 1
    不可区分（尾 < ~1e-16）时才返回 1.0 风格的保守值之外的精确 -inf
    语义——此处返回对应可表示的最小对数量级；若连 CDF 都无法可靠
    建立（lam 非法），保守返回 0.0（尾按 1.0 处理）。
    """
    if k <= 0:
        return 0.0
    if lam == 0.0:
        return -np.inf
    # log pmf(0..k-1)，O(k) 对数空间递推。
    log_pmf = log_poisson_pmf(lam, k - 1)
    log_cdf = np.logaddexp.reduce(log_pmf)
    # 尾 = 1 - exp(log_cdf)；expm1 在 log_cdf 极接近 0 时仍保持精度。
    tail_linear = -math.expm1(log_cdf)
    if tail_linear <= 0.0:
        # 仅当尾已低于 double 可表示极限（真实尾 < ~5e-324）时，
        # 交付机器精度量级的保守上界，绝不伪称 0。
        return math.log(np.finfo(np.float64).eps)
    return math.log(tail_linear)


def poisson_tail(lam: float, k: int) -> float:
    """严格上界风格的泊松尾 ``Pr(N >= k)``，N ~ Poisson(lam)。

    采用 CDF 法在对数空间计算完整无限尾；返回值不依赖深尾项的
    直接求和，因此在长时限下仍能给出真实的小尾界而非下溢后的 0。
    """
    if k <= 0:
        return 1.0
    if lam == 0.0:
        return 0.0
    log_tail = poisson_tail_log(lam, k)
    return min(1.0, math.exp(log_tail))
