"""CPU 稀疏传播算子：均匀化前向与伴随灵敏度。

前向（行向量语义 ``p(t) = p0 exp(tQ)``）
-----------------------------------------
均匀化展开 ``exp(tQ) = e^{-lambda} sum_k lambda^k/k! P^k``，
``P = I + Q/theta`` 为行随机稀疏矩阵，``lambda = theta t``。
截断到 k=K 的 1-范数误差严格不超过泊松尾 ``Pr(N >= K+1)``，
因此：

* 每步只做稀疏矩阵-向量乘法，内存 O(状态数 + 边数)；
* 近似分布逐项非负、总质量 <= 1，缺失质量只作为区间余量，
  绝不重新归一化、绝不注入吸收态；
* 达到请求 atol 才具 ``point`` 资格，否则只交付 ``interval``。

灵敏度（伴随法，冻结均匀化率 theta）
------------------------------------
对观测权重 w，冻结当前 theta 对速率参数 r 求导，无穷级数意义下
与真实 ``d(p0 e^{tQ})/dr`` 一致；令 ``v_m = p0 P^m``（前向历史），
反向递推 ``h_m = pi_{m+1} w + P h_{m+1}``，则
``g_r = (1/theta) sum_m v_m B_r h_m``。每条边按其参数身份累加
``mult * v_m[s] * (h_m[d] - h_m[s])``——对角流出 (-mult) 与对应
流入 (+mult) 共享同一参数，天然联动，不作为独立可训量。
截断误差按参数分别给界，形式为 ``t ||B_r||_1 ||w||_inf Pr(N>=K)``。
"""

from typing import Iterable, Optional, Sequence

import numpy as np
from scipy import sparse

from .model import TransitionModel, ModelValidationError
from .poisson import log_poisson_pmf, poisson_tail_log
from .results import (
    ForwardResult,
    GradientResult,
    Observation,
    RiskComparison,
    POINT,
    INTERVAL,
    NONE,
)


class BudgetExhausted(RuntimeError):
    """工作预算耗尽且调用方要求必须达点估计时抛出（默认降级为区间）。"""


class MemoryGuardError(RuntimeError):
    """存储均匀化历史向量的内存超过调用方给的上限。"""


class SparsePropagator:
    """绑定一个 :class:`TransitionModel` 的稀疏传播器（线程外可复用）。

    参数
    ----
    model:
        已登记边与参数身份的模型。
    initial:
        缺省起始分布（长度 n 的非负归一化行向量）；每次查询也可覆盖。
    memory_bytes:
        均匀化历史向量的内存上限（默认 1 GiB）。仅保护灵敏度所需的
        历史快照；Q、P 始终保持稀疏，不存在 n*n 级分配。
    """

    def __init__(
        self,
        model: TransitionModel,
        initial: Optional[Sequence] = None,
        memory_bytes: int = 1 << 30,
    ):
        self.model = model
        self._default_p0 = None
        if initial is not None:
            self._default_p0 = model.validate_initial(initial)
        self.memory_bytes = int(memory_bytes)

    # ------------------------------------------------------------------ #
    def _p0(self, override):
        if override is None:
            if self._default_p0 is None:
                raise ModelValidationError("未提供起始分布，且构造时未给缺省值")
            return self._default_p0.copy()
        return self.model.validate_initial(override)

    @staticmethod
    def _tail_log_series(lam: float, kmax: int):
        """返回 ``log Pr(N >= k)``（k=0..kmax+1）的完整无限尾序列。

        以完整无限泊松尾 ``log Pr(N >= kmax+1)`` 为锚，用
        ``Pr(N >= k) = pmf(k) + Pr(N >= k+1)`` 反向 log-sum-exp 递推，
        保证预算耗尽时尾界仍包含 kmax 之后的全部跳跃路径。
        """
        log_pmf = log_poisson_pmf(lam, kmax)
        log_tail = np.full(kmax + 2, -np.inf, dtype=np.float64)
        log_tail[kmax + 1] = poisson_tail_log(lam, kmax + 1)
        for k in range(kmax, -1, -1):
            log_tail[k] = np.logaddexp(log_pmf[k], log_tail[k + 1])
        return log_pmf, log_tail

    # ------------------------------------------------------------------ #
    # 前向
    # ------------------------------------------------------------------ #
    def forward(
        self,
        time: float,
        targets: Optional[Iterable] = None,
        *,
        initial: Optional[Sequence] = None,
        steps_budget: int = 256,
        atol: Optional[float] = 1e-9,
        keep_history: bool = False,
        strict: bool = False,
    ):
        """单次前向查询，返回 :class:`ForwardResult`。

        零时间、零速率系统（theta=0）、无出边吸收态均为精确路径。
        ``atol=None`` 表示不申请 point 资格，只消费区间。
        ``keep_history=True`` 时额外返回均匀化历史，供灵敏度复用。
        ``strict=True`` 时若预算耗尽仍达不到 ``atol``，抛出
        :class:`BudgetExhausted` 而非降级为 interval 资格。
        """
        if time < 0:
            raise ValueError("时间必须非负")
        if steps_budget < 0:
            raise ValueError("步数预算必须非负")
        p0 = self._p0(initial)
        target_idx = self.model.resolve_targets(targets)
        q, outflow, theta = self.model.build_generator()

        reachable, unreachable, zero_gated = self.model.explain_reachability(
            np.flatnonzero(p0 > 0)
        )

        # ---- 精确捷径：零时间或无任何正速率 ---------------------------
        if time == 0.0 or theta <= 0.0:
            probs = p0.copy()
            lower = probs.copy()
            upper = probs.copy()
            return self._pack_forward(
                probs=probs,
                lower=lower,
                upper=upper,
                tail=0.0,
                steps=0,
                budget=steps_budget,
                atol=atol,
                target_idx=target_idx,
                unreachable=unreachable,
                zero_gated=zero_gated,
                theta=theta,
                history=[p0] if keep_history else None,
                log_pmf=None,
            )

        p_jump, _, theta = self.model.jump_matrix()
        lam = theta * time
        log_pmf, log_tail = self._tail_log_series(lam, steps_budget)

        history = [p0.copy()] if keep_history else None
        pk = p0
        probs = np.exp(log_pmf[0]) * p0  # pi_0 = e^{-lambda}
        steps_used = 0
        tail = float(np.exp(log_tail[1]))  # Pr(N >= 1)，仅 k=0 项时的界
        for k in range(1, steps_budget + 1):
            pk = pk @ p_jump  # 稀疏 matvec，行向量
            if keep_history:
                history.append(pk.copy())
            pi = np.exp(log_pmf[k])
            probs += pi * pk
            steps_used = k
            tail = float(np.exp(log_tail[k + 1]))  # Pr(N >= k+1)
            if atol is not None and tail <= atol:
                break

        if strict and atol is not None and tail > atol:
            raise BudgetExhausted(
                f"步数预算 {steps_budget} 耗尽，尾界 {tail:.3e} 仍大于 "
                f"请求 atol {atol:.3e}；可放宽 atol、增加预算，或以 "
                "strict=False 消费 interval 资格结果。"
            )

        # 工作精度卫生：抹掉 -0 与极小负噪声，不做归一化。
        probs = np.maximum(probs, 0.0)
        total = float(probs.sum())
        deficit = max(0.0, 1.0 - total)

        # 精确零支撑：当前取值下无正速率路径的状态，真实概率恒为 0。
        # P 与 Q 同正支撑，均匀化近似在这些状态上也精确为 0，
        # 区间可严格钉成 [0,0]，不消耗全局截断余量。
        zero_states = unreachable | frozenset(zero_gated.keys())
        lower = np.maximum(0.0, probs - tail)
        upper = np.minimum(1.0, probs + tail)
        if zero_states:
            zidx = np.fromiter(zero_states, dtype=np.int64, count=len(zero_states))
            probs[zidx] = 0.0
            lower[zidx] = 0.0
            upper[zidx] = 0.0

        return self._pack_forward(
            probs=probs,
            lower=lower,
            upper=upper,
            tail=tail,
            steps=steps_used,
            budget=steps_budget,
            atol=atol,
            target_idx=target_idx,
            unreachable=unreachable,
            zero_gated=zero_gated,
            theta=theta,
            history=history,
            log_pmf=log_pmf[: steps_used + 1].copy() if keep_history else None,
        )

    def _pack_forward(
        self,
        *,
        probs,
        lower,
        upper,
        tail,
        steps,
        budget,
        atol,
        target_idx,
        unreachable,
        zero_gated,
        theta,
        history,
        log_pmf,
    ):
        kind = POINT if (atol is not None and tail <= atol) else INTERVAL
        tgt = np.asarray(target_idx, dtype=np.int64)
        target_mass = float(probs[tgt].sum())
        # 子集区间逐状态求和（含被钉为 [0,0] 的零支撑状态），
        # 比笼统的全局尾界更紧且仍严格。
        t_lo = float(lower[tgt].sum())
        t_hi = float(upper[tgt].sum())
        result = ForwardResult(
            probs=probs,
            lower=lower,
            upper=upper,
            tail_bound=float(tail),
            mass_deficit=float(max(0.0, 1.0 - probs.sum())),
            kind=kind,
            atol=atol,
            steps_used=steps,
            steps_budget=budget,
            target_indices=target_idx,
            target_mass=target_mass,
            target_interval=(t_lo, t_hi),
            unreachable=unreachable,
            zero_rate_gated=dict(zero_gated),
            absorbing=self.model.absorbing,
            theta=float(theta),
        )
        if history is not None:
            return result, history, log_pmf
        return result

    # ------------------------------------------------------------------ #
    # 风险对比
    # ------------------------------------------------------------------ #
    def compare_risk(
        self,
        time: float,
        state_a,
        state_b,
        *,
        initial: Optional[Sequence] = None,
        steps_budget: int = 256,
        atol: Optional[float] = 1e-9,
    ) -> RiskComparison:
        """以保守区间判定两个状态的风险能否比较。

        区间不相交才可比较；只有 point 资格下的差值才作为点估计交付，
        否则给出差值的保守区间并标记 interval 资格。
        """
        ia = self.model.resolve_targets([state_a])[0]
        ib = self.model.resolve_targets([state_b])[0]
        res = self.forward(
            time,
            targets=(ia, ib),
            initial=initial,
            steps_budget=steps_budget,
            atol=atol,
        )
        lo_a, hi_a = res.interval_for(ia)
        lo_b, hi_b = res.interval_for(ib)
        # 仅在区间严格分离（边界相切不算）时才可比较，避免把
        # “可能相等”的尾部情形误报成确定的序关系。
        if hi_a < lo_b or hi_b < lo_a:
            diff = float(res.probs[ia] - res.probs[ib])
            diff_interval = (lo_a - hi_b, hi_a - lo_b)
            return RiskComparison(
                state_a=ia,
                state_b=ib,
                interval_a=(lo_a, hi_a),
                interval_b=(lo_b, hi_b),
                difference=diff,
                difference_interval=diff_interval,
                comparable=True,
                kind=res.kind,
                reason="区间严格不相交",
            )
        return RiskComparison(
            state_a=ia,
            state_b=ib,
            interval_a=(lo_a, hi_a),
            interval_b=(lo_b, hi_b),
            difference=None,
            difference_interval=None,
            comparable=False,
            kind=NONE,
            reason="概率区间重叠或相切，当前误差/预算下无法判定序关系",
        )

    # ------------------------------------------------------------------ #
    # 灵敏度
    # ------------------------------------------------------------------ #
    def _param_one_norms(self) -> np.ndarray:
        """每个参数的生成元方向矩阵 B_p 的诱导 1-范数（边倍率聚合）。

        B_p 在 (s,d) 为 +mult、(s,s) 为 -mult，故列 j 的绝对列和为
        流入倍率和 + 流出倍率和。
        """
        npar = len(self.model.param_ids)
        n = self.model.n
        keep = ~self.model.self_loop_mask
        ep = self.model.edge_param[keep]
        mult = self.model.edge_mult[keep]
        src = self.model.edge_src[keep]
        dst = self.model.edge_dst[keep]
        # 按参数分组后逐参数做状态列聚合：临时缓冲长度仅 n，
        # 总工作量 O(边数)，不出现 n × 参数数 的稠密分配。
        norms = np.zeros(npar)
        order = np.argsort(ep, kind="stable")
        ep_s, mult_s = ep[order], mult[order]
        src_s, dst_s = src[order], dst[order]
        bounds_p = np.searchsorted(ep_s, np.arange(npar + 1))
        for j in range(npar):
            lo, hi = int(bounds_p[j]), int(bounds_p[j + 1])
            if hi == lo:
                continue
            col = np.zeros(n)
            np.add.at(col, dst_s[lo:hi], mult_s[lo:hi])
            np.add.at(col, src_s[lo:hi], mult_s[lo:hi])
            norms[j] = col.max()
        return norms

    def gradient(
        self,
        observations: Sequence[Observation],
        *,
        initial: Optional[Sequence] = None,
        steps_budget: int = 256,
        forward_atol: float = 1e-9,
        gradient_atol: Optional[float] = 1e-7,
    ) -> GradientResult:
        """观测加权和对各速率参数的梯度（伴随法，共享参数联动）。

        门控规则
        ~~~~~~~~
        1. 任一涉及时刻的前向只证明到 interval 资格 -> 请求级停止交接，
           ``handed=False``，不返回任何梯度；
        2. 交接后按参数给误差界，仅累计界 <= ``gradient_atol`` 的参数
           标记 ``certified=True``（即更新有数值依据的参数）。
        """
        obs = list(observations)
        for o in obs:
            if o.time < 0:
                raise ValueError("时间必须非负")
        p0 = self._p0(initial)
        npar = len(self.model.param_ids)
        b1 = self._param_one_norms()

        # 按时间分组，同一时刻的多个观测复用同一条均匀化链。
        groups = {}
        for o in obs:
            groups.setdefault(o.time, []).append(o)

        grad = np.zeros(npar)
        bounds = np.zeros(npar)
        fwd_kinds = {}
        steps_used = {}
        gate_reason = None

        src = self.model.edge_src
        dst = self.model.edge_dst
        eparam = self.model.edge_param
        mult = self.model.edge_mult
        keep = ~self.model.self_loop_mask
        src, dst, eparam, mult = src[keep], dst[keep], eparam[keep], mult[keep]

        for time, group in groups.items():
            res, history, log_pmf = self.forward(
                time,
                initial=p0,
                steps_budget=steps_budget,
                atol=forward_atol,
                keep_history=True,
            )
            fwd_kinds[time] = res.kind
            steps_used[time] = res.steps_used
            if res.kind != POINT:
                gate_reason = (
                    f"t={time} 的前向仅证明到 interval（尾界 "
                    f"{res.tail_bound:.3g} > forward_atol={forward_atol:.3g}），"
                    "停止本请求的梯度交接"
                )
                break

            theta = res.theta
            K = res.steps_used
            tail_k = 0.0
            if not (time == 0.0 or theta <= 0.0):
                # Pr(N >= K)：伴随截断误差界的公共因子（完整无限尾）。
                tail_k = float(np.exp(poisson_tail_log(theta * time, K)))
            p_jump, _, _ = self.model.jump_matrix()
            # 每个观测独立做反向伴随扫描（O(K) 次稀疏 matvec + 边聚合）。
            for o in group:
                idx = self.model.resolve_targets(o.targets)
                w_o = np.zeros(self.model.n)
                w_o[np.asarray(idx, dtype=np.int64)] = o.weight

                if time == 0.0 or theta <= 0.0:
                    # 精确单侧导数（积分式 g = t p0 B_p w）：
                    # 边 (s->d, 倍率 c) 对 v B w 的贡献为 c v_s (w_d - w_s)。
                    edge_contrib = (
                        time * mult * p0[src] * (w_o[dst] - w_o[src])
                    )
                    grad += np.bincount(
                        eparam, weights=edge_contrib, minlength=npar
                    )
                    # 零时间/零速率系统为精确值，误差界 0。
                    continue

                self._guard_memory(K, self.model.n)
                pmf = np.exp(log_pmf)  # pi_0..pi_K
                # 冻结 theta 的均匀化伴随（对照 Frechet 解析导数验证）：
                # 列向量递推 h_m = pi_{m+1} w + P h_{m+1}，
                # h_{K-1} = pi_K w；梯度
                # g_p = (1/theta) sum_{m=0..K-1} v_m B_p h_m，
                # v_m = p0 P^m = history[m]。pmf 已烘进 h，边项不再带 pmf。
                h = pmf[K] * w_o
                inv_theta = 1.0 / theta
                for m in range(K - 1, -1, -1):
                    edge_contrib = (
                        inv_theta
                        * mult
                        * history[m][src]
                        * (h[dst] - h[src])
                    )
                    grad += np.bincount(
                        eparam, weights=edge_contrib, minlength=npar
                    )
                    if m > 0:
                        h = pmf[m] * w_o + p_jump @ h
                # 截断误差界：t ||B_p||_1 ||w||_inf Pr(N >= K)
                # （由 lambda/theta = t 与泊松恒等式
                # sum_{k>=K+1} k pi_k = lambda Pr(N>=K) 得到）。
                w_inf = float(np.max(np.abs(w_o))) if w_o.size else 0.0
                bounds += time * b1 * w_inf * tail_k

        if gate_reason is not None:
            return GradientResult(
                gradients={},
                error_bounds={},
                certified={},
                handed=False,
                kind=NONE,
                gradient_atol=gradient_atol,
                reason=gate_reason,
                forward_kinds=fwd_kinds,
                steps_used=steps_used,
            )

        gradients = {
            pid: float(grad[j]) for j, pid in enumerate(self.model.param_ids)
        }
        error_bounds = {
            pid: float(bounds[j]) for j, pid in enumerate(self.model.param_ids)
        }
        certified = {
            pid: bool(gradient_atol is None or bounds[j] <= gradient_atol)
            for j, pid in enumerate(self.model.param_ids)
        }
        kind = POINT if all(certified.values()) else INTERVAL
        return GradientResult(
            gradients=gradients,
            error_bounds=error_bounds,
            certified=certified,
            handed=True,
            kind=kind,
            gradient_atol=gradient_atol,
            reason=None,
            forward_kinds=fwd_kinds,
            steps_used=steps_used,
        )

    def _guard_memory(self, K: int, n: int) -> None:
        need = (K + 1) * n * 8  # float64 历史快照
        if need > self.memory_bytes:
            raise MemoryGuardError(
                f"均匀化历史需 {need/1e6:.1f} MiB，超过内存上限 "
                f"{self.memory_bytes/1e6:.1f} MiB；请缩小 steps_budget "
                "或提高 memory_bytes（Q/P 始终保持稀疏，不受此限）"
            )

    # ------------------------------------------------------------------ #
    def diagnostics(self, initial: Optional[Sequence] = None) -> dict:
        """一次性返回结构诊断：吸收态、不可达与零速率门控解释。"""
        p0 = self._p0(initial)
        reachable, unreachable, zero_gated = self.model.explain_reachability(
            np.flatnonzero(p0 > 0)
        )
        names = self.model.states
        return {
            "absorbing": tuple(names[i] for i in sorted(self.model.absorbing)),
            "reachable": tuple(names[i] for i in sorted(reachable)),
            "unreachable": tuple(names[i] for i in sorted(unreachable)),
            "zero_rate_gated": {
                names[s]: tuple(ps) for s, ps in sorted(zero_gated.items())
            },
            "zero_params": tuple(
                pid
                for pid in self.model.param_ids
                if self.model.get_param(pid) == 0.0
            ),
        }
