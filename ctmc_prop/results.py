"""传播与灵敏度结果对象。

结果严格区分两种消费资格（见 exchange.md）：

* ``point`` —— 已证明达到请求的绝对误差门槛，可当点估计使用；
* ``interval`` —— 仅证明到较松的区间，调用方只能按区间消费。

任何对象都不会把截断余量偷偷归给吸收态：区间宽度即保守误差界，
余量归属完全由真实动力学决定。
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# 消费资格常量
POINT = "point"
INTERVAL = "interval"
NONE = "none"


@dataclass
class Observation:
    """一次观测：时间、消费状态子集（行向量索引序列）与标量权重。"""

    time: float
    targets: tuple
    weight: float

    def __post_init__(self):
        if self.time < 0:
            raise ValueError("时间必须非负")
        self.targets = tuple(self.targets)


@dataclass
class ForwardResult:
    """单次前向查询的结果。

    属性
    ----
    probs:
        全状态近似分布（长度 n），非负且和 <= 1（工作精度内）。
    lower, upper:
        每个状态的保守概率区间，``lower <= 真实概率 <= upper``。
    tail_bound:
        本次截断的 1-范数严格界（泊松尾），即每状态区间半宽的来源。
    mass_deficit:
        近似分布实际缺失质量 ``1 - sum(probs)``（非负，工作精度内）。
        它只反映被截断的跳跃路径，不预设归属；吸收态不会被注入余量。
    kind:
        ``point`` 或 ``interval``。
    atol, steps_used, steps_budget:
        请求门槛、实际使用的矩阵-向量步数、预算。
    target_indices:
        本次消费的状态子集；为空表示全状态。
    target_mass:
        消费子集的点估计质量（``probs[targets].sum()``）。
    target_interval:
        消费子集质量的保守区间 (lo, hi)。
    unreachable:
        结构上不可达（无任何正速率路径）的状态索引集合。
    zero_rate_gated:
        可达但当前被取值为 0 的速率参数封住的状态映射
        （状态 -> 阻塞参数 id 集合）。
    absorbing:
        吸收态（无出边登记）索引集合。
    theta:
        本次均匀化率（最大总流出）；全零系统时为 0。
    certified:
        是否满足请求精度（等价于 kind == "point"）。
    """

    probs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    tail_bound: float
    mass_deficit: float
    kind: str
    atol: Optional[float]
    steps_used: int
    steps_budget: int
    target_indices: tuple
    target_mass: float
    target_interval: tuple
    unreachable: frozenset
    zero_rate_gated: dict
    absorbing: frozenset
    theta: float

    @property
    def certified(self) -> bool:
        return self.kind == POINT

    @property
    def point_estimate(self) -> Optional[np.ndarray]:
        """point 资格时返回近似分布，否则返回 None（禁止当点估计消费）。"""
        return self.probs if self.certified else None

    def interval_for(self, state: int) -> tuple:
        """返回指定状态的保守概率区间。"""
        return float(self.lower[state]), float(self.upper[state])


@dataclass
class RiskComparison:
    """两个状态在同一时刻的风险对比结论。"""

    state_a: int
    state_b: int
    interval_a: tuple
    interval_b: tuple
    difference: Optional[float]
    difference_interval: Optional[tuple]
    comparable: bool
    kind: str
    reason: str

    def __str__(self) -> str:  # pragma: no cover - 纯展示
        if not self.comparable:
            return (
                f"状态 {self.state_a} 与 {self.state_b} 的风险区间重叠，"
                f"当前预算下无法比较（{self.reason}）"
            )
        winner = self.state_a if self.difference > 0 else self.state_b
        return (
            f"状态 {winner} 风险更高（差 {abs(self.difference):.3g}，"
            f"资格={self.kind}）"
        )


@dataclass
class GradientResult:
    """观测加权和对速率参数的灵敏度结果。

    每个参数给出标量梯度与该梯度的绝对误差界。``handed`` 为 False 时
    表示请求级门控未通过（某个时刻的前向只证明到 interval 资格），
    此时不交接任何梯度；``certified`` 按参数标记哪些更新有数值依据。
    """

    gradients: dict
    error_bounds: dict
    certified: dict
    handed: bool
    kind: str
    gradient_atol: Optional[float]
    reason: Optional[str] = None
    forward_kinds: dict = field(default_factory=dict)
    steps_used: dict = field(default_factory=dict)

    @property
    def updatable_params(self) -> frozenset:
        """达到梯度误差门槛、可用于更新的速率参数 id 集合。"""
        return frozenset(p for p, ok in self.certified.items() if ok)

    def gradient_for(self, param) -> Optional[float]:
        """仅在该参数梯度有数值依据时返回，否则返回 None。"""
        if not self.handed or not self.certified.get(param, False):
            return None
        return float(self.gradients[param])
