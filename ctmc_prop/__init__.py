"""离散状态连续时间马尔可夫链的 CPU 稀疏传播算子。

公开接口：

* :class:`TransitionModel` —— 按交换资料登记状态、跃迁边与速率参数身份；
* :class:`SparsePropagator` —— 均匀化稀疏前向、带误差界的区间/点估计、
  共享参数灵敏度（伴随法）与状态风险对比；
* :class:`ForwardResult` / :class:`GradientResult` / :class:`RiskComparison`
  —— 带消费资格（point / interval）与诊断信息的结果对象。

语义遵循 ``p(t) = p(0) exp(tQ)``（行向量），全程只保存 O(状态数) 级别的
活跃向量与稀疏边，不构造稠密转移矩阵，也不调用稠密矩阵指数。
"""

from .model import TransitionModel, ModelValidationError
from .propagator import SparsePropagator, BudgetExhausted, MemoryGuardError
from .results import ForwardResult, GradientResult, RiskComparison, Observation

__all__ = [
    "TransitionModel",
    "ModelValidationError",
    "SparsePropagator",
    "BudgetExhausted",
    "MemoryGuardError",
    "ForwardResult",
    "GradientResult",
    "RiskComparison",
    "Observation",
]
