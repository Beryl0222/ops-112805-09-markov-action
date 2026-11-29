# 离散状态连续时间模型的交换数据与稀疏传播算子

本项目保存可独立交换的合成张量、相关资料，以及一个可导入的 CPU 稀疏
传播算子 `ctmc_prop`。输入字段含义见 [交换约定](exchange.md)，参考输入
位于 `examples/cases.json`。

使用 Python 3.11.2。安装固定依赖后可查看参考输入并运行全部测试：

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

## 算子概览

`ctmc_prop` 实现连续时间马尔可夫链语义 `p(t) = p(0) exp(tQ)`（行向量），
全程只保存稀疏边与 O(状态数) 活跃向量，**不构造 n×n 稠密矩阵，也不调用
稠密矩阵指数**：

| 模块 | 职责 |
| --- | --- |
| `ctmc_prop.model.TransitionModel` | 登记状态、跃迁边（允许重复边/多观测复用速率）与参数身份，缓存稀疏 Q/P，给出吸收态与可达性诊断 |
| `ctmc_prop.propagator.SparsePropagator` | 均匀化稀疏前向、保守误差界、point/interval 资格门控、风险对比、伴随法参数灵敏度 |
| `ctmc_prop.poisson` | 对数空间泊松 pmf 与完整无限尾（CDF 法，深尾下仍为合法上界） |
| `ctmc_prop.results` | 结果对象与 `point` / `interval` / `none` 消费资格 |

### 前向与误差资格

均匀化展开 `exp(tQ) = e^{-λ} Σ_k λ^k/k! P^k`，截断到 k=K 的 1-范数误差
严格不超过完整泊松尾 `Pr(N ≥ K+1)`：

* 近似分布逐项**非负**、总质量 ≤ 1；截断余量只体现在区间宽度里，
  **绝不重新归一化，也不注入吸收态**；
* 尾界 ≤ 请求 `atol` 才标记 `point`（可当点估计），否则只交付
  `interval`，`ForwardResult.point_estimate` 返回 `None`；
* 结构不可达与零速率门控状态的真实概率恒为 0，区间严格钉成 `[0, 0]`；
* 零时间、零速率系统（θ=0）、无出边吸收态走精确路径；
* `strict=True` 时预算耗尽直接抛 `BudgetExhausted`，否则降级为区间。

### 不可达 vs 零速率门控

`diagnostics()` / `ForwardResult` 分别给出：

* `unreachable`：拓扑图上不存在任何路径（与参数取值无关）；
* `zero_rate_gated`：拓扑可达但当前被取值为 0 的参数封住，并列出阻塞
  参数身份（含沿路径传播的上游零速率参数），便于决定调整哪个共享参数；
* `absorbing`：无出边登记的状态（结构属性）。

### 灵敏度（共享参数联动）

`SparsePropagator.gradient()` 对一组观测（不同时间、不同状态子集、任意
标量权重）用冻结均匀化率的伴随法计算加权和对各速率参数的梯度：

* 每条边按其**参数身份**聚合，对角流出（−倍率）与对应流入（+倍率）共享
  同一参数，天然联动，不会被当成独立可训量；
* 零速率参数按允许非负方向给出单侧导数；
* 每个参数单独给绝对误差界，仅累计界 ≤ `gradient_atol` 的参数标记
  `certified=True`（`updatable_params` 即更新有数值依据的参数集合）；
* **请求级门控**：任一涉及时刻的前向只证明到 `interval` 时，
  `handed=False` 且不交接任何梯度（仅证明前向精度时停止梯度交接）。

### 风险对比

`compare_risk()` 用两个状态的保守概率区间判定：仅在区间**严格**不相交
（边界相切不算）时返回 `comparable=True`，并区分 `point` / `interval`
资格；区间重叠或相切时明确报告当前预算下无法比较。

## 最小示例

```python
import json
from ctmc_prop import TransitionModel, SparsePropagator, Observation

d = json.load(open("examples/cases.json"))
model = TransitionModel(d["states"], d["rates"], d["params"])
prop = SparsePropagator(model, d["initial"])

# 前向：目标子集质量 + 保守区间 + 消费资格
res = prop.forward(11.0, targets=("absorbed",),
                   steps_budget=d["budgets"][1]["steps"],
                   atol=d["budgets"][1]["forward_atol"])
print(res.kind, res.target_mass, res.target_interval)  # point / interval
print(prop.diagnostics())  # 吸收态、不可达、零速率门控

# 多观测加权和对共享速率参数的灵敏度
obs = model.make_observations(d["observations"])
g = prop.gradient(obs,
                  steps_budget=d["budgets"][1]["steps"],
                  forward_atol=d["budgets"][1]["forward_atol"],
                  gradient_atol=1e-6)  # 放宽梯度门槛以认证全部参数
if g.handed:
    print(g.updatable_params, g.error_bounds)
# 若沿用资料里更严的 gradient_atol=1e-8，梯度仍交接（handed=True），
# 但误差界未达门槛的参数不进入 updatable_params——两级门控相互独立。
```

## 大规模保证

`tests/test_propagator.py` 中的大规模用例（5 千状态 / 2 万边，内存上限
16 MiB）验证峰值内存远低于任何 n×n 稠密方案；5 万状态 / 20 万边的手工
基准（见开发期脚本）峰值约 80 MiB，而同规模稠密矩阵指数需要约 20 GB。
`memory_bytes` 超限时抛 `MemoryGuardError`，而非静默分配。
