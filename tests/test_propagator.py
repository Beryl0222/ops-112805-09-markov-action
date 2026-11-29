"""传播算子的正式测试套件（unittest，可 `python -m unittest discover` 运行）。

对照真值使用 scipy 稠密矩阵指数与其 Frechet 方向导数，仅在小规模
测试中作为参考实现；算子自身路径始终走稀疏均匀化。
"""

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet

from ctmc_prop import (
    TransitionModel,
    ModelValidationError,
    SparsePropagator,
    BudgetExhausted,
    MemoryGuardError,
    Observation,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "cases.json"


def load_case():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def build_case(overrides=None):
    d = load_case()
    params = dict(d["params"])
    if overrides:
        params.update(overrides)
    model = TransitionModel(d["states"], d["rates"], params)
    return d, model


class ModelValidationTest(unittest.TestCase):
    def test_duplicate_state_rejected(self):
        d = load_case()
        with self.assertRaises(ModelValidationError):
            TransitionModel(d["states"] + ["fog"], d["rates"], d["params"])

    def test_unknown_state_and_param_rejected(self):
        d = load_case()
        bad_edge = ["x", "clear", "nowhere", "front", 1.0]
        with self.assertRaises(ModelValidationError):
            TransitionModel(d["states"], d["rates"] + [bad_edge], d["params"])
        bad_edge2 = ["x", "clear", "fog", "ghost", 1.0]
        with self.assertRaises(ModelValidationError):
            TransitionModel(d["states"], d["rates"] + [bad_edge2], d["params"])

    def test_nonpositive_multiplier_and_param_rejected(self):
        d = load_case()
        with self.assertRaises(ModelValidationError):
            TransitionModel(
                d["states"],
                d["rates"] + [["z", "clear", "fog", "front", 0.0]],
                d["params"],
            )
        with self.assertRaises(ModelValidationError):
            TransitionModel(d["states"], d["rates"], {**d["params"], "front": -1})

    def test_initial_distribution_validated(self):
        _, model = build_case()
        with self.assertRaises(ModelValidationError):
            model.validate_initial([0.5, 0.5, 0, 0, 0.1])  # 和不为 1
        with self.assertRaises(ModelValidationError):
            model.validate_initial([1, 0, 0, 0])  # 长度不对
        with self.assertRaises(ModelValidationError):
            model.validate_initial([1.2, -0.2, 0, 0, 0])  # 含负值
        p = model.validate_initial([0.8, 0.2, 0, 0, 0])
        self.assertAlmostEqual(float(p.sum()), 1.0)

    def test_duplicate_edges_aggregate(self):
        # 同 (起,终) 两条边的速率应在 Q 中求和。
        states = ["A", "B"]
        rates = [
            ("e1", "A", "B", "p", 1.0),
            ("e2", "A", "B", "p", 2.0),
        ]
        m = TransitionModel(states, rates, {"p": 0.5})
        q = m.build_generator()[0].toarray()
        self.assertAlmostEqual(q[0, 1], 1.5)  # (1+2) * 0.5
        self.assertAlmostEqual(q[0, 0], -1.5)
        self.assertAlmostEqual(q[1, 1], 0.0)  # B 为吸收态

    def test_self_loop_is_neutral(self):
        states = ["A", "B"]
        rates = [("e1", "A", "A", "p", 1.0), ("e2", "A", "B", "q", 1.0)]
        m = TransitionModel(states, rates, {"p": 3.0, "q": 1.0})
        q = m.build_generator()[0].toarray()
        self.assertAlmostEqual(q[0, 0], -1.0)  # 自环不贡献流出
        self.assertAlmostEqual(q[0, 1], 1.0)


class ForwardTest(unittest.TestCase):
    def setUp(self):
        self.d, self.model = build_case()
        self.prop = SparsePropagator(self.model, self.d["initial"])
        self.q_dense = self.model.build_generator()[0].toarray()

    def reference(self, t):
        return np.asarray(self.d["initial"]) @ expm(t * self.q_dense)

    def test_matches_matrix_exponential_and_intervals_cover(self):
        for t in (0.0, 0.25, 1.0, 11.0):
            ref = self.reference(t)
            res = self.prop.forward(t, steps_budget=500, atol=1e-11)
            self.assertEqual(res.kind, "point")
            np.testing.assert_allclose(res.probs, ref, atol=1e-9)
            self.assertTrue(np.all(res.lower <= ref + 1e-12))
            self.assertTrue(np.all(ref <= res.upper + 1e-12))

    def test_nonnegativity_and_mass_conservation(self):
        for budget in (0, 1, 2, 5, 50):
            res = self.prop.forward(1.0, steps_budget=budget, atol=None)
            self.assertTrue(np.all(res.probs >= 0))
            self.assertLessEqual(res.probs.sum(), 1.0 + 1e-12)
            self.assertGreaterEqual(res.mass_deficit, -1e-12)

    def test_zero_time_is_exact(self):
        res = self.prop.forward(0.0, atol=1e-12)
        self.assertEqual(res.kind, "point")
        np.testing.assert_array_equal(res.probs, self.d["initial"])
        self.assertEqual(res.tail_bound, 0.0)
        np.testing.assert_array_equal(res.lower, res.upper)

    def test_budget_exhaustion_degrades_to_interval(self):
        res = self.prop.forward(11.0, steps_budget=2, atol=1e-12)
        ref = self.reference(11.0)
        self.assertEqual(res.kind, "interval")
        self.assertIsNone(res.point_estimate)
        self.assertGreater(res.tail_bound, 1e-12)
        self.assertTrue(np.all(res.lower <= ref + 1e-15))
        self.assertTrue(np.all(ref <= res.upper + 1e-15))

    def test_strict_mode_raises_on_budget_exhaustion(self):
        with self.assertRaises(BudgetExhausted):
            self.prop.forward(11.0, steps_budget=2, atol=1e-12, strict=True)
        # 预算足够时 strict 不影响正常 point 交付。
        res = self.prop.forward(0.25, steps_budget=50, atol=1e-9, strict=True)
        self.assertEqual(res.kind, "point")

    def test_absorbing_and_unreachable_states(self):
        names = self.d["states"]
        iso = names.index("isolated")
        res = self.prop.forward(11.0, steps_budget=300, atol=1e-10)
        # isolated 结构不可达，概率与区间都精确为 0，余量未被塞给它。
        self.assertEqual(res.probs[iso], 0.0)
        self.assertEqual(res.interval_for(iso), (0.0, 0.0))
        self.assertIn(iso, res.unreachable)
        # absorbed 是吸收态，质量只增不减且不会被注入截断余量。
        ab = names.index("absorbed")
        ref = self.reference(11.0)
        self.assertLessEqual(res.upper[ab], ref[ab] + res.tail_bound + 1e-15)
        self.assertIn(ab, res.absorbing)

    def test_target_subset_interval_is_summation_of_state_intervals(self):
        res = self.prop.forward(1.0, targets=("clear", "storm"),
                                steps_budget=10, atol=1e-12)
        ci, si = self.d["states"].index("clear"), self.d["states"].index("storm")
        lo = res.lower[ci] + res.lower[si]
        hi = res.upper[ci] + res.upper[si]
        self.assertAlmostEqual(res.target_interval[0], lo, places=14)
        self.assertAlmostEqual(res.target_interval[1], hi, places=14)

    def test_reachability_distinguishes_zero_rate_gating(self):
        states = ["A", "B", "C", "D"]
        rates = [
            ("e1", "A", "B", "p1", 1.0),
            ("e2", "B", "C", "p2", 1.0),
            ("e3", "C", "D", "p3", 1.0),
        ]
        m = TransitionModel(states, rates, {"p1": 1.0, "p2": 0.0, "p3": 0.5})
        prop = SparsePropagator(m, [1.0, 0, 0, 0])
        diag = prop.diagnostics()
        self.assertEqual(set(diag["zero_rate_gated"]), {"C", "D"})
        self.assertEqual(diag["zero_rate_gated"]["C"], ("p2",))
        self.assertEqual(diag["zero_rate_gated"]["D"], ("p2",))  # 上游门控
        # 门控状态在任意时刻的质量与区间都精确为 0。
        res = prop.forward(3.0, targets=("C", "D"), steps_budget=200, atol=1e-10)
        self.assertEqual(res.target_mass, 0.0)
        self.assertEqual(res.target_interval, (0.0, 0.0))
        # 打开 p2 后变为可达，门控诊断清空。
        m.set_params({"p2": 0.7})
        self.assertEqual(prop.diagnostics()["zero_rate_gated"], {})


class GradientTest(unittest.TestCase):
    def setUp(self):
        self.d, self.model = build_case()
        self.prop = SparsePropagator(self.model, self.d["initial"])
        self.obs = [
            Observation(0.25, ("storm",), -2.0),
            Observation(11.0, ("absorbed",), 4.0),
            Observation(11.0, ("isolated",), 5.0),
            Observation(0.0, ("clear", "fog"), 1.0),
        ]

    def analytic_gradient(self):
        """用 expm_frechet 计算机器精度的解析方向导数作真值。"""
        m = self.model
        q = m.build_generator()[0].toarray()
        p0 = np.asarray(self.d["initial"])
        grad = {pid: 0.0 for pid in m.param_ids}
        for o in self.obs:
            idx = [self.d["states"].index(s) for s in o.targets]
            w = np.zeros(m.n)
            w[idx] = o.weight
            for j, pid in enumerate(m.param_ids):
                bmat = np.zeros_like(q)
                for k in range(len(m.edge_ids)):
                    if m.edge_param[k] != j or m.self_loop_mask[k]:
                        continue
                    s, dd, c = m.edge_src[k], m.edge_dst[k], m.edge_mult[k]
                    bmat[s, dd] += c
                    bmat[s, s] -= c
                frechet = expm_frechet(o.time * q, o.time * bmat,
                                       compute_expm=False)
                grad[pid] += float(p0 @ frechet @ w)
        return grad

    def test_adjoint_matches_frechet_and_bounds_hold(self):
        g = self.prop.gradient(
            self.obs, steps_budget=500, forward_atol=1e-12, gradient_atol=1e-12
        )
        self.assertTrue(g.handed)
        ref = self.analytic_gradient()
        for pid in self.model.param_ids:
            err = abs(g.gradients[pid] - ref[pid])
            self.assertLessEqual(err, g.error_bounds[pid] + 1e-11, pid)
            self.assertLess(err, 1e-9)

    def test_zero_rate_param_has_one_sided_gradient(self):
        # recovery 当前为 0：导数仍按非负单侧方向交付且有数值依据。
        g = self.prop.gradient(
            self.obs, steps_budget=500, forward_atol=1e-12, gradient_atol=1e-6
        )
        self.assertIn("recovery", g.updatable_params)
        self.assertIsNotNone(g.gradient_for("recovery"))
        self.assertIsNone(g.gradient_for("nonexistent"))

    def test_shared_param_couples_outflow_and_inflow(self):
        m = self.model
        j = m.param_index["front"]
        bmat = np.zeros((m.n, m.n))
        for k in range(len(m.edge_ids)):
            if m.edge_param[k] != j or m.self_loop_mask[k]:
                continue
            s, d, c = m.edge_src[k], m.edge_dst[k], m.edge_mult[k]
            bmat[s, d] += c
            bmat[s, s] -= c
        # front 同时驱动 clear->fog(+1) 与 fog->storm(+0.5) 及其对角流出。
        self.assertAlmostEqual(bmat[0, 1], 1.0)
        self.assertAlmostEqual(bmat[0, 0], -1.0)
        self.assertAlmostEqual(bmat[1, 2], 0.5)
        self.assertAlmostEqual(bmat[1, 1], -0.5)

    def test_gradient_handover_stops_when_forward_only_interval(self):
        g = self.prop.gradient(
            self.obs, steps_budget=2, forward_atol=1e-12, gradient_atol=1e-9
        )
        self.assertFalse(g.handed)
        self.assertEqual(g.gradients, {})
        self.assertIsInstance(g.reason, str)
        self.assertIn("interval", g.reason)

    def test_per_param_certification(self):
        # 宽松 gradient_atol：部分参数可能未达门槛，标记必须逐参数给出。
        g = self.prop.gradient(
            self.obs, steps_budget=80, forward_atol=1e-9, gradient_atol=1e-30
        )
        self.assertTrue(g.handed)  # 前向达 point，梯度正常交接
        self.assertTrue(all(isinstance(v, bool) for v in g.certified.values()))
        self.assertEqual(g.updatable_params, frozenset())


class RiskComparisonTest(unittest.TestCase):
    def setUp(self):
        self.d, self.model = build_case()
        self.prop = SparsePropagator(self.model, self.d["initial"])

    def test_separated_intervals_are_comparable(self):
        c = self.prop.compare_risk(11.0, "absorbed", "isolated",
                                   steps_budget=200, atol=1e-10)
        self.assertTrue(c.comparable)
        self.assertEqual(c.kind, "point")
        lo, hi = c.difference_interval
        self.assertLessEqual(lo, c.difference <= hi)

    def test_overlapping_intervals_not_comparable(self):
        c = self.prop.compare_risk(11.0, "absorbed", "isolated",
                                   steps_budget=1, atol=1e-12)
        self.assertFalse(c.comparable)
        self.assertEqual(c.kind, "none")

    def test_touching_intervals_not_claimed_comparable(self):
        # 预算恰好让两区间在 0 边界相切时，不得声称可比较。
        c = self.prop.compare_risk(11.0, "absorbed", "isolated",
                                   steps_budget=2, atol=1e-12)
        if c.comparable:
            lo_a, hi_a = c.interval_a
            lo_b, hi_b = c.interval_b
            self.assertTrue(hi_a < lo_b or hi_b < lo_a)


class LargeScaleSparseTest(unittest.TestCase):
    def test_no_dense_n_squared_allocation(self):
        rng = np.random.default_rng(1)
        n, n_edges, n_par = 5000, 20000, 50  # 缩规模以控制 CI 时长
        states = [f"s{i}" for i in range(n)]
        pids = [f"r{j}" for j in range(n_par)]
        params = {p: float(rng.uniform(0, 2)) for p in pids}
        params["r0"] = 0.0
        src = rng.integers(0, n, n_edges)
        dst = rng.integers(0, n, n_edges)
        ep = rng.integers(0, n_par, n_edges)
        rates = [
            (f"e{k}", f"s{src[k]}", f"s{dst[k]}", pids[ep[k]],
             float(rng.uniform(0.5, 1.5)))
            for k in range(n_edges) if src[k] != dst[k]
        ]
        p0 = np.zeros(n)
        p0[0] = 1.0
        model = TransitionModel(states, rates, params)
        # 16 MiB 足够容纳历史向量，但若出现 n*n 稠密分配（约 200 MiB）必爆。
        prop = SparsePropagator(model, p0, memory_bytes=1 << 24)

        res = prop.forward(2.0, targets=(1, 2, n - 1),
                           steps_budget=120, atol=1e-7)
        self.assertEqual(res.kind, "point")
        self.assertTrue(np.all(res.probs >= 0))
        self.assertLessEqual(res.probs.sum(), 1.0 + 1e-12)
        self.assertLessEqual(res.steps_used, 120)

        obs = [Observation(1.0, (1, 2), 1.5), Observation(2.0, (3,), -0.7)]
        g = prop.gradient(obs, steps_budget=120, forward_atol=1e-7,
                          gradient_atol=1e-6)
        self.assertTrue(g.handed)
        self.assertEqual(set(g.certified), set(pids))

        # 内存守卫：极小上限应显式报错而非静默分配。
        tiny = SparsePropagator(model, p0, memory_bytes=64)
        with self.assertRaises(MemoryGuardError):
            tiny.gradient(obs, steps_budget=120, forward_atol=1e-7)


if __name__ == "__main__":
    unittest.main()
