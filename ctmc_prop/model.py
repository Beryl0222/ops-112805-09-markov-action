"""跃迁模型：边登记、速率参数身份与可达性诊断。

边按交换资料定义为 ``[边ID, 起点, 终点, 参数ID, 正倍率]``：

* 允许同一 (起点, 终点) 重复登记，有效速率为各边
  ``倍率 * 参数当前值`` 之和；允许多条边/多个观测复用同一参数；
* 未登记边禁止（不存在于登记集合的跃迁一律视为 0）；
* 参数取 0 是合法的零速率，对应导数按允许非负方向取单侧值；
* 出边为空的状态为吸收态（结构属性，与参数当前取值无关）。
"""

from collections import deque
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy import sparse

from .results import Observation


class ModelValidationError(ValueError):
    """资料不满足交换约定时抛出。"""


class TransitionModel:
    """持有状态表、跃迁边与速率参数身份的不可变拓扑 + 可变参数容器。

    参数
    ----
    states:
        状态 id 序列（顺序即索引；孤立状态也必须显式登记）。
    rates:
        边序列，每条为 ``[边ID, 起点, 终点, 参数ID, 正倍率]``。
    params:
        参数 id -> 当前非负取值。每条边引用的参数都必须出现。
    name:
        可选模型名（诊断用）。
    """

    def __init__(
        self,
        states: Sequence,
        rates: Sequence[Sequence],
        params: Mapping,
        name: str = "model",
    ):
        self.name = name
        self.states = tuple(states)
        if len(set(self.states)) != len(self.states):
            raise ModelValidationError("状态 id 存在重复")
        self.n = len(self.states)
        if self.n == 0:
            raise ModelValidationError("至少需要一个状态")
        self.index = {s: i for i, s in enumerate(self.states)}

        self.param_ids = tuple(params.keys())
        if len(set(self.param_ids)) != len(self.param_ids):
            raise ModelValidationError("参数 id 存在重复")
        self.param_index = {p: j for j, p in enumerate(self.param_ids)}
        values = np.asarray(list(params.values()), dtype=np.float64)
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ModelValidationError("速率参数必须为有限非负值")
        self._param_values = values.copy()

        edge_ids = []
        src = []
        dst = []
        pid = []
        mult = []
        seen_edge_ids = set()
        for row in rates:
            if len(row) != 5:
                raise ModelValidationError(f"边定义长度应为 5：{row!r}")
            eid, s, d, p, m = row
            if eid in seen_edge_ids:
                raise ModelValidationError(f"边 id 重复：{eid!r}")
            seen_edge_ids.add(eid)
            if s not in self.index or d not in self.index:
                raise ModelValidationError(f"边 {eid!r} 引用了未登记状态")
            if p not in self.param_index:
                raise ModelValidationError(f"边 {eid!r} 引用了未登记参数 {p!r}")
            if not np.isfinite(m) or m <= 0:
                raise ModelValidationError(f"边 {eid!r} 的倍率必须为正数")
            edge_ids.append(eid)
            src.append(self.index[s])
            dst.append(self.index[d])
            pid.append(self.param_index[p])
            mult.append(float(m))

        self.edge_ids = tuple(edge_ids)
        self.edge_src = np.asarray(src, dtype=np.int64)
        self.edge_dst = np.asarray(dst, dtype=np.int64)
        self.edge_param = np.asarray(pid, dtype=np.int64)
        self.edge_mult = np.asarray(mult, dtype=np.float64)
        # 自环不改变状态，对 Q 无贡献；登记保留但传播时剔除。
        self.self_loop_mask = self.edge_src == self.edge_dst

        # 吸收态：没有任何出边登记（自环不算出边）。
        has_out = np.zeros(self.n, dtype=bool)
        nonself = ~self.self_loop_mask
        has_out[np.unique(self.edge_src[nonself])] = True
        self.absorbing = frozenset(int(i) for i in np.flatnonzero(~has_out))

        self._version = 0
        self._q_cache = None  # (version, Q_csr, outflow, theta)

    # ------------------------------------------------------------------ #
    # 参数管理
    # ------------------------------------------------------------------ #
    @property
    def param_values(self) -> np.ndarray:
        """参数当前值的副本（按 param_ids 顺序）。"""
        return self._param_values.copy()

    def get_param(self, param) -> float:
        return float(self._param_values[self.param_index[param]])

    def set_params(self, updates: Mapping) -> None:
        """更新一个或多个速率参数（非负有限值），并使稀疏 Q 缓存失效。"""
        idx = []
        val = []
        for p, v in updates.items():
            if p not in self.param_index:
                raise ModelValidationError(f"未登记参数 {p!r}")
            v = float(v)
            if not np.isfinite(v) or v < 0:
                raise ModelValidationError(f"参数 {p!r} 必须为有限非负值")
            idx.append(self.param_index[p])
            val.append(v)
        if idx:
            self._param_values[np.asarray(idx)] = val
            self._version += 1

    @property
    def version(self) -> int:
        """参数版本号：每次 set_params 递增，用于 Q 缓存与复用判定。"""
        return self._version

    def edge_rates(self) -> np.ndarray:
        """每条边的当前有效速率 ``倍率 * 参数值``（含自环）。"""
        return self.edge_mult * self._param_values[self.edge_param]

    # ------------------------------------------------------------------ #
    # 稀疏生成元
    # ------------------------------------------------------------------ #
    def build_generator(self):
        """构造并缓存行方向稀疏生成元 Q（CSR）。

        重复 (i,j) 边的速率先求和再入矩阵；对角元由负的行流出填充，
        保证行和为 0。返回 ``(Q_csr, outflow, theta)``，
        其中 ``theta = max_i 流出``，全零系统时 theta = 0。
        """
        if self._q_cache is not None and self._q_cache[0] == self._version:
            _, q, outflow, theta = self._q_cache
            return q, outflow, theta

        rates = self.edge_rates()
        keep = ~self.self_loop_mask
        src = self.edge_src[keep]
        dst = self.edge_dst[keep]
        rr = rates[keep]
        # COO 构造自动聚合重复 (i,j)。
        off = sparse.coo_matrix((rr, (src, dst)), shape=(self.n, self.n)).tocsr()
        outflow = np.asarray(off.sum(axis=1)).ravel()
        # Q = off - diag(outflow)，保持稀疏与行和为 0。
        q = off - sparse.diags(outflow, format="csr")
        q.sort_indices()
        theta = float(outflow.max(initial=0.0))
        self._q_cache = (self._version, q, outflow, theta)
        return q, outflow, theta

    def jump_matrix(self):
        """均匀化随机矩阵 ``P = I + Q/theta``（CSR, theta>0 时）。"""
        q, outflow, theta = self.build_generator()
        if theta <= 0.0:
            return None, outflow, 0.0
        p = (q / theta) + sparse.identity(self.n, format="csr")
        # 消除浮点噪声并保证行随机。
        p.data = np.where(p.data < 0, 0.0, p.data)
        row_sums = np.asarray(p.sum(axis=1)).ravel()
        nz = row_sums > 0
        p = p.tocsr()
        # 行归一化（理论上即为 1，这里只做工作精度修正）。
        inv = np.zeros(self.n)
        inv[nz] = 1.0 / row_sums[nz]
        d = sparse.diags(inv, format="csr")
        p = (d @ p).tocsr()
        p.sort_indices()
        return p, outflow, theta

    # ------------------------------------------------------------------ #
    # 可达性诊断：结构不可达 vs 零速率门控
    # ------------------------------------------------------------------ #
    def _topo_csr(self):
        """全登记边（忽略速率、不含自环）的 CSR 邻接，只构造一次。"""
        if getattr(self, "_topo_cache", None) is None:
            keep = ~self.self_loop_mask
            adj = sparse.csr_matrix(
                (
                    np.ones(int(keep.sum()), dtype=np.int8),
                    (self.edge_src[keep], self.edge_dst[keep]),
                ),
                shape=(self.n, self.n),
            )
            self._topo_cache = (adj.indptr.copy(), adj.indices.copy())
        return self._topo_cache

    def _live_csr(self):
        """当前参数取值下正速率边的 CSR 邻接，按参数版本缓存。"""
        if (
            getattr(self, "_live_cache", None) is not None
            and self._live_cache[0] == self._version
        ):
            return self._live_cache[1]
        rates = self.edge_rates()
        keep = (~self.self_loop_mask) & (rates > 0)
        adj = sparse.csr_matrix(
            (
                np.ones(int(keep.sum()), dtype=np.int8),
                (self.edge_src[keep], self.edge_dst[keep]),
            ),
            shape=(self.n, self.n),
        )
        self._live_cache = (self._version, (adj.indptr.copy(), adj.indices.copy()))
        return self._live_cache[1]

    @staticmethod
    def _csr_bfs(start, csr_pair):
        """CSR 邻接上的向量化 BFS，返回可达状态的布尔数组。"""
        indptr, indices = csr_pair
        seen = np.zeros(len(indptr) - 1, dtype=bool)
        frontier = np.fromiter(start, dtype=np.int64, count=len(start))
        seen[frontier] = True
        while frontier.size:
            lo = indptr[frontier]
            hi = indptr[frontier + 1]
            nbrs = np.empty(int((hi - lo).sum()), dtype=np.int64)
            pos = 0
            for a, b in zip(lo, hi):
                cnt = int(b - a)
                nbrs[pos:pos + cnt] = indices[a:b]
                pos += cnt
            fresh = nbrs[~seen[nbrs]]
            if fresh.size == 0:
                break
            seen[fresh] = True
            frontier = np.unique(fresh)
        return seen

    def explain_reachability(self, start_indices: Iterable[int]):
        """从给定起始状态出发解释每个状态的可达性。

        返回 ``(reachable, unreachable, zero_gated)``：

        * **unreachable（结构不可达）**：忽略速率取值、只看登记边的
          拓扑图上都没有路径——任何参数取值下都到不了；
        * **zero_gated（零速率门控）**：拓扑上存在路径，但在当前参数
          取值下所有进入该状态的路径都被取 0 的参数封住；映射给出
          阻塞参数 id 集合，调用方可据此决定调整哪个共享参数；
        * **reachable**：当前取值下存在正速率路径。

        结果按 (参数版本, 起始集合) 缓存：同参数下的重复查询为 O(1) 命中。
        """
        start = frozenset(int(i) for i in start_indices)
        cache = getattr(self, "_reach_cache", None)
        if cache is not None and cache[0] == self._version and cache[1] == start:
            return cache[2]

        topo_seen = self._csr_bfs(start, self._topo_csr())
        live_seen = self._csr_bfs(start, self._live_csr())
        all_idx = np.arange(self.n)
        unreachable = frozenset(int(i) for i in all_idx[~topo_seen])
        gated_mask = topo_seen & (~live_seen)
        gated_idx = all_idx[gated_mask]
        reachable = frozenset(int(i) for i in all_idx[live_seen])

        # 门控参数（含上游零速率沿路径传播）：在拓扑边上做一次 BFS，
        # 用 Python 整数位集记录到达每个状态的路径上出现过的零速率
        # 参数，按位或是 O(边数) 的廉价操作，且参数数无 64 上限。
        rates = self.edge_rates()
        label_ver, labeled_adj = getattr(self, "_label_adj_cache", (-1, None))
        if label_ver != self._version:
            nonself = ~self.self_loop_mask
            keep_idx = np.flatnonzero(nonself)
            s_arr = self.edge_src[keep_idx]
            d_arr = self.edge_dst[keep_idx]
            # -1 表示当前为正速率；否则为参数索引。向量化构造标签。
            lab_arr = np.where(
                rates[keep_idx] > 0,
                np.full(keep_idx.shape, -1, dtype=np.int64),
                self.edge_param[keep_idx].astype(np.int64),
            )
            labeled_adj = [[] for _ in range(self.n)]
            for s, d, lab in zip(s_arr.tolist(), d_arr.tolist(), lab_arr.tolist()):
                labeled_adj[s].append((d, int(lab)))
            self._label_adj_cache = (self._version, labeled_adj)

        blockers = [0] * self.n
        seen_bfs = set(start)
        queue = deque(start)
        while queue:
            u = queue.popleft()
            bu = blockers[u]
            for v, lab in labeled_adj[u]:
                cand = bu | ((1 << lab) if lab >= 0 else 0)
                if v not in seen_bfs or (not live_seen[v] and cand & ~blockers[v]):
                    blockers[v] |= cand
                    if v not in seen_bfs:
                        seen_bfs.add(v)
                        queue.append(v)

        zero_gated = {}
        for t in gated_idx:
            bits = blockers[int(t)]
            zero_gated[int(t)] = frozenset(
                self.param_ids[j]
                for j in range(len(self.param_ids))
                if bits & (1 << j)
            )

        result = (reachable, unreachable, zero_gated)
        self._reach_cache = (self._version, start, result)
        return result

    # ------------------------------------------------------------------ #
    def validate_initial(self, p0) -> np.ndarray:
        """校验起始分布：有限、非负、归一化的行向量。"""
        p = np.asarray(p0, dtype=np.float64)
        if p.shape != (self.n,):
            raise ModelValidationError(
                f"起始分布长度应为 {self.n}，实际 {p.shape}"
            )
        if np.any(~np.isfinite(p)) or np.any(p < 0):
            raise ModelValidationError("起始分布必须为有限非负向量")
        total = float(p.sum())
        if not np.isfinite(total) or abs(total - 1.0) > 1e-10:
            raise ModelValidationError(f"起始分布必须归一化，当前和为 {total!r}")
        if total != 1.0:
            p = p / total  # 工作精度内修正
        return p

    def resolve_targets(self, targets: Optional[Iterable]) -> tuple:
        """把状态 id/索引混合的消费子集解析为索引元组；None 表示全集。"""
        if targets is None:
            return tuple(range(self.n))
        out = []
        for t in targets:
            if isinstance(t, (str, bytes)) or t in self.index:
                out.append(self.index[t])
            else:
                j = int(t)
                if not 0 <= j < self.n:
                    raise ModelValidationError(f"消费状态越界：{t!r}")
                out.append(j)
        if len(set(out)) != len(out):
            raise ModelValidationError("消费状态子集存在重复")
        return tuple(out)

    @staticmethod
    def make_observations(rows: Iterable[Sequence]) -> list:
        """把资料中的观测行 ``[time, [states...], weight]`` 转为对象。"""
        return [Observation(float(r[0]), tuple(r[1]), float(r[2])) for r in rows]
