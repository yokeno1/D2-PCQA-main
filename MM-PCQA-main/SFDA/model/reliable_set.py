"""
reliable_set.py —— 可靠样本集构造、三群划分与分层采样

对应 method.tex:

  1) 二值门先限制候选（Sec. Curriculum-Based Reliable Sample Selection）:
         S(e) = { i : g(x_i^t) = 1 }
  2) 旋转一致性在 S(e) 内排序，按课程学习的动态比例 γ(e) 取 top:
         γ(e) = γ_init + (e-1)·δ,  e ∈ [1, E]             Eq.(gamma_schedule)
         S_e = S 中 C_rot 最高的 ⌈γ(e)|S|⌉ 个样本
     实现中 epoch 从 0 开始，因此 γ(epoch) = γ_init + epoch·δ。
     g=0 的样本无论 C_rot 多高都被排除；不存在绕过失真门的回退选样。

  3) 三群划分（每个 epoch 在 S_e 上做一次，损失在 mini-batch 内计算）:
         G_lo  = { i : rank(ỹ_i) <= ρN }
         G_mid = { i : ρN < rank(ỹ_i) <= (1-ρ)N }          Eq.(groups)
         G_hi  = { i : rank(ỹ_i) > (1-ρ)N }
     其中 N = |S_e|, ρ ∈ (0, 1/3]；三群互不相交且并集为整个可靠集。

  4) μ_k = 整个 G_k 上的预测均值（detach，每 epoch 与分组一起算一次），
     作为对比损失 Eq.(gc) 中序数权重 ν_ik 的参照点。

  5) 分层 mini-batch 采样：每个 batch 尽量按三群规模比例取样，且保证三群都有样本，
     使 Eq.(anchor) 与 Eq.(ord) 在每个 batch 内都可计算。
"""

import math

import torch


# ============================================================
# 1) 课程学习比例 γ(e)
# ============================================================
def gamma_schedule(epoch, gamma_init=0.3, delta=0.1):
    """零基 epoch 下的 γ(e+1) = γ_init + e·δ，即论文 Eq.(gamma_schedule)。

    调用方须保证 γ_init + (E-1)·δ <= 1（见 schedule_is_valid）。
    """
    return gamma_init + epoch * delta


def schedule_is_valid(gamma_init, delta, epochs, tol=1e-9):
    """检查 γ(e) 在 e ∈ [0, E) 上是否始终 <= 1（method.tex 的要求）。"""
    if epochs <= 0:
        return True
    return gamma_init + (epochs - 1) * delta <= 1.0 + tol


# ============================================================
# 2) 两步构造可靠样本集
# ============================================================
def build_reliable_set(c_rot, gate, gamma):
    """G = {i : g=1}；S_e = G 内 C_rot 最高的 ⌈γ|G|⌉ 个样本。

    c_rot : (N,) 旋转一致性分数（越大越可靠）
    gate  : (N,) bool，失真排序二值门
    gamma : 在当前 S 内的选取比例 (0, 1]

    return: (|S_e|,) LongTensor，元素为 dataset 原始索引（可能为空）
    """
    assert c_rot.dim() == 1 and gate.shape == c_rot.shape, \
        f"shape mismatch: c_rot {tuple(c_rot.shape)} vs gate {tuple(gate.shape)}"

    S = torch.nonzero(gate.bool(), as_tuple=False).flatten()
    k = int(math.ceil(float(gamma) * S.numel()))
    if S.numel() == 0 or k <= 0:
        return S.new_empty(0)

    k = min(k, S.numel())
    order = torch.argsort(c_rot[S], descending=True, stable=True)   # C_rot 降序
    return S[order[:k]]


# ============================================================
# 3) 三群划分（G_lo / G_mid / G_hi）与群均值
# ============================================================
def assign_groups(y_hat, H, rho):
    """在可靠集 S_e 上按预测分数排名切出低/中/高质量三群（Eq. groups）。

    y_hat : (N,) 原图预测质量分 ỹ_i
    S_e   : (|S_e|,) 可靠样本索引
    rho   : 极端群占比，0 < ρ <= 1/3

    return: (N,) LongTensor，取值 {-1, 0, 1, 2}：
            -1 = 不在 S_e 内，0 = G_lo，1 = G_mid，2 = G_hi
            三群互不相交且并集为 S_e，划分严格采用 Eq.(groups) 的 1-based 排名。
    """
    assert 0.0 < float(rho) <= 1.0 / 3.0 + 1e-9, \
        f"rho must lie in (0, 1/3], got {rho}"
    if y_hat.dim() != 1:
        raise ValueError(f"y_hat must be 1-D, got shape {tuple(y_hat.shape)}")

    group = torch.full_like(y_hat, fill_value=-1, dtype=torch.long)
    n = int(H.numel())
    if n == 0:
        return group

    order = torch.argsort(y_hat[H], descending=False, stable=True)   # 升序：低质量在前
    sorted_H = H[order]

    # rank 从 1 开始。对整数排名：
    #   |G_lo|  = floor(ρN)
    #   |G_lo|+|G_mid| = floor((1-ρ)N)
    # 因此前 n_lo 个为 lo，其后到 n_mid_end 为 mid，其余为 hi。
    n_lo = int(math.floor(float(rho) * n))
    n_mid_end = int(math.floor((1.0 - float(rho)) * n))
    n_lo = max(0, min(n_lo, n))
    n_mid_end = max(n_lo, min(n_mid_end, n))

    group[sorted_H[:n_lo]] = 0
    group[sorted_H[n_lo:n_mid_end]] = 1
    group[sorted_H[n_mid_end:]] = 2
    return group


def group_means(y_hat, group):
    """μ_k = 整个 G_k 上的预测均值（detach），每 epoch 计算一次。

    y_hat : (N,) 原图预测质量分
    group : (N,) LongTensor ∈ {-1, 0, 1, 2}

    return: (3,) tensor，空群回退到全部可靠样本的均值。
    """
    group = group.detach()
    y = y_hat.detach()
    valid = group >= 0
    if not bool(valid.any()):
        return torch.zeros(3, dtype=y.dtype, device=y.device)
    overall = y[valid].mean()
    mus = []
    for k in range(3):
        sel = group == k
        mus.append(y[sel].mean() if bool(sel.any()) else overall)
    return torch.stack(mus)


# ============================================================
# 4) 三群分层 mini-batch 采样
# ============================================================
class StratifiedBatchSampler(torch.utils.data.Sampler):
    """按 G_lo / G_mid / G_hi 分层产生 mini-batch 的索引采样器。

    每个 batch 的配额按三群规模比例分配：先向下取整，再把剩余名额轮流分配给
    小数部分最大的群（并列时按 batch 序号轮转），因此三群在每个 batch 中都有样本。
    每个 epoch 的 batch 数取
        min(⌊|H|/batch_size⌋, min_k ⌊|H_k| / max_quota_k⌋)，
    从而保证 epoch 内不会重复采样同一样本（各群剩余样本留到后续 epoch）。
    若可靠集本身太小（|H| < batch_size）或任一群为空，则自动退化为普通随机 batch。

    参数
        indices    : (|H|,) 可靠集在 dataset 中的原始索引
        groups     : (|H|,) 与 indices 对齐的群标签 ∈ {0,1,2}
        batch_size : mini-batch 大小
        drop_last  : 退化模式下是否丢弃最后一个不满 batch
        seed       : 随机种子（与 set_epoch 配合，保证每 epoch 不同）
    """

    def __init__(self, indices, groups, batch_size, drop_last=True, seed=0):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        indices = torch.as_tensor(indices, dtype=torch.long)
        groups = torch.as_tensor(groups, dtype=torch.long)
        if indices.numel() != groups.numel():
            raise ValueError("indices and groups must have the same length")

        self.indices = indices
        self.groups = groups
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        self.group_indices = [indices[groups == k] for k in range(3)]
        self.group_sizes = [int(g.numel()) for g in self.group_indices]
        can_stratify = (min(self.group_sizes) >= 1
                        and indices.numel() >= self.batch_size
                        and self.batch_size >= 3)
        self.stratified = can_stratify

        if self.stratified:
            self._init_quotas()
            self.num_batches = self._compute_num_batches()
            if self.num_batches <= 0:                  # 数据量不足以完整分层
                self.stratified = False

        if not self.stratified:
            self.raw = self.base_quotas = None
            self.n_extra = 0
            if self.drop_last:
                self.num_batches = indices.numel() // self.batch_size
            else:
                self.num_batches = int(math.ceil(indices.numel() / self.batch_size))

    # -------- 基础配额：按规模比例取整，每组至少 1 --------
    def _init_quotas(self):
        total = float(sum(self.group_sizes))
        self.raw = [self.batch_size * s / total for s in self.group_sizes]
        base = [max(1, int(math.floor(r))) for r in self.raw]
        while sum(base) > self.batch_size:             # 极端小样本时的保护
            candidates = [k for k in range(3) if base[k] > 1]
            if not candidates:
                break
            j = min(candidates, key=lambda k: self.raw[k] - base[k])
            base[j] -= 1
        self.base_quotas = base
        self.n_extra = self.batch_size - sum(base)

    def _compute_num_batches(self):
        # 每个群最多可能拿到 base+1 个名额，保证 epoch 内不重复采样
        cap = [b + (1 if self.n_extra > 0 else 0) for b in self.base_quotas]
        by_groups = min(s // c for s, c in zip(self.group_sizes, cap) if c > 0)
        by_batch = self.indices.numel() // self.batch_size
        n = min(by_groups, by_batch)
        if not self.drop_last:
            n = max(n, min(by_groups, int(math.ceil(
                self.indices.numel() / self.batch_size))))
        return int(n)

    def _quotas_for(self, batch_idx):
        """第 batch_idx 个 batch 的三群名额：base + 轮转分配的余数。"""
        quotas = list(self.base_quotas)
        if self.n_extra > 0:
            order = sorted(
                range(3),
                key=lambda k: (-(self.raw[k] - self.base_quotas[k]),
                               (k - batch_idx) % 3))
            for k in order[:self.n_extra]:
                quotas[k] += 1
        return quotas

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _generator(self, stream):
        g = torch.Generator()
        g.manual_seed(self.seed + 1_000_003 * self.epoch + 7_919 * stream)
        return g

    def __iter__(self):
        if not self.stratified:
            g = self._generator(0)
            perm = torch.randperm(self.indices.numel(), generator=g).tolist()
            for b in range(self.num_batches):
                pos = perm[b * self.batch_size:(b + 1) * self.batch_size]
                if len(pos) < self.batch_size and self.drop_last:
                    break
                # perm 是可靠集内部的位置，需要映射回 dataset 原始索引；
                # 否则 mini-batch 会错误地使用 0..|S|-1 而不是 S 中的样本。
                yield [int(self.indices[p]) for p in pos]
            return

        # 群内独立打乱；每个群在本 epoch 内按顺序取用（不重复）
        gens = [self._generator(k + 1) for k in range(3)]
        perms = [torch.randperm(s, generator=gens[k]).tolist() if s > 0 else []
                 for k, s in enumerate(self.group_sizes)]
        ptr = [0, 0, 0]
        for b in range(self.num_batches):
            batch = []
            for k, quota in enumerate(self._quotas_for(b)):
                for _ in range(quota):
                    if ptr[k] >= self.group_sizes[k]:   # 防御性兜底
                        break
                    batch.append(int(self.group_indices[k][perms[k][ptr[k]]]))
                    ptr[k] += 1
            if len(batch) == self.batch_size:
                yield batch
            elif not self.drop_last and batch:
                yield batch
            else:
                break

    def __len__(self):
        return self.num_batches
