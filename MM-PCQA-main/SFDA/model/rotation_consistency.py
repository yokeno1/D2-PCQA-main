"""
rotation_consistency.py —— 旋转一致性分数（基于标量质量分数）

实现 method.tex Sec. Rotation Consistency Branch：
    C_rot(x_i) = clip_{[0,1]}( 1 - Std_i / (L/2) )        Eq.(rot_consistency_score)

其中 M 个随机旋转视图 + 原图共 M+1 个版本 {x^(0..M)}，每个版本只取**标量质量分**
ỹ^(r)；Std_i 为跨视图分数的总体标准差，L 为质量标尺范围（MOS 归一到 [0,1] 时 L=1）。

旋转一致性只用于可靠集筛选（不传播梯度）：
    先由失真排序门 g(x_i)=1 保留候选，再在候选内按 C_rot 降序取
    ceil(gamma(e)|S|) 个样本构造可靠集 S_e。C_rot 不进入 L_intra/L_inter
    作为样本权重。
"""

import torch


# ============================================================
# 1) 基础工具
# ============================================================
def _check_scores_list(scores_list):
    """校验每个元素为 (B,)，返回 batch 大小 B。"""
    assert len(scores_list) >= 2, "scores_list 至少需要 2 个视图"
    B = scores_list[0].size(0)
    for s in scores_list:
        assert s.dim() == 1, f"each score must be (B,), got {tuple(s.shape)}"
        assert s.size(0) == B, "all views must share the same batch size"
    return B


def score_std(scores_list):
    """跨视图预测分数的总体标准差 Std_i，逐样本 (B,)。"""
    _check_scores_list(scores_list)
    stacked = torch.stack(scores_list, dim=0)          # (M+1, B)
    mean = stacked.mean(dim=0)                         # (B,)
    var = ((stacked - mean) ** 2).mean(dim=0)          # 除以 (M+1)，总体方差
    return torch.sqrt(var + 1e-12)


# ============================================================
# 2) 一致性分数 C_rot
# ============================================================
def rotation_consistency_score(scores_list, L=1.0):
    """C_rot(x_i) = 1 - Std_i / (L/2)，归一化到 [0, 1]。

    L : 质量标尺范围（SJTU/WPC 的 MOS 在 [0,1] 时 L=1.0）。
        Std_i ∈ [0, L/2]（若分数落在 [0,L] 内），故 C_rot ∈ [0,1]。
    """
    std = score_std(scores_list)                       # (B,)
    return (1.0 - std / (0.5 * L)).clamp(0.0, 1.0)     # (B,)
