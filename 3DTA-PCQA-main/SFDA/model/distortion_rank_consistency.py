"""
distortion_rank_consistency.py —— 失真排序分支（二值可靠性门 + 失真排序损失）

对应 method.tex:

  Sec. Distortion-Ranking Reliability Gate:
      d_i = ỹ_i^{t(0)} - ỹ_i^{t(2)}                 (原图 - 强失真)，Eq.(rank_drop)
      g(x_i) = 1[ d_i >= 0 ] ∈ {0,1}                Eq.(rank_gate)
    门由**当前目标模型**评估，仅作二值筛选（不提供分级分数）。

  Sec. Intra-content Representation Learning:
      ẑ = z / ||z||_2
      Δ_i^w = ||ẑ_i - ẑ_i^w||_2,  Δ_i^s = ||ẑ_i - ẑ_i^s||_2   Eq.(rank_distance)
      P_i = sigmoid(Δ_i^s - Δ_i^w)                            Eq.(rank_prob)
      L_intra = (1/|B|) Σ_{i∈B} [-log P_i]                    Eq.(rank_consistency_loss)
      实现上用 -log sigmoid(Δ_s - Δ_w) = softplus(Δ_w - Δ_s)，数值稳定。
      该损失对 mini-batch 内样本等权平均，不使用 C_rot 或 softmax 权重。

  Sec. 扰动类型选择（Distortion-Ranking Reliability Gate 开头）:
      τ_i* = argmax_τ | f^s(P_τ(x;σ1)) - f^s(P_τ(x;σ2)) |      Eq.(perturb_selection)
    只依赖**固定源模型 f^s**，逐样本算一次后全局复用（预处理阶段）。

关键实现约定:
  · 门比较的是 (原图, 强失真) 这一对，与 Eq.(rank_gate) 一致；
    （弱失真视图只用于 L_intra，不参与门。）
  · L_intra 在**投影空间**上、对 **L2 归一化**特征计算欧氏距离，使排序目标
    不会被“整体放大特征范数”平凡地降低；
  · 扰动类型选择是离散决策，预测全部 detach，不传播梯度。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1) 二值可靠性门（无梯度，用于构造顺序一致子集 S(e)）
# ============================================================
def distortion_drop(y_orig, y_strong):
    """d_i = ỹ^(0) - ỹ^(2)。正数表示原图被预测得比强失真版本更好。"""
    assert y_orig.dim() == 1 and y_strong.shape == y_orig.shape, \
        f"expect (B,) scores, got {tuple(y_orig.shape)} / {tuple(y_strong.shape)}"
    return y_orig - y_strong


def distortion_gate(y_orig, y_strong):
    """g = 1[ ỹ^(0) >= ỹ^(2) ]，Eq.(rank_gate)。

    y_orig   : (B,) 原图（第 0 级）的标量质量分
    y_strong : (B,) 强失真视图（第 2 级）的标量质量分
    return   : (B,) bool
    """
    return distortion_drop(y_orig, y_strong) >= 0


# ============================================================
# 2) 失真排序损失（归一化投影空间距离 → sigmoid → BCE）
# ============================================================
def distortion_ranking_prob(z_orig, z_weak, z_strong, eps=1e-8):
    """P_i = sigmoid(Δ_s - Δ_w)，Δ = ||ẑ - ẑ^·||_2，ẑ = z/||z||_2。

    return: (P (B,), d_w (B,), d_s (B,))
    """
    z_orig = F.normalize(z_orig, dim=-1, eps=eps)
    z_weak = F.normalize(z_weak, dim=-1, eps=eps)
    z_strong = F.normalize(z_strong, dim=-1, eps=eps)

    d_w = (z_orig - z_weak).norm(dim=-1)               # Δ_i^w
    d_s = (z_orig - z_strong).norm(dim=-1)             # Δ_i^s
    P = torch.sigmoid(d_s - d_w)                       # P_i
    return P, d_w, d_s


def distortion_ranking_loss(z_orig, z_weak, z_strong,
                            reduction="mean", eps=1e-8):
    """L_intra = (1/|B|) Σ[-log P_i] = (1/|B|) Σ softplus(Δ_w - Δ_s)。

    按论文式 (rank_consistency_loss)，对 batch 内样本等权平均；
    C_rot 只用于可靠集筛选，不参与损失加权。
    reduction : "mean" | "none"
    """
    P, d_w, d_s = distortion_ranking_prob(
        z_orig, z_weak, z_strong, eps=eps)
    per_sample = F.softplus(d_w - d_s)                 # = -log sigmoid(d_s - d_w)
    if reduction == "none":
        return per_sample, P, d_w, d_s

    return per_sample.mean(), P, d_w, d_s


class DistortionRankingLoss(nn.Module):
    """内容内排序损失 L_intra（Eq. rank_distance / rank_prob / rank_consistency_loss）。

    forward(z_orig, z_weak, z_strong) -> dict

    返回:
        loss_rank      : batch 等权平均的 L_intra
        P, d_w, d_s    : 逐样本概率与距离
    """

    def forward(self, z_orig, z_weak, z_strong):
        per_sample, P, d_w, d_s = distortion_ranking_loss(
            z_orig, z_weak, z_strong, reduction="none")
        loss_rank = per_sample.mean()

        return {
            "loss_rank": loss_rank,
            "P": P,
            "d_w": d_w,
            "d_s": d_s,
        }


# ============================================================
# 3) 扰动类型选择（模型预测质量引导，只用固定源模型 f^s）
# ============================================================
def _predict_scalar(model, x):
    """返回质量回归头 R(G(x)) 的标量预测 (B,)。

    3DTA 的输入是单个 patch 张量；为了与 MM-PCQA 共用同一接口，也允许
    传入 ``(image, patch)`` 这样的元组，由模型自行解包。
    """
    if isinstance(x, (tuple, list)):
        score, _ = model(*x)
    else:
        score, _ = model(x)
    return score


def select_perturbation_type(source_model, weak_views, strong_views):
    """Eq.(perturb_selection)：在候选扰动类型集合 T 上逐样本选信息量最大的一类。

    参数
        source_model : 固定的源模型 f^s（不参与梯度）
        weak_views   : 长度为 |T| 的序列，第 τ 项为弱扰动视图 (B, ...)
        strong_views : 长度为 |T| 的序列，第 τ 项为强扰动视图 (B, ...)

    返回
        (B,) LongTensor，元素为所选扰动类型在序列中的下标 τ_i*。

    该选择是离散决策，所有预测都在 no_grad 下完成，不传播梯度；调用方只需在
    适配开始前执行一次并缓存结果。
    """
    if len(weak_views) != len(strong_views) or len(weak_views) == 0:
        raise ValueError("weak_views and strong_views must be non-empty and aligned")

    with torch.no_grad():
        diffs = torch.stack([
            (_predict_scalar(source_model, weak)
             - _predict_scalar(source_model, strong)).abs()
            for weak, strong in zip(weak_views, strong_views)
        ], dim=0)                                      # (|T|, B)
    return diffs.argmax(dim=0)                         # (B,) τ_i*
