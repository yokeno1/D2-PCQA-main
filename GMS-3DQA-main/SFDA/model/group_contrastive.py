"""group_contrastive.py —— 序数三群锚点对比损失

对应 main.tex Sec. Inter-content Representation Learning：

  分组 Eq.(groups)（由 reliable_set.assign_groups 在整个可靠集 S_e 上完成）:
      G_lo  = { i : rank(y_tilde_i) <= rho N }
      G_mid = { i : rho N < rank(y_tilde_i) <= (1-rho) N }
      G_hi  = { i : rank(y_tilde_i) > (1-rho) N }

  锚点 Eq.(anchor)（在当前 mini-batch 内计算，不 detach）:
      a_k = z_bar_k / ||z_bar_k||_2,
      z_bar_k = (1/|B_k|) sum_{i in B_k} z_hat_i,  z_hat_i = z_i / ||z_i||_2

  锚点对比 Eq.(gc)（对 mini-batch 内样本等权平均）:
      L_anc = -1/|B| sum_{i in B}
              log [ exp(sim(z_hat_i, a_{k_i}) / tau_c)
                    / sum_{k in K} nu_{i,k} exp(sim(z_hat_i, a_k) / tau_c) ]
      nu_{i,k} = 1 + eta |y_tilde_i - mu_k| / R_q  (k != k_i),  nu_{i,k_i} = 1
      mu_k = 整个 G_k 上的预测均值（每个 epoch 由 reliable_set.group_means 算一次）

  锚点序数约束 Eq.(ord_prob) / Eq.(ord):
      D_kk' = ||a_k - a_k'||_2
      pi_kk' = sigmoid(D_lo,hi - D_kk' - m),  (k,k') in {(lo,mid), (mid,hi)}
      L_ord = -1/2 (log pi_lo,mid + log pi_mid,hi)

  总损失 Eq.(gc_total):
      L_inter = L_anc + lambda_ord L_ord

实现约定：
  · z_hat 为 L2 归一化后的投影特征，余弦相似度 sim(.,.) 直接由内积给出；
  · 锚点由 batch 内特征质心归一化得到，保留计算图，使序数约束可反向传播；
  · y_tilde、mu_k 与分组标签均 detach，仅作为权重常量/标签；
  · nu_ik 乘在 softmax 分母上，实现上用 log(nu_ik) 加在 logits 上；
  · C_rot 只用于可靠集筛选与排序，不进入 L_intra 或 L_inter 的样本权重；
  · 三群中任一群在当前 batch 缺失时，L_ord 置 0，L_anc 在出现的群上计算。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalGroupContrastive(nn.Module):
    """序数三群锚点对比损失 L_inter = L_anc + lambda_ord L_ord。

    forward(z, group, y_hat, mu=None) -> dict
        z      : (B, D) 投影头输出（未归一化，内部会做 L2 归一化）
        group  : (B,) LongTensor，取值 {-1, 0, 1, 2}，-1 表示不参与
        y_hat  : (B,) 当前模型的原图预测质量分 y_tilde_i（detach 使用）
        mu     : (3,) 每个质量群的预测均值 mu_k（detach 使用）；None 时回退到 batch 均值

    返回 dict:
        loss_inter, loss_anc, loss_ord : 0-d tensor
        D_lm, D_lh, D_mh               : 0-d tensor（锚点距离，仅日志）
        ordinal_skipped                : bool
        num_valid                      : int（参与损失的有效样本数）
        num_groups                     : int（batch 内实际出现的群数）
    """

    def __init__(self, tau=0.1, eta=0.5, L=1.0, margin=0.1,
                 lambda_ord=1.0, eps=1e-8):
        super().__init__()
        assert tau > 0, "tau must be positive"
        assert margin > 0, "margin must be positive"
        self.tau = tau
        self.eta = eta
        self.L = L
        self.margin = margin
        self.lambda_ord = lambda_ord
        self.eps = eps

    @staticmethod
    def _anchor(zh, group, k):
        """a_k = normalize(mean_{i in B_k} z_hat_i)，保留计算图。"""
        return F.normalize(zh[group == k].mean(dim=0), dim=-1, eps=1e-8)

    def forward(self, z, group, y_hat, mu=None):
        B = z.size(0)
        zero = z.new_zeros(())
        out = {
            'loss_inter': zero,
            'loss_anc': zero,
            'loss_ord': zero,
            'D_lm': zero,
            'D_lh': zero,
            'D_mh': zero,
            'ordinal_skipped': True,
            'num_valid': 0,
            'num_groups': 0,
        }
        if B < 2:
            return out

        device = z.device
        group = group.to(device).long()
        y_hat = y_hat.to(device).float()

        valid = group >= 0
        idx_valid = torch.nonzero(valid, as_tuple=False).squeeze(1)
        num_valid = int(idx_valid.numel())
        out['num_valid'] = num_valid
        if num_valid < 2:
            return out

        # z_hat = z / ||z||_2；锚点在 mini-batch 内构造且不 detach。
        zh = F.normalize(z, dim=-1, eps=1e-8)
        present = [k for k in range(3) if bool((group == k).any())]
        out['num_groups'] = len(present)
        if len(present) < 1:
            return out
        anchors = [self._anchor(zh, group, k) if k in present else None
                   for k in range(3)]

        # mu_k 来自整个可靠集的对应群，detach 后使用。
        if mu is None:
            overall = y_hat[valid].mean().detach()
            mu = torch.stack([
                y_hat[group == k].mean().detach() if k in present else overall
                for k in range(3)
            ])
        else:
            mu = mu.to(device).float().detach()
        mu = mu.view(1, 3)

        # ---- L_anc ----
        A = torch.stack([anchors[k] for k in present], dim=0)   # (K, D)
        sim = zh @ A.t()                                        # (B, K)

        # nu_{i,k} = 1 + eta |y_tilde_i - mu_k| / R_q；自身群权重恒为 1。
        nu = 1.0 + self.eta * (y_hat.detach().view(-1, 1) - mu).abs() / self.L
        nu_v = nu[idx_valid][:, present]                        # (V, K)

        group_v = group[idx_valid]
        pos = torch.full_like(group_v, -1)
        for j, k in enumerate(present):
            pos[group_v == k] = j

        logits = sim[idx_valid] / self.tau
        log_nu = torch.log(nu_v.clamp_min(self.eps))
        log_nu[torch.arange(num_valid, device=device), pos] = 0.0
        logits = logits + log_nu
        logp = F.log_softmax(logits, dim=1)

        # Eq.(gc)：-1/|B| sum_i log p_i，不加 C_rot 或 softmax 样本权重。
        loss_anc = -logp[
            torch.arange(num_valid, device=device), pos
        ].mean()
        out['loss_anc'] = loss_anc

        # ---- 锚点序数约束（三群齐全时才启用）----
        if len(present) == 3:
            D_lm = (anchors[0] - anchors[1]).norm()
            D_lh = (anchors[0] - anchors[2]).norm()
            D_mh = (anchors[1] - anchors[2]).norm()

            # pi = sigmoid(D_lh - D_kk' - m) -> -log pi = softplus(D_kk' + m - D_lh)
            loss_ord = -0.5 * (
                F.logsigmoid(D_lh - D_lm - self.margin)
                + F.logsigmoid(D_lh - D_mh - self.margin)
            )

            out['loss_ord'] = loss_ord
            out['D_lm'] = D_lm.detach()
            out['D_lh'] = D_lh.detach()
            out['D_mh'] = D_mh.detach()
            out['ordinal_skipped'] = False

        out['loss_inter'] = out['loss_anc'] + self.lambda_ord * out['loss_ord']
        return out
