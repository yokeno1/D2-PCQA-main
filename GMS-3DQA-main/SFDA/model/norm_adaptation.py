"""
norm_adaptation.py —— TENT 式「只更新归一化层 affine 参数」的适配范围控制

动机（TENT [33]）
    测试时把特征提取器的**全部**权重都更新会把模型改坏。实测（WPC->SJTU，全参数
    适配 5 epoch）：目标域 raw SRCC 0.684 -> 0.219，而权重仅漂移 1.5%——说明伤害
    来自「高维自由度上的无约束漂移」。TENT 因此主张：只更新「线性 / 低维特征调制
    参数」，而归一化层的 affine 参数 (γ, β) 正满足该性质——它们只做逐通道的缩放与
    平移，自由度极低。

本模型的实际情况
    · 归一化层共 29 个，**全部是 LayerNorm**（无 BatchNorm）。
    · 其 affine 参数合计 24,768 个，占全部 27,583,845 个参数的 0.0898%。
    · 由于没有 BN，不存在「用测试批统计替换源域统计」这一环；本模块做的是纯粹的
      低维 affine 调制（LayerNorm 的均值/方差本来就是对每个 token 现算的）。

用法
    adapted = configure_norm_only(model)      # 除归一化 affine 外全部冻结
    # adapted: List[(name, Parameter)]，直接拼进优化器
    snapshot = {n: p.detach().clone() for n, p in adapted}   # 训练前留一份
    ...
    print(affine_drift(adapted, snapshot))                   # 每 epoch 的漂移审计

注意
    · 回归头 R^s (iqa_head) 必须保持冻结：通过 exclude_prefixes 显式排除。
    · 只在「骨干」上做范围控制；投影头 h 由调用方单独加入优化器。
"""

import torch.nn as nn

# 归一化层类型（本模型只会命中 LayerNorm；其余类型保留以增强通用性）
NORM_TYPES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
)


def _selected(name, scope):
    """按 scope 判断某个归一化模块是否纳入适配。"""
    if scope == 'all':
        return True
    if scope == 'last_stage':
        # 只保留最后一个 stage 的归一化层 + 骨干末尾的 norm
        return name.startswith('backbone.layers.3.') or name == 'backbone.norm'
    raise ValueError("unknown norm_scope: {!r} (expected 'all' or 'last_stage')".format(scope))


def collect_norm_affine(model, scope='all', exclude_prefixes=('iqa_head',)):
    """收集归一化层的 affine 参数 (γ, β)。

    返回
        List[(name, Parameter)]，name 形如 'backbone.layers.0.blocks.0.norm1.weight'
    """
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, NORM_TYPES):
            continue
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        if not _selected(name, scope):
            continue
        for pname in ('weight', 'bias'):
            p = getattr(mod, pname, None)
            if p is None:                      # affine=False 时无参数
                continue
            out.append(('{}.{}'.format(name, pname), p))
    return out


def configure_norm_only(model, scope='all', exclude_prefixes=('iqa_head',),
                        verbose=False):
    """冻结模型全部参数，仅解冻归一化层的 affine 参数 (γ, β)。

    对 model 原地修改 requires_grad_；返回被解冻的 List[(name, Parameter)]。
    """
    adapted = collect_norm_affine(model, scope=scope,
                                  exclude_prefixes=exclude_prefixes)
    keep = {id(p) for _, p in adapted}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)

    if verbose:
        total = sum(p.numel() for p in model.parameters())
        n = sum(p.numel() for _, p in adapted)
        print('[norm_adaptation] adapted {:,} / {:,} params ({:.4f}%), {} tensors'
              .format(n, total, 100.0 * n / total, len(adapted)))
        for name, _ in adapted[:4]:
            print('  +', name)
        if len(adapted) > 4:
            print('  + ...', adapted[-1][0])
    return adapted


def affine_drift(adapted, snapshot):
    """统计归一化 affine 参数相对训练前的漂移。

    γ (weight) 初始化为 1，可用相对漂移 ‖Δγ‖/‖γ0‖；
    β (bias)  初始化为 0，相对漂移无定义，用绝对漂移 ‖Δβ‖。

    返回 dict: {'gamma_rel': float, 'beta_abs': float, 'n_tensors': int}
    """
    num_g = den_g = 0.0
    num_b = cnt_b = 0.0
    for name, p in adapted:
        p0 = snapshot.get(name)
        if p0 is None:
            continue
        delta = (p.detach() - p0)
        if name.endswith('.weight'):
            num_g += float(delta.pow(2).sum())
            den_g += float(p0.pow(2).sum())
        else:
            num_b += float(delta.pow(2).sum())
            cnt_b += p.numel()
    gamma_rel = (num_g ** 0.5) / (den_g ** 0.5 + 1e-12)
    beta_abs = (num_b ** 0.5) / (cnt_b ** 0.5 + 1e-12)
    return {'gamma_rel': gamma_rel, 'beta_abs': beta_abs,
            'n_tensors': len(adapted)}
