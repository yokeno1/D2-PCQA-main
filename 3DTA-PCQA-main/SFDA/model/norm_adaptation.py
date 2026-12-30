"""norm_adaptation.py —— 3DTA 的归一化 affine 参数适配范围控制

对应 main.tex Sec. Iterative Adaptation Strategy 与实现细节：

    · 初始化 G^t、R^t 自源模型后，只更新 G^t 中归一化层的 affine 参数
      （BatchNorm1d 的 weight / bias）以及投影头 H；
    · 特征提取器的卷积、线性权重及其余参数全部冻结；
    · 回归器 regressor 始终冻结并保持 eval，等价于固定 R^t = R^s；
    · BN 的 running_mean / running_var 是缓冲区而不是可训练参数，必须保持
      源域统计量，因此所有归一化模块固定在 eval 模式（不更新 running stats）。
"""

import torch.nn as nn

NORM_TYPES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
)


def iter_norm_modules(model, exclude_prefixes=('regressor',)):
    """遍历模型中的归一化层（默认排除回归器）。"""
    for name, mod in model.named_modules():
        if not isinstance(mod, NORM_TYPES):
            continue
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        yield name, mod


def _selected(name, scope, last_stage_prefixes):
    if scope == 'all':
        return True
    if scope == 'last_stage':
        return any(name.startswith(p) for p in last_stage_prefixes)
    raise ValueError("unknown norm_scope: {!r} (expected 'all' or 'last_stage')"
                     .format(scope))


def collect_norm_affine(model, scope='all', exclude_prefixes=('regressor',),
                        last_stage_prefixes=('extractor.transfomer',
                                             'extractor.conv_fuse2')):
    """收集归一化层的 affine 参数 (weight, bias)。"""
    out = []
    for name, mod in iter_norm_modules(model, exclude_prefixes):
        if not _selected(name, scope, last_stage_prefixes):
            continue
        for pname in ('weight', 'bias'):
            p = getattr(mod, pname, None)
            if p is None:
                continue
            out.append(('{}.{}'.format(name, pname), p))
    return out


def set_extractor_norm_eval(model):
    """把提取器内所有归一化层设为 eval，冻结 BN running statistics。

    affine 参数在 eval 模式下仍可训练；LayerNorm / GroupNorm 没有 running
    statistics，切换 eval 不改变其行为。
    """
    for _, mod in iter_norm_modules(model, exclude_prefixes=('regressor',)):
        mod.eval()


def configure_norm_adaptation(model, scope='all',
                              exclude_prefixes=('regressor',),
                              last_stage_prefixes=('extractor.transfomer',
                                                   'extractor.conv_fuse2'),
                              verbose=False):
    """冻结全部参数，仅解冻提取器归一化层的 weight / bias。

    返回 ``List[(name, Parameter)]``，可直接拼进优化器。
    """
    adapted = collect_norm_affine(
        model, scope=scope, exclude_prefixes=exclude_prefixes,
        last_stage_prefixes=last_stage_prefixes)
    keep = {id(p) for _, p in adapted}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
    set_extractor_norm_eval(model)

    if verbose:
        total = sum(p.numel() for p in model.parameters())
        n = sum(p.numel() for _, p in adapted)
        print('[norm_adaptation] adapted {:,} / {:,} params ({:.4f}%), {} tensors'
              .format(n, total, 100.0 * n / max(total, 1), len(adapted)))
        for name, _ in adapted[:4]:
            print('  +', name)
        if len(adapted) > 4:
            print('  + ...', adapted[-1][0])
    return adapted


def affine_drift(adapted, snapshot):
    """统计归一化 affine 参数相对训练前的漂移。"""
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
            cnt_b += float(p.numel())
    gamma_rel = (num_g ** 0.5) / (den_g ** 0.5 + 1e-12)
    beta_abs = (num_b ** 0.5) / (cnt_b ** 0.5 + 1e-12)
    return {'gamma_rel': gamma_rel, 'beta_abs': beta_abs,
            'n_tensors': len(adapted)}
