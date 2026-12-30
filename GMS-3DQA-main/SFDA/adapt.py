"""
adapt.py —— D^2-PCQA：双支可靠性驱动的源无关域适应（实现 main.tex）

公式 ↔ 代码对照
----------------------------------------------------------------------
问题设定 / 参数范围
    R^t ≡ R^s 冻结；只更新 G^t 中归一化层的 affine 参数 θ_aff
    与投影头 H 的参数 ψ，即 φ = (θ_aff, ψ)。
旋转一致性分支
    C_rot(x_i) = clip_{[0,1]}(1 - Std_i / (L/2))       Eq.(rot_consistency_score)
    M 个随机刚性旋转视图由 utils/rotate.py 按 Rodrigues 公式预先生成，
    本文件按后缀 image_rotate1 ... image_rotateM 读取。
扰动类型选择
    τ_i* = argmax_τ | f^s(P_τ(x_i;σ1)) - f^s(P_τ(x_i;σ2)) |
                                                      Eq.(perturb_selection)
    只依赖固定源模型 f^s，适配开始前逐样本计算一次并缓存。
失真排序门
    d_i = ỹ_i - ỹ_i^s,  g(x_i) = 1[d_i >= 0]          Eq.(rank_drop), (rank_gate)
课程式可靠集
    γ(e) = γ_init + e·δ                                Eq.(gamma_schedule)
    S(e) = {i : g(x_i)=1} 中 C_rot 最高的 ⌈γ(e)|{i:g(x_i)=1}|⌉ 个样本
三群划分
    G_lo / G_mid / G_hi 按可靠集内预测分数排名切分        Eq.(groups)
    μ_k 为整个 G_k 上的预测均值（detach，每个 epoch 一次）
失真级排序损失
    Δ_i^w = ||ẑ_i - ẑ_i^w||_2,  Δ_i^s = ||ẑ_i - ẑ_i^s||_2
    P_i = sigmoid(Δ_i^s - Δ_i^w)
    L_intra = (1/|B|) Σ_{i∈B}[-log P_i]                Eq.(rank_distance)-(rank_consistency_loss)
    C_rot 只用于在门通过样本内排序并构造可靠集 S_e，不作为 L_intra/L_inter
    的样本权重；两个损失都在 mini-batch 上等权平均。
群级排序损失
    a_k = z̄_k / ||z̄_k||_2                               Eq.(anchor)
    L_anc = -1/|B| Σ_i log[exp(sim(ẑ_i,a_{k_i})/τ_c)
                          / Σ_k ν_{i,k} exp(sim(ẑ_i,a_k)/τ_c)]
    L_ord = -1/2(log π_lo,mid + log π_mid,hi)          Eq.(ord_prob), (ord)
    L_inter = L_anc + λ_ord L_ord                      Eq.(gc_total)
总损失
    L_total = λ_1 L_intra + λ_2 L_inter                Eq.(total_loss)

迭代流程（每个 epoch 交替一次）
    Step 1（no_grad / eval）：全量前向，计算旋转一致性 C_rot、失真门 g、
        课程比例 γ(e)，构造可靠集 S(e)，并在 S(e) 上划分三群、计算 μ_k。
    Step 2（train）：仅在 S(e) 上、按三群分层采样 mini-batch；在投影空间
        z̃ = H(z) 上计算 L_intra 与 L_inter，更新 θ_aff 与 ψ。

数据约定
    QMM_Dataset_rotate_and_distort 会读取若干预生成视图后缀：
        ''（原图）、_rotate1..._rotateM、_<type>_low / _<type>_high。
    旋转视图由 utils/rotate.py 的随机轴角 Rodrigues 旋转离线生成，等价于
    method.tex 中的 M 个独立随机刚性旋转；扰动视图同样离线生成并按样本缓存，
    因此每个 epoch 只需重新做前向，不必重新生成点云。同一样本的所有后缀共享
    固定的 QMM patch 布局，使旋转/失真视图只改变几何或失真本身，而不引入额外
    的 patch 采样噪声。
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from scipy.optimize import curve_fit
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import QMM_Dataset, QMM_Dataset_rotate_and_distort
from model.distortion_rank_consistency import (
    DistortionRankingLoss,
    distortion_drop,
    distortion_gate,
    select_perturbation_type,
)
from model.evaluator import GMS_3DQA
from model.group_contrastive import OrdinalGroupContrastive
from model.norm_adaptation import affine_drift, configure_norm_only
from model.projection_head import ProjectionHead
from model.reliable_set import (
    StratifiedBatchSampler,
    assign_groups,
    build_reliable_set,
    gamma_schedule,
    group_means,
    schedule_is_valid,
)
from model.rotation_consistency import rotation_consistency_score

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(1.0, 0)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATAINFO_ROOT = os.path.join(SCRIPT_DIR, 'datainfo')
DATABASE_DIRS = {
    'SJTU': 'sjtu_data_info',
    'WPC': 'wpc_data_info',
    'WPC2.0': 'wpc2.0_data_info',
}


def set_rand_seed(seed: int = 1998) -> None:
    print('Random Seed: ', seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def logistic_func(x, b1, b2, b3, b4):
    logistic_part = 1 + np.exp(np.negative(np.divide(x - b3, np.abs(b4))))
    return b2 + np.divide(b1 - b2, logistic_part)


def fit_function(y_label, y_output):
    """五参数 logistic 映射，用于计算 PLCC / RMSE。"""
    beta = [np.max(y_label), np.min(y_label), np.mean(y_output), 0.5]
    popt, _ = curve_fit(logistic_func, y_output, y_label,
                        p0=beta, maxfev=100000000)
    return logistic_func(y_output, *popt)


def _unwrap(model):
    """去掉 DataParallel 包装，拿到底层模块。"""
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _pool_feature(feat):
    """(B, N_patch, D) 的 patch 特征 → (B, D) 的池化特征 z。"""
    return feat.mean(dim=1)


def _load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """兼容普通 / DataParallel / 带外层键的 checkpoint。"""
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict):
        if 'state_dict' in state:
            state = state['state_dict']
        elif 'model' in state:
            state = state['model']
    return {
        (k[len('module.'):] if k.startswith('module.') else k): v
        for k, v in state.items()
    }


def _set_eval_mode(model) -> None:
    """保持模型 eval；只通过 requires_grad 的 affine/投影头参数反向更新。

    eval 模式不改变 LayerNorm affine 参数的可训练性，但会关闭骨干中的
    stochastic depth/dropout 等随机层，使优化目标只改变归一化 affine 参数。
    """
    model.eval()
    _unwrap(model).iqa_head.eval()


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / max(len(values), 1))


@dataclass
class ReliabilityCues:
    """一个 epoch 的双支可靠性线索，均按 dataset 原始索引对齐。"""
    y_hat: torch.Tensor      # (N,) 原图预测质量分 ỹ_i
    c_rot: torch.Tensor      # (N,) 旋转一致性 C_rot(x_i)
    gate: torch.Tensor       # (N,) bool，失真排序门 g(x_i)
    drop: torch.Tensor       # (N,) d_i = ỹ_i - ỹ_i^s（仅日志）


# ---------------------------------------------------------------------------
# D^2-PCQA 训练器
# ---------------------------------------------------------------------------
class DBRSFDA:
    """把 method.tex 的“评估—选样—优化”循环封装为一个可复用的训练器。"""

    def __init__(self, config: argparse.Namespace, fold: int):
        self.config = config
        self.fold = fold
        if torch.cuda.is_available():
            gpu_id = (getattr(config, 'gpu_ids', None) or [0])[0]
            self.device = torch.device(f'cuda:{gpu_id}')
        else:
            self.device = torch.device('cpu')
        self.score_L = float(config.score_L)
        self.perturbation_types: Tuple[str, ...] = tuple(config.perturbation_types)

        self._validate_config()
        self._build_data()
        self._build_model()
        self._build_optimizer()
        self._build_losses()

        self.perturbation_choice: Optional[torch.Tensor] = None
        self.affine_snapshot = {n: p.detach().clone() for n, p in self.adapted}

    # ------------------------------ 配置与数据 ------------------------------
    def _validate_config(self) -> None:
        c = self.config
        if not (0.0 < c.rho <= 1.0 / 3.0 + 1e-9):
            raise ValueError(f'--rho must lie in (0, 1/3], got {c.rho}')
        if c.num_rotations < 1:
            raise ValueError('--num_rotations must be >= 1')
        if c.lr <= 0:
            raise ValueError('--lr must be positive')
        if c.score_L <= 0:
            raise ValueError('--score_L must be positive')
        if c.gamma_init <= 0:
            raise ValueError('--gamma_init must be positive')
        if c.gamma_delta < 0:
            raise ValueError('--gamma_delta must be non-negative')
        if not self.perturbation_types:
            raise ValueError('--perturbation_types must not be empty')
        if len(set(self.perturbation_types)) != len(self.perturbation_types):
            raise ValueError('--perturbation_types contains duplicates')
        if not schedule_is_valid(c.gamma_init, c.gamma_delta, c.epochs):
            raise ValueError(
                'gamma_init + (epochs-1)*delta must be <= 1 '
                '(got {} with epochs={})'.format(
                    c.gamma_init + (c.epochs - 1) * c.gamma_delta, c.epochs))
        if c.target_database not in DATABASE_DIRS:
            raise ValueError(f'unknown target database: {c.target_database}')

    def _build_data(self) -> None:
        c = self.config
        info_dir = os.path.join(DATAINFO_ROOT, DATABASE_DIRS[c.target_database])
        train_csv = os.path.join(info_dir, f'train_{self.fold}.csv')
        test_csv = os.path.join(info_dir, f'test_{self.fold}.csv')
        for path in (train_csv, test_csv):
            if not os.path.exists(path):
                raise FileNotFoundError(f'datainfo not found: {path}')

        self.trainset = QMM_Dataset_rotate_and_distort(
            csv_file=train_csv,
            data_prefix=c.images_dir,
            img_length_read=c.img_length_read,
            patch_seed=getattr(c, 'patch_seed', 42),
        )
        # 测试阶段只需要原图，使用更轻量的 QMM_Dataset（与 test.py 一致）。
        test_prefix = getattr(c, 'test_images_dir', None) or c.images_dir
        self.testset = QMM_Dataset(
            csv_file=test_csv,
            data_prefix=test_prefix,
            img_length_read=c.img_length_read,
        )

        self.eval_loader = DataLoader(
            self.trainset,
            batch_size=c.train_batch_size,
            shuffle=False,                 # 保证 index 与线索张量对齐
            num_workers=c.num_workers,
            drop_last=False,
        )
        self.test_loader = DataLoader(
            self.testset,
            batch_size=1,
            shuffle=False,
            num_workers=c.num_workers,
        )

        rotation_keys = list(getattr(self.trainset, 'rotation_keys', []))
        if len(rotation_keys) < c.num_rotations:
            raise ValueError(
                'dataset only provides {} rotation view(s) ({}), but '
                '--num_rotations={} was requested. Precompute more views with '
                'utils/rotate.py or lower --num_rotations.'.format(
                    len(rotation_keys), rotation_keys, c.num_rotations))
        self.rotation_keys = rotation_keys[:c.num_rotations]

        available = set(self.trainset.rotate_suffixes)
        for tau in self.perturbation_types:
            for level in ('low', 'high'):
                suffix = f'_{tau}_{level}'
                if suffix not in available:
                    raise ValueError(
                        f'perturbation type {tau!r} is unavailable: dataset has no '
                        f'{suffix!r} view (available: {sorted(available)})')

        print('target datainfo:', train_csv)
        print('rotation views :', self.rotation_keys)
        print('perturbation T :', self.perturbation_types)

    # ------------------------------ 模型与优化器 ------------------------------
    @staticmethod
    def _freeze_regressor(model) -> None:
        """R^t ≡ R^s：回归头参数冻结。"""
        head = _unwrap(model).iqa_head
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()

    def _build_model(self) -> None:
        c = self.config
        model = GMS_3DQA(pretrained=False)
        model.load_state_dict(_load_state_dict(c.load_path))
        self._freeze_regressor(model)

        # 固定源模型 f^s：只用于 Eq.(perturb_selection)，随后释放。
        self.source_model = copy.deepcopy(model).eval()
        for p in self.source_model.parameters():
            p.requires_grad_(False)
        self.source_model = self.source_model.to(self.device)

        if c.multi_gpu:
            self.model = torch.nn.DataParallel(model, device_ids=c.gpu_ids).to(self.device)
        else:
            self.model = model.to(self.device)

        # 投影头 H：只在辅助损失中使用。
        feat_dim = int(getattr(_unwrap(self.model).backbone, 'num_features', 768))
        self.proj_head = ProjectionHead(
            in_dim=feat_dim,
            out_dim=256,
        ).to(self.device)

        # 参数高效适配：只解冻归一化层 affine 参数 θ_aff。
        self.adapted = configure_norm_only(
            _unwrap(self.model),
            scope=c.norm_scope,
            exclude_prefixes=('iqa_head',),
        )

        n_adapted = sum(p.numel() for _, p in self.adapted)
        n_total = sum(p.numel() for p in self.model.parameters())
        n_proj = sum(p.numel() for p in self.proj_head.parameters())
        print('device      :', self.device)
        print('projection H: {} -> 256 (Linear + ReLU, {} params)'.format(
            feat_dim, n_proj))
        print('adapt scope : normalization-affine only; '
              'all other statistics frozen')
        print('trainable   : {:,} / {:,} ({:.4f}%), {} norm tensors + '
              'projection head, lr={}'.format(
                  n_adapted, n_total, 100.0 * n_adapted / max(n_total, 1),
                  len(self.adapted), c.lr))
        if self.adapted:
            print('  e.g.:', ', '.join(n for n, _ in self.adapted[:3]),
                  ', ...,', self.adapted[-1][0])

    def _build_optimizer(self) -> None:
        c = self.config
        # 统一学习率：norm affine 参数与投影头放进同一个 param group。
        params = [p for _, p in self.adapted] + list(self.proj_head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=c.lr)

    def _build_losses(self) -> None:
        c = self.config
        self.rank_loss_fn = DistortionRankingLoss()
        self.gc_loss_fn = OrdinalGroupContrastive(
            tau=c.tau_gc,
            eta=c.eta,
            L=self.score_L,
            margin=c.ord_margin,
            lambda_ord=c.lambda_ord,
        )

    # ------------------------------ 一次性预计算 ------------------------------
    @torch.no_grad()
    def select_perturbation_types(self) -> torch.Tensor:
        """Eq.(perturb_selection)：用固定源模型 f^s 逐样本选择扰动类型。"""
        choice = torch.zeros(len(self.trainset), dtype=torch.long)
        pbar = tqdm(self.eval_loader, total=len(self.eval_loader),
                    desc='Select perturbation type', ncols=100)
        for data in pbar:
            idx = data['index']
            weak_views = [data[f'image_{tau}_low'].to(self.device)
                          for tau in self.perturbation_types]
            strong_views = [data[f'image_{tau}_high'].to(self.device)
                            for tau in self.perturbation_types]
            chosen = select_perturbation_type(
                self.source_model, weak_views, strong_views)
            choice[idx] = chosen.detach().cpu()
        pbar.close()
        return choice

    # ------------------------------ Step 1：可靠性线索 ------------------------------
    @torch.no_grad()
    def compute_reliability_cues(self) -> ReliabilityCues:
        """全量前向一次，计算旋转一致性 C_rot 与失真排序门 g。"""
        was_training = self.model.training
        self.model.eval()

        n = len(self.trainset)
        y_hat = torch.zeros(n)
        c_rot_all = torch.zeros(n)
        drop_all = torch.zeros(n)
        gate_all = torch.zeros(n, dtype=torch.bool)

        pbar = tqdm(self.eval_loader, total=len(self.eval_loader),
                    desc='Compute reliability cues', ncols=100)
        for data in pbar:
            idx = data['index']
            image = data['image'].to(self.device)

            # 旋转分支：原图 + M 个旋转视图的标量质量分。
            score, _ = self.model(image)
            rotated_scores = [
                self.model(data[key].to(self.device))[0]
                for key in self.rotation_keys
            ]
            c_rot = rotation_consistency_score(
                [score] + rotated_scores, L=self.score_L)

            # 失真分支：用缓存的 τ_i* 取强失真视图，当前目标模型评估门。
            _, strong = self._distortion_views(data, idx)
            score_s, _ = self.model(strong)

            y_hat[idx] = score.detach().float().cpu()
            c_rot_all[idx] = c_rot.detach().float().cpu()
            drop_all[idx] = distortion_drop(score, score_s).detach().float().cpu()
            gate_all[idx] = distortion_gate(score, score_s).detach().cpu()

        pbar.close()
        if was_training:
            _set_eval_mode(self.model)
        else:
            self.model.eval()
        return ReliabilityCues(y_hat, c_rot_all, gate_all, drop_all)

    def _distortion_views(self, data, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """按缓存的 τ_i* 逐样本挑出弱 / 强失真视图。"""
        if self.perturbation_choice is None:
            raise RuntimeError('perturbation types have not been selected yet')
        choice = self.perturbation_choice[idx].to(self.device)

        weak = strong = None
        for type_idx, tau in enumerate(self.perturbation_types):
            w = data[f'image_{tau}_low'].to(self.device)
            s = data[f'image_{tau}_high'].to(self.device)
            if weak is None:
                weak, strong = w, s
            else:
                mask = (choice == type_idx).view(
                    -1, *([1] * (w.dim() - 1)))
                weak = torch.where(mask, w, weak)
                strong = torch.where(mask, s, strong)
        return weak, strong

    # ------------------------------ Step 1：可靠集与三群 ------------------------------
    def select_reliable_set(
            self, cues: ReliabilityCues, epoch: int
    ) -> Tuple[float, torch.Tensor]:
        """Eq.(gamma_schedule) + 课程式可靠集 S(e)。"""
        c = self.config
        gamma = gamma_schedule(
            epoch, gamma_init=c.gamma_init, delta=c.gamma_delta)
        # 只从 g(x_i)=1 的样本中选；门否决不能被旋转稳定性覆盖。
        S = build_reliable_set(cues.c_rot, cues.gate, gamma)
        return gamma, S

    def _stratified_loader(
            self, S: torch.Tensor, group: torch.Tensor, epoch: int
    ) -> DataLoader:
        """在可靠集 S(e) 上按三群分层采样。"""
        c = self.config
        # 可靠集小于 batch_size 时缩小 batch，保证至少产生一个 mini-batch。
        batch_size = min(c.train_batch_size, max(1, int(S.numel())))
        sampler = StratifiedBatchSampler(
            S,
            group[S],
            batch_size=batch_size,
            drop_last=True,
            seed=c.seed,
        )
        sampler.set_epoch(epoch)
        if not sampler.stratified:
            print('  [warn] reliable set too small / a stratum is empty: '
                  'falling back to plain random mini-batches.')
        return DataLoader(
            self.trainset,
            batch_sampler=sampler,
            num_workers=c.num_workers,
            pin_memory=False,
        )

    # ------------------------------ Step 2：排序任务优化 ------------------------------
    def train_epoch(
            self,
            cues: ReliabilityCues,
            group: torch.Tensor,
            S: torch.Tensor,
            mu: torch.Tensor,
            epoch: int,
    ) -> Tuple[Dict[str, List[float]], int]:
        """在 S_e 上优化 L_total = λ_1 L_intra + λ_2 L_inter。"""
        c = self.config
        loader = self._stratified_loader(S, group, epoch)
        _set_eval_mode(self.model)

        logs: Dict[str, List[float]] = {
            key: [] for key in
            ('loss', 'intra', 'inter', 'anc', 'ord',
             'D_lm', 'D_lh', 'D_mh')
        }
        n_skipped_ord = 0
        pbar = tqdm(loader, total=len(loader), ncols=100)
        for data in pbar:
            idx = data['index']
            image = data['image'].to(self.device)
            weak, strong = self._distortion_views(data, idx)

            # 池化特征 z；两个辅助损失都在投影空间 z̃ = H(z) 上计算。
            z = _pool_feature(self.model(image)[1])
            z_w = _pool_feature(self.model(weak)[1])
            z_s = _pool_feature(self.model(strong)[1])
            z_t = self.proj_head(z)
            z_w_t = self.proj_head(z_w)
            z_s_t = self.proj_head(z_s)

            # 两个排序目标均按论文式在 batch 内等权平均，C_rot 不进入损失权重。
            rank_out = self.rank_loss_fn(z_t, z_w_t, z_s_t)
            loss_intra = rank_out['loss_rank']

            # L_inter：三群锚点对比 + 序数约束（batch ⊆ S_e）。
            gc_out = self.gc_loss_fn(
                z_t,
                group[idx].to(self.device),
                cues.y_hat[idx].to(self.device),
                mu=mu.to(self.device),
            )
            loss_inter = gc_out['loss_inter']
            if gc_out['ordinal_skipped']:
                n_skipped_ord += 1

            loss = (c.lambda_rank * loss_intra
                    + c.lambda_gc * loss_inter)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            logs['loss'].append(float(loss.detach()))
            logs['intra'].append(float(loss_intra.detach()))
            logs['inter'].append(float(loss_inter.detach()))
            for key in ('anc', 'ord'):
                logs[key].append(float(gc_out['loss_' + key].detach()))
            for key in ('D_lm', 'D_lh', 'D_mh'):
                logs[key].append(float(gc_out[key].detach()))
        pbar.close()
        return logs, n_skipped_ord

    # ------------------------------ 验证 ------------------------------
    @torch.no_grad()
    def evaluate(self) -> List[float]:
        self.model.eval()
        labels = np.zeros(len(self.testset))
        y_pred = np.zeros(len(self.testset))

        pbar = tqdm(self.test_loader, total=len(self.test_loader),
                    desc='Evaluate', ncols=100)
        for i, data in enumerate(pbar):
            image = data['image'].to(self.device)
            labels[i] = data['gt_label'].item()
            y_pred[i] = self.model(image)[0].item()
        pbar.close()

        try:
            y_pred = fit_function(labels, y_pred)
        except Exception as exc:  # logistic 拟合失败时保留原始预测
            print(f'[warn] logistic fitting failed ({exc}); '
                  'using raw predictions for metrics.')

        srcc = stats.spearmanr(y_pred, labels)[0]
        plcc = stats.pearsonr(y_pred, labels)[0]
        krcc = stats.kendalltau(y_pred, labels)[0]
        rmse = float(np.sqrt(((y_pred - labels) ** 2).mean()))
        return [float(srcc), float(plcc), float(krcc), rmse]

    # ------------------------------ 主循环 ------------------------------
    def run(self) -> List[float]:
        c = self.config
        for key, value in vars(c).items():
            print(key, ':', value)
        print('-' * 30)

        print('=========== Selecting perturbation types with the frozen source model ===========')
        self.perturbation_choice = self.select_perturbation_types()
        counts = torch.bincount(
            self.perturbation_choice,
            minlength=len(self.perturbation_types),
        ).tolist()
        print('selected perturbation types:',
              dict(zip(self.perturbation_types, counts)))

        # f^s 仅用于 τ_i* 选择，随后释放。
        del self.source_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        os.makedirs(c.save_path, exist_ok=True)
        best_test_criterion = -float('inf')
        best_test = [0.0, 0.0, 0.0, 0.0]

        print('===============================')
        print('=======Starting training=======')
        print('===============================')

        for epoch in range(c.epochs):
            # ---------- Step 1: 双支可靠性线索 + 课程式可靠集 ----------
            cues = self.compute_reliability_cues()
            gamma, S = self.select_reliable_set(cues, epoch)
            if S.numel() == 0:
                # 门控不可被旋转稳定性覆盖：没有通过门控的样本时不更新模型。
                print('[Epoch {}] gamma={:.2f}, no sample passes the '
                      'distortion-ranking gate; skip optimization.'
                      .format(epoch, gamma))
            else:
                group = assign_groups(cues.y_hat, S, rho=c.rho)
                mu = group_means(cues.y_hat, group)

                counts = torch.bincount(
                    group[group >= 0], minlength=3).tolist()
                print(
                    f'[Epoch {epoch}] gamma={gamma:.2f}, '
                    f'order-consistent={int(cues.gate.sum())}/{len(self.trainset)}, '
                    f'reliable |S|={S.numel()}/{len(self.trainset)} '
                    f'({S.numel() / len(self.trainset):.1%}), '
                    f'|G_lo|/|G_mid|/|G_hi|={counts[0]}/{counts[1]}/{counts[2]}, '
                    f'C_rot mean={cues.c_rot[S].mean():.4f}, '
                    f'd mean={cues.drop[S].mean():+.4f}, '
                    f'mu={mu[0]:.3f}/{mu[1]:.3f}/{mu[2]:.3f}'
                )

                # ---------- Step 2: 只在 S_e 上训练 ----------
                start = time.time()
                logs, n_skipped_ord = self.train_epoch(
                    cues, group, S, mu, epoch)
                print('Epoch %d averaged training loss: %.4f '
                      '(intra %.4f; inter %.4f = anc %.4f + ord %.4f)'
                      % (epoch + 1, _mean(logs['loss']),
                         _mean(logs['intra']), _mean(logs['inter']),
                         _mean(logs['anc']), _mean(logs['ord'])), flush=True)
                print('Epoch %d anchor distances: D_lm=%.4f, D_lh=%.4f, '
                      'D_mh=%.4f; ordinal skipped in %d/%d batches'
                      % (epoch + 1, _mean(logs['D_lm']), _mean(logs['D_lh']),
                         _mean(logs['D_mh']), n_skipped_ord,
                         max(len(logs['inter']), 1)))
                print('The current learning rate is {:.06f}'.format(c.lr))
                if self.affine_snapshot:
                    drift = affine_drift(self.adapted, self.affine_snapshot)
                    print('Epoch %d norm-affine drift: gamma_rel=%.4f, '
                          'beta_abs=%.4f (%d tensors)'
                          % (epoch + 1, drift['gamma_rel'], drift['beta_abs'],
                             drift['n_tensors']))
                print('Epoch %d training time cost: %.4f seconds'
                      % (epoch + 1, time.time() - start))

            # ---------- 验证与保存 ----------
            start = time.time()
            metrics = self.evaluate()
            print('Epoch %d testing time cost: %.4f seconds'
                  % (epoch + 1, time.time() - start))
            print('SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, and RMSE: {:.4f}'
                  .format(*metrics), flush=True)

            if metrics[0] > best_test_criterion:
                best_test_criterion = metrics[0]
                best_test = list(metrics)
                ckpt_name = (c.source_database + '_to_' + c.target_database
                             + '_fold_' + str(self.fold) + '_best.pth')
                ckpt_path = os.path.join(c.save_path, ckpt_name)
                # 保存未包装的 state_dict，便于 test.py 直接用 GMS_3DQA 加载。
                torch.save(_unwrap(self.model).state_dict(), ckpt_path)
                proj_name = ckpt_name.replace('.pth', '_proj.pth')
                proj_path = os.path.join(c.save_path, proj_name)
                torch.save(self.proj_head.state_dict(), proj_path)
                print('Saving best model to', ckpt_path)
                print('Saving projection head to', proj_path)
            else:
                print('SRCC did not improve from {:.4f}; '
                      'checkpoint not updated.'.format(best_test_criterion))
        return best_test


def main(config: argparse.Namespace, i_fold: int) -> List[float]:
    return DBRSFDA(config, i_fold).run()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='D^2-PCQA: dual-branch prior-guided reliable '
                    'source-free domain adaptation for point-cloud quality '
                    'assessment')

    # input parameters
    parser.add_argument('--source_database', type=str, default='WPC')
    parser.add_argument('--target_database', type=str, default='SJTU')
    parser.add_argument('--images_dir', type=str,
                        default=r'/mnt/f/xbx/data/sjtu/img_6')
    parser.add_argument('--test_images_dir', type=str, default=None,
                        help='optional separate directory for the target test split')
    parser.add_argument('--load_path', type=str,
                        default=os.path.join(
                            SCRIPT_DIR, 'trained_ckpt', 'source_model',
                            'WPC_fold_1_best.pth'))
    parser.add_argument('--save_path', type=str,
                        default=os.path.join(SCRIPT_DIR, 'trained_ckpt', 'sfda'))

    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--patch_seed', type=int, default=42,
                        help='fixed seed for the QMM patch layout; all views of '
                             'a sample share the same layout')
    parser.add_argument('--multi_gpu', action='store_true', default=False)
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0])
    parser.add_argument('--seed', type=int, default=2023)

    # adapting parameters
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='统一学习率（norm affine + projection head）')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--train_batch_size', type=int, default=8)
    parser.add_argument('--k_fold', type=int, default=1)
    parser.add_argument('--img_length_read', type=int, default=6)

    # 旋转分支：M 个预生成旋转视图（utils/rotate.py）
    parser.add_argument('--num_rotations', type=int, default=2,
                        help='M in the rotation-consistency branch')
    # 扰动类型集合 T（对应数据集后缀 <type>_low / <type>_high）
    parser.add_argument('--perturbation_types', type=str, nargs='+',
                        default=['gaussian', 'gpcc'])

    # 质量标尺范围 L（C_rot = 1 - Std/(L/2)；MOS 归一到 [0,1] 时 L=1.0）
    parser.add_argument('--score_L', type=float, default=1.0)

    # 总体损失权重：L_total = λ1 L_intra + λ2 L_inter
    parser.add_argument('--lambda_rank', type=float, default=0.6)
    parser.add_argument('--lambda_gc', type=float, default=0.4)

    # 分组对比损失 L_inter 超参（Eq. groups / gc / ord / gc_total）
    parser.add_argument('--tau_gc', type=float, default=0.1)
    parser.add_argument('--eta', type=float, default=0.5)
    parser.add_argument('--rho', type=float, default=1.0 / 3.0)
    parser.add_argument('--ord_margin', type=float, default=0.1)
    parser.add_argument('--lambda_ord', type=float, default=1.0)

    # 参数高效适配：只更新归一化层 affine 参数 γ/β 与投影头，统一使用 --lr
    parser.add_argument('--norm_scope', type=str, default='all',
                        choices=['all', 'last_stage'],
                        help='all=全部 LayerNorm；last_stage=仅最后 stage')

    # 课程学习调度 γ(e) = γ_init + e·δ
    parser.add_argument('--gamma_init', type=float, default=0.3)
    parser.add_argument('--gamma_delta', type=float, default=0.1)

    return parser


if __name__ == '__main__':
    config = build_argparser().parse_args()
    set_rand_seed(seed=config.seed)

    results = np.empty(shape=[0, 4])
    for i_fold in range(1, config.k_fold + 1):
        best_test = main(config, i_fold)
        print('--------------------------------------------The {}-th Fold-----------------------------------------'.format(i_fold))
        print('Training completed.')
        print('The best training result SRCC: {:.4f}, PLCC: {:.4f}, '
              'KRCC: {:.4f}, and RMSE: {:.4f}'.format(*best_test))
        results = np.concatenate(
            (results, np.array([best_test])), axis=0)
        print('-------------------------------------------------------------------------------------------------------')
        print('-------------------------------------------------------------------------------------------------------')

    print('==============================done==============================================')
    print('The mean best result:', np.mean(results, axis=0))
    print('The median best result:', np.median(results, axis=0))
