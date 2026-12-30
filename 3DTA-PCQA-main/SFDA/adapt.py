"""3DTA-SFDA 适配脚本，实现 main.tex 的 D$^2$-PCQA 方法。

三个骨干共享同一适配流程：
    1. 用固定源模型 f^s 依 Eq.(perturb_selection) 选择每个样本的扰动类型；
    2. 每个 stage 用当前目标模型计算 C_rot 与失真排序门 g，仅从门通过样本中
       按课程比例取 C_rot 最高的样本构成 S_e（门否决不可被覆盖）；
    3. 在 S_e 上按预测分位划三群并在投影空间优化等权的 L_intra/L_inter；
    4. 只更新提取器的归一化 affine 参数与投影头，R^t 固定为 R^s。

3DTA 特有部分仅为数据与模型接口：
    · 数据：点云 patch；
    · 模型：Pct_3DTA(extractor + regressor)，forward 返回 (score, feat)；
    · 特征池化：对 patch 维求均值。
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats
from scipy.optimize import curve_fit
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import PatchDataset, PatchDatasetRotateDistort
from model.distortion_rank_consistency import (
    DistortionRankingLoss,
    distortion_drop,
    distortion_gate,
    select_perturbation_type,
)
from model.evaluator import Pct_3DTA, default_model_args, load_legacy_state_dict
from model.group_contrastive import OrdinalGroupContrastive
from model.norm_adaptation import (
    affine_drift,
    configure_norm_adaptation,
)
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATAINFO_ROOT = os.path.abspath(os.path.join(
    SCRIPT_DIR, '..', 'Baseline', 'datainfo'))
BASELINE_CKPT_ROOT = os.path.abspath(os.path.join(
    SCRIPT_DIR, '..', 'Baseline'))
SERVER_DATA_ROOT = '/media/vcg8009/Data/xbx/data'
DATABASE_DIRS = {
    'SJTU': 'sjtu_data_info',
    'WPC': 'wpc_data_info',
    'WPC2.0': 'wpc2.0_data_info',
}
DATABASE_DATA_DIRS = {
    'SJTU': 'sjtu',
    'WPC': 'wpc',
    'WPC2.0': 'wpc2.0',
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
    beta = [np.max(y_label), np.min(y_label), np.mean(y_output), 0.5]
    popt, _ = curve_fit(logistic_func, y_output, y_label,
                        p0=beta, maxfev=100000000)
    return logistic_func(y_output, *popt)


def default_patch_root(database: str) -> str:
    return os.path.join(SERVER_DATA_ROOT, DATABASE_DATA_DIRS[database],
                        'patch_72_10000')


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _pool_feature(feat):
    """[B, P, D] -> [B, D]；已经池化则原样返回。"""
    if feat.dim() == 3:
        return feat.mean(dim=1)
    return feat


def _load_state_dict(path: str) -> Dict[str, torch.Tensor]:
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


@dataclass
class ReliabilityCues:
    y_hat: torch.Tensor
    c_rot: torch.Tensor
    gate: torch.Tensor
    drop: torch.Tensor


class DBRSFDA_3DTA:
    def __init__(self, config: argparse.Namespace, fold: int):
        self.config = config
        self.fold = fold
        if torch.cuda.is_available():
            gpu_id = (getattr(config, 'gpu_ids', None) or [0])[0]
            self.device = torch.device('cuda:{}'.format(gpu_id))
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
        self.affine_snapshot = {
            n: p.detach().clone() for n, p in self.adapted}

    def _validate_config(self):
        c = self.config
        if not (0.0 < c.rho <= 1.0 / 3.0 + 1e-9):
            raise ValueError('--rho must lie in (0, 1/3], got {}'.format(c.rho))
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
            raise ValueError('unknown target database: {}'.format(c.target_database))

    def _build_data(self):
        c = self.config
        info_dir = os.path.join(DATAINFO_ROOT, DATABASE_DIRS[c.target_database])
        train_csv = os.path.join(info_dir, 'train_{}.csv'.format(self.fold))
        test_csv = os.path.join(info_dir, 'test_{}.csv'.format(self.fold))
        for path in (train_csv, test_csv):
            if not os.path.exists(path):
                raise FileNotFoundError('datainfo not found: {}'.format(path))

        target_patch_root = c.target_patch_root or default_patch_root(c.target_database)
        test_patch_root = c.test_patch_root or target_patch_root
        self.trainset = PatchDatasetRotateDistort(
            csv_file=train_csv,
            patch_root=target_patch_root,
            view_suffixes=None,
            patch_length_read=c.patch_length_read,
            point_num=c.point_num,
            seed=c.seed,
            patch_seed=c.patch_seed,
            max_samples=c.max_samples,
        )
        self.testset = PatchDataset(
            csv_file=test_csv,
            patch_root=test_patch_root,
            patch_length_read=c.eval_patch_length,
            point_num=c.point_num,
            seed=c.seed,
            max_samples=c.max_samples,
        )

        self.eval_loader = DataLoader(
            self.trainset, batch_size=c.train_batch_size, shuffle=False,
            num_workers=c.num_workers, drop_last=False)
        self.test_loader = DataLoader(
            self.testset, batch_size=1, shuffle=False,
            num_workers=c.num_workers)

        rotation_keys = list(self.trainset.rotation_keys)
        if len(rotation_keys) < c.num_rotations:
            raise ValueError(
                'dataset only provides {} rotation view(s) ({}), but '
                '--num_rotations={} was requested.'
                .format(len(rotation_keys), rotation_keys, c.num_rotations))
        self.rotation_keys = rotation_keys[:c.num_rotations]

        for tau in self.perturbation_types:
            for level in ('low', 'high'):
                suffix = '_{}_{}'.format(tau, level)
                if not os.path.isdir(target_patch_root + suffix):
                    raise ValueError(
                        'perturbation view {!r} not found: {}'
                        .format(suffix, target_patch_root + suffix))

        print('target datainfo :', train_csv)
        print('target patch root:', target_patch_root)
        print('test patch root  :', test_patch_root)
        print('rotation views   :', self.rotation_keys)
        print('perturbation T   :', self.perturbation_types)

    @staticmethod
    def _freeze_regressor(model):
        head = _unwrap(model).regressor
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()

    def _resolve_source_ckpt(self):
        c = self.config
        if c.load_path and os.path.exists(c.load_path):
            return c.load_path
        fallback = os.path.join(
            BASELINE_CKPT_ROOT, '{}_model.pth'.format(c.source_database))
        if os.path.exists(fallback):
            print('[info] --load_path not found, fallback to', fallback)
            return fallback
        raise FileNotFoundError(
            'source checkpoint not found: {} (fallback: {})'
            .format(c.load_path, fallback))

    def _build_model(self):
        c = self.config
        model = Pct_3DTA(default_model_args(c.point_num, c.dropout))
        state = _load_state_dict(self._resolve_source_ckpt())
        missing, unexpected = load_legacy_state_dict(model, state)
        if missing:
            print('[warn] missing keys ({}): {} ...'.format(
                len(missing), missing[:5]))
        if unexpected:
            print('[warn] unexpected keys ({}): {} ...'.format(
                len(unexpected), unexpected[:5]))
        self._freeze_regressor(model)

        self.source_model = copy.deepcopy(model).eval()
        for p in self.source_model.parameters():
            p.requires_grad_(False)
        self.source_model = self.source_model.to(self.device)

        if c.multi_gpu:
            self.model = torch.nn.DataParallel(
                model, device_ids=c.gpu_ids).to(self.device)
        else:
            self.model = model.to(self.device)

        feat_dim = int(getattr(_unwrap(self.model).extractor, 'out_dim', 1024))
        self.proj_head = ProjectionHead(
            in_dim=feat_dim, out_dim=256).to(self.device)

        self.adapted = configure_norm_adaptation(
            _unwrap(self.model), scope=c.norm_scope,
            exclude_prefixes=('regressor',),
            verbose=True)

        n_adapted = sum(p.numel() for _, p in self.adapted)
        n_total = sum(p.numel() for p in self.model.parameters())
        n_proj = sum(p.numel() for p in self.proj_head.parameters())
        print('device      :', self.device)
        print('projection H: {} -> 256 (Linear + ReLU, {} params)'.format(
            feat_dim, n_proj))
        print('adapt scope : normalization affine only; '
              'BN statistics frozen at eval')
        print('trainable   : {:,} / {:,} ({:.4f}%), {} norm tensors + '
              'projection head, lr={}'.format(
                  n_adapted, n_total,
                  100.0 * n_adapted / max(n_total, 1),
                  len(self.adapted), c.lr))

    def _build_optimizer(self):
        c = self.config
        params = [p for _, p in self.adapted] + list(self.proj_head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=c.lr)

    def _build_losses(self):
        c = self.config
        self.rank_loss_fn = DistortionRankingLoss()
        self.gc_loss_fn = OrdinalGroupContrastive(
            tau=c.tau_gc, eta=c.eta, L=self.score_L,
            margin=c.ord_margin, lambda_ord=c.lambda_ord)

    @torch.no_grad()
    def select_perturbation_types(self):
        choice = torch.zeros(len(self.trainset), dtype=torch.long)
        pbar = tqdm(self.eval_loader, total=len(self.eval_loader),
                    desc='Select perturbation type', ncols=100)
        for data in pbar:
            idx = data['index']
            weak_views = [data['patch_{}_low'.format(t)].to(self.device)
                          for t in self.perturbation_types]
            strong_views = [data['patch_{}_high'.format(t)].to(self.device)
                            for t in self.perturbation_types]
            chosen = select_perturbation_type(
                self.source_model, weak_views, strong_views)
            choice[idx] = chosen.detach().cpu()
        pbar.close()
        return choice

    @torch.no_grad()
    def compute_reliability_cues(self):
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
            patch = data['patch'].to(self.device)
            score, _ = self.model(patch)
            rotated_scores = [
                self.model(data[key].to(self.device))[0]
                for key in self.rotation_keys
            ]
            c_rot = rotation_consistency_score(
                [score] + rotated_scores, L=self.score_L)

            _, strong = self._distortion_views(data, idx)
            score_s, _ = self.model(strong)

            y_hat[idx] = score.detach().float().cpu()
            c_rot_all[idx] = c_rot.detach().float().cpu()
            drop_all[idx] = distortion_drop(
                score, score_s).detach().float().cpu()
            gate_all[idx] = distortion_gate(score, score_s).detach().cpu()

        pbar.close()
        if was_training:
            self._set_eval_mode()
        else:
            self.model.eval()
        return ReliabilityCues(y_hat, c_rot_all, gate_all, drop_all)

    def _distortion_views(self, data, idx):
        if self.perturbation_choice is None:
            raise RuntimeError('perturbation types have not been selected yet')
        choice = self.perturbation_choice[idx].to(self.device)

        weak = strong = None
        for type_idx, tau in enumerate(self.perturbation_types):
            w = data['patch_{}_low'.format(tau)].to(self.device)
            s = data['patch_{}_high'.format(tau)].to(self.device)
            if weak is None:
                weak, strong = w, s
            else:
                mask = (choice == type_idx).view(
                    -1, *([1] * (w.dim() - 1)))
                weak = torch.where(mask, w, weak)
                strong = torch.where(mask, s, strong)
        return weak, strong

    def _set_eval_mode(self):
        # 归一化 affine 参数在 eval 下仍可训练；eval 同时冻结 BN 统计量、
        # dropout 等随机/缓冲状态，确保只更新方法规定的参数。
        self.model.eval()
        _unwrap(self.model).regressor.eval()

    def select_reliable_set(self, cues, epoch):
        c = self.config
        gamma = gamma_schedule(
            epoch, gamma_init=c.gamma_init, delta=c.gamma_delta)
        # 只从 g(x_i)=1 的样本中选；门否决不能被旋转稳定性覆盖。
        S = build_reliable_set(cues.c_rot, cues.gate, gamma)
        return gamma, S

    def _stratified_loader(self, S, group, epoch):
        c = self.config
        batch_size = min(c.train_batch_size, max(1, int(S.numel())))
        sampler = StratifiedBatchSampler(
            S, group[S], batch_size=batch_size, drop_last=True, seed=c.seed)
        sampler.set_epoch(epoch)
        if not sampler.stratified:
            print('  [warn] reliable set too small / a stratum is empty: '
                  'falling back to plain random mini-batches.')
        return DataLoader(
            self.trainset, batch_sampler=sampler,
            num_workers=c.num_workers, pin_memory=False)

    def train_epoch(self, cues, group, S, mu, epoch):
        c = self.config
        loader = self._stratified_loader(S, group, epoch)
        self._set_eval_mode()

        logs: Dict[str, List[float]] = {
            key: [] for key in
            ('loss', 'intra', 'inter', 'anc', 'ord',
             'D_lm', 'D_lh', 'D_mh')
        }
        n_skipped_ord = 0
        pbar = tqdm(loader, total=len(loader), ncols=100)
        for data in pbar:
            idx = data['index']
            patch = data['patch'].to(self.device)
            weak, strong = self._distortion_views(data, idx)

            z = _pool_feature(self.model(patch)[1])
            z_w = _pool_feature(self.model(weak)[1])
            z_s = _pool_feature(self.model(strong)[1])
            z_t = self.proj_head(z)
            z_w_t = self.proj_head(z_w)
            z_s_t = self.proj_head(z_s)

            # 两个排序目标都按论文公式在 B 上等权平均，C_rot 不是损失权重。
            rank_out = self.rank_loss_fn(z_t, z_w_t, z_s_t)
            loss_intra = rank_out['loss_rank']

            gc_out = self.gc_loss_fn(
                z_t, group[idx].to(self.device),
                cues.y_hat[idx].to(self.device),
                mu=mu.to(self.device))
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

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        labels = np.zeros(len(self.testset))
        y_pred = np.zeros(len(self.testset))
        pbar = tqdm(self.test_loader, total=len(self.test_loader),
                    desc='Evaluate', ncols=100)
        for i, data in enumerate(pbar):
            patch = data['patch'].to(self.device)
            labels[i] = data['gt_label'].item()
            y_pred[i] = self.model(patch)[0].item()
        pbar.close()

        try:
            y_pred = fit_function(labels, y_pred)
        except Exception as exc:
            print('[warn] logistic fitting failed ({}); using raw predictions.'
                  .format(exc))

        rmse = float(np.sqrt(((y_pred - labels) ** 2).mean()))
        if len(labels) < 2:
            return [0.0, 0.0, 0.0, rmse]
        srcc = stats.spearmanr(y_pred, labels)[0]
        plcc = stats.pearsonr(y_pred, labels)[0]
        krcc = stats.kendalltau(y_pred, labels)[0]
        return [float(srcc), float(plcc), float(krcc), rmse]

    def run(self):
        c = self.config
        for key, value in vars(c).items():
            print(key, ':', value)
        print('-' * 30)

        print('=========== Selecting perturbation types with the frozen '
              'source model ===========')
        self.perturbation_choice = self.select_perturbation_types()
        counts = torch.bincount(
            self.perturbation_choice,
            minlength=len(self.perturbation_types)).tolist()
        print('selected perturbation types:',
              dict(zip(self.perturbation_types, counts)))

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
                    '[Epoch {}] gamma={:.2f}, order-consistent={}/{}, '
                    'reliable |S|={}/{} ({:.1%}), '
                    '|G_lo|/|G_mid|/|G_hi|={}/{}/{}, '
                    'C_rot mean={:.4f}, d mean={:+.4f}, '
                    'mu={:.3f}/{:.3f}/{:.3f}'.format(
                        epoch, gamma, int(cues.gate.sum()),
                        len(self.trainset), S.numel(), len(self.trainset),
                        S.numel() / max(len(self.trainset), 1),
                        counts[0], counts[1], counts[2],
                        cues.c_rot[S].mean(), cues.drop[S].mean(),
                        mu[0], mu[1], mu[2]))

                start = time.time()
                logs, n_skipped_ord = self.train_epoch(
                    cues, group, S, mu, epoch)
                mean = lambda values: float(
                    sum(values) / max(len(values), 1))
                print('Epoch %d averaged training loss: %.4f '
                      '(intra %.4f; inter %.4f = anc %.4f + ord %.4f)'
                      % (epoch + 1, mean(logs['loss']),
                         mean(logs['intra']), mean(logs['inter']),
                         mean(logs['anc']), mean(logs['ord'])), flush=True)
                print('Epoch %d anchor distances: D_lm=%.4f, D_lh=%.4f, '
                      'D_mh=%.4f; ordinal skipped in %d/%d batches'
                      % (epoch + 1, mean(logs['D_lm']), mean(logs['D_lh']),
                         mean(logs['D_mh']), n_skipped_ord,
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

            start = time.time()
            metrics = self.evaluate()
            print('Epoch %d testing time cost: %.4f seconds'
                  % (epoch + 1, time.time() - start))
            print('SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, and RMSE: {:.4f}'
                  .format(*metrics), flush=True)

            if metrics[0] > best_test_criterion:
                best_test_criterion = metrics[0]
                best_test = list(metrics)
                ckpt_name = '{}_to_{}_fold_{}_best.pth'.format(
                    c.source_database, c.target_database, self.fold)
                ckpt_path = os.path.join(c.save_path, ckpt_name)
                torch.save(_unwrap(self.model).state_dict(), ckpt_path)
                proj_path = os.path.join(
                    c.save_path, ckpt_name.replace('.pth', '_proj.pth'))
                torch.save(self.proj_head.state_dict(), proj_path)
                print('Saving best model to', ckpt_path)
                print('Saving projection head to', proj_path)
            else:
                print('SRCC did not improve from {:.4f}; checkpoint not '
                      'updated.'.format(best_test_criterion))
        return best_test


def main(config, i_fold):
    return DBRSFDA_3DTA(config, i_fold).run()


def build_argparser():
    parser = argparse.ArgumentParser(
        description='3DTA-SFDA: D^2-PCQA for point-cloud quality assessment')
    parser.add_argument('--source_database', type=str, default='WPC')
    parser.add_argument('--target_database', type=str, default='SJTU')
    parser.add_argument('--target_patch_root', type=str, default=None,
                        help='default: /media/vcg8009/Data/xbx/data/<db>/patch_72_10000')
    parser.add_argument('--test_patch_root', type=str, default=None)
    parser.add_argument('--load_path', type=str,
                        default=os.path.join(
                            SCRIPT_DIR, 'trained_ckpt', 'source_model',
                            'WPC_fold_1_best.pth'))
    parser.add_argument('--save_path', type=str,
                        default=os.path.join(
                            SCRIPT_DIR, 'trained_ckpt', 'sfda'))

    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--patch_seed', type=int, default=42)
    parser.add_argument('--max_samples', type=int, default=None,
                        help='debug: limit samples per split')
    parser.add_argument('--multi_gpu', action='store_true', default=False)
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0])
    parser.add_argument('--seed', type=int, default=2023)

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--train_batch_size', type=int, default=8)
    parser.add_argument('--k_fold', type=int, default=1)

    parser.add_argument('--point_num', type=int, default=1024)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--patch_length_read', type=int, default=6,
                        help='patches per sample used during adaptation')
    parser.add_argument('--eval_patch_length', type=int, default=None,
                        help='patches per sample for evaluation; None = all')

    parser.add_argument('--num_rotations', type=int, default=2)
    parser.add_argument('--perturbation_types', type=str, nargs='+',
                        default=['gaussian', 'gpcc'])
    parser.add_argument('--score_L', type=float, default=1.0)

    parser.add_argument('--lambda_rank', type=float, default=0.6)
    parser.add_argument('--lambda_gc', type=float, default=0.4)

    parser.add_argument('--tau_gc', type=float, default=0.1)
    parser.add_argument('--eta', type=float, default=0.5)
    parser.add_argument('--rho', type=float, default=1.0 / 3.0)
    parser.add_argument('--ord_margin', type=float, default=0.1)
    parser.add_argument('--lambda_ord', type=float, default=1.0)

    parser.add_argument('--norm_scope', type=str, default='all',
                        choices=['all', 'last_stage'])

    parser.add_argument('--gamma_init', type=float, default=0.3)
    parser.add_argument('--gamma_delta', type=float, default=0.1)
    return parser


if __name__ == '__main__':
    config = build_argparser().parse_args()
    set_rand_seed(seed=config.seed)

    results = np.empty(shape=[0, 4])
    for i_fold in range(1, config.k_fold + 1):
        best_test = main(config, i_fold)
        print('--------------------------------------------The {}-th Fold---------'
              '--------------------------------'.format(i_fold))
        print('Training completed.')
        print('The best training result SRCC: {:.4f}, PLCC: {:.4f}, '
              'KRCC: {:.4f}, and RMSE: {:.4f}'.format(*best_test))
        results = np.concatenate(
            (results, np.array([best_test])), axis=0)
        print('-------------------------------------------------------------------'
              '------------------------------------')

    print('==============================done==============================')
    print('The mean best result:', np.mean(results, axis=0))
    print('The median best result:', np.median(results, axis=0))
