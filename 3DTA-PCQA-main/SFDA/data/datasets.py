"""3DTA-SFDA 数据集。

数据组织与 GMS-SFDA 的 ``QMM_Dataset_rotate_and_distort`` 对应：
    · 原始视图：  ``<patch_root>/<sample>/<sample>__<k>.npy``
    · 旋转视图：  ``<patch_root>_rotate1/...``
    · 失真视图：  ``<patch_root>_gaussian_low/...`` 等
每个视图读取相同 patch 索引，并使用相同的点采样随机种子，使不同视图
尽可能只相差几何旋转或失真本身。

MOS 全部按 0-1 标尺使用（3DTA 原始 datainfo 已经是 0-1）。
"""

import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _read_csv(csv_file):
    df = pd.read_csv(csv_file, encoding='utf-8-sig')
    names = df['name'].values
    mos = df['mos'].values
    return names, mos


def _stem(name):
    return os.path.splitext(str(name))[0]


def _patch_files(root, stem):
    folder = os.path.join(root, stem)
    if not os.path.isdir(folder):
        raise FileNotFoundError('patch folder not found: {}'.format(folder))
    files = [f for f in os.listdir(folder) if f.startswith(stem + '__')
             and f.endswith('.npy')]

    def _key(fname):
        try:
            return int(os.path.splitext(fname)[0].rsplit('__', 1)[1])
        except (IndexError, ValueError):
            return 0

    files.sort(key=_key)
    if not files:
        raise FileNotFoundError('no patch .npy in {}'.format(folder))
    return [os.path.join(folder, f) for f in files]


def _load_patch(path, point_num, seed):
    """读取一个 patch 并采样固定点数。"""
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise ValueError('patch {} has unexpected shape {}'.format(path, arr.shape))
    arr = arr[:, :6]
    rng = np.random.RandomState(seed)
    n = arr.shape[0]
    if n >= point_num:
        idx = rng.choice(n, point_num, replace=False)
    else:
        idx = rng.choice(n, point_num, replace=True)
    return arr[idx].T.copy()          # [6, N]


def _choose_patch_indices(n_patches, patch_length_read, train, seed):
    if patch_length_read is None or patch_length_read >= n_patches:
        return list(range(n_patches))
    rng = random.Random(seed)
    ids = list(range(n_patches))
    if train:
        rng.shuffle(ids)
        ids = ids[:patch_length_read]
        ids.sort()
        return ids
    return ids[:patch_length_read]


def _sample_patches(files, patch_ids, point_num, seed):
    return np.stack([
        _load_patch(files[i], point_num=point_num, seed=seed + 100003 * i)
        for i in patch_ids
    ], axis=0)                        # [P, 6, N]


class PatchDataset(Dataset):
    """测试/评估用：一个样本返回 P 个 patch。

    参数
        patch_length_read : None 或 >= patch 总数时使用全部 patch；
                            否则按顺序取前 ``patch_length_read`` 个。
    """

    def __init__(self, csv_file, patch_root, patch_length_read=None,
                 point_num=1024, train=False, seed=42, max_samples=None):
        self.names, self.mos = _read_csv(csv_file)
        if max_samples is not None:
            self.names = self.names[:max_samples]
            self.mos = self.mos[:max_samples]
        self.patch_root = patch_root
        self.patch_length_read = patch_length_read
        self.point_num = int(point_num)
        self.train = bool(train)
        self.seed = int(seed)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        stem = _stem(self.names[index])
        files = _patch_files(self.patch_root, stem)
        patch_ids = _choose_patch_indices(
            len(files), self.patch_length_read, self.train,
            seed=self.seed + index)
        patches = _sample_patches(
            files, patch_ids, self.point_num, seed=self.seed + index)
        return {
            'patch': torch.from_numpy(patches),
            'gt_label': float(self.mos[index]),
            'name': str(self.names[index]),
            'index': index,
        }


class PatchItemDataset(Dataset):
    """源模型训练用：一个 item 是一个 patch（对应 baseline 的 patch 级训练）。"""

    def __init__(self, csv_file, patch_root, patch_num=72, point_num=1024,
                 seed=42, max_samples=None):
        names, mos = _read_csv(csv_file)
        if max_samples is not None:
            names, mos = names[:max_samples], mos[:max_samples]
        self.point_num = int(point_num)
        self.seed = int(seed)
        self.entries = []
        for sample_idx, name in enumerate(names):
            files = _patch_files(patch_root, _stem(name))
            if patch_num is not None:
                files = files[:int(patch_num)]
            for path in files:
                self.entries.append((sample_idx, path, float(mos[sample_idx]),
                                     str(name)))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        sample_idx, path, mos, name = self.entries[index]
        patch = _load_patch(path, self.point_num,
                            seed=self.seed + sample_idx)
        return (torch.from_numpy(patch), float(mos), sample_idx, name)


class PatchDatasetRotateDistort(Dataset):
    """SFDA 适配用：同一样本返回原始 + 旋转 + 弱/强失真视图。"""

    DEFAULT_SUFFIXES = (
        '', '_rotate1', '_rotate2',
        '_gaussian_low', '_gaussian_high', '_gpcc_low', '_gpcc_high',
    )

    def __init__(self, csv_file, patch_root, view_suffixes=None,
                 patch_length_read=6, point_num=1024, seed=42,
                 patch_seed=42, max_samples=None):
        self.names, self.mos = _read_csv(csv_file)
        if max_samples is not None:
            self.names = self.names[:max_samples]
            self.mos = self.mos[:max_samples]
        self.patch_root = patch_root
        if view_suffixes is None:
            view_suffixes = self.DEFAULT_SUFFIXES
        self.view_suffixes = list(view_suffixes)
        if '' not in self.view_suffixes:
            self.view_suffixes = [''] + self.view_suffixes
        self.rotation_suffixes = [
            s for s in self.view_suffixes if s.startswith('_rotate')]
        self.patch_length_read = patch_length_read
        self.point_num = int(point_num)
        self.seed = int(seed)
        self.patch_seed = int(patch_seed)

    def __len__(self):
        return len(self.names)

    @property
    def rotation_keys(self):
        return ['patch' + s for s in self.rotation_suffixes]

    def _root(self, suffix):
        return self.patch_root + suffix

    def __getitem__(self, index):
        stem = _stem(self.names[index])
        base_files = _patch_files(self._root(''), stem)
        patch_ids = _choose_patch_indices(
            len(base_files), self.patch_length_read, train=True,
            seed=self.patch_seed + index)

        views = []
        for suffix in self.view_suffixes:
            files = _patch_files(self._root(suffix), stem)
            if len(files) != len(base_files):
                raise ValueError(
                    'view {!r} of {!r} has {} patches, expected {}'
                    .format(suffix, stem, len(files), len(base_files)))
            views.append(_sample_patches(
                files, patch_ids, self.point_num, seed=self.seed + index))

        data = {
            'patch': torch.from_numpy(views[0]),
            'gt_label': float(self.mos[index]),
            'name': str(self.names[index]),
            'index': index,
        }
        for suffix, arr in zip(self.view_suffixes[1:], views[1:]):
            data['patch' + suffix] = torch.from_numpy(arr)
        return data
