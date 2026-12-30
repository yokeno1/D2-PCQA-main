"""MM-PCQA-SFDA 数据集。

每个样本同时返回：
    · 6 视角投影图 ``<name>.ply/0..V-1.png``
    · 若干点云 patch ``<stem>.npy`` -> [P, 3, N]

适配数据集会把原始、旋转、弱/强失真视图放在同一个 dict 中，键名与
GMS-SFDA 一致：``image`` / ``image_rotate1`` / ``image_gaussian_low`` ...
点云对应键为 ``point`` / ``point_rotate1`` / ...

MOS 统一归一化到 0-1：若 CSV 中的 MOS 大于 1.5，则按 0-100 标尺除以 100。
"""

import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(224, pad_if_needed=True, fill=0,
                          padding_mode='constant'),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _read_csv(csv_file):
    df = pd.read_csv(csv_file, encoding='utf-8-sig')
    names = df['name'].values
    mos = df['mos'].values.astype(np.float64)
    if len(mos) and np.nanmax(mos) > 1.5:
        mos = mos / 100.0
    return names, mos


def _stem(name):
    return os.path.splitext(str(name))[0]


def _load_images(img_root, name, img_length_read, transform):
    frames_dir = os.path.join(img_root, name)
    tensors = []
    for i in range(img_length_read):
        path = os.path.join(frames_dir, '{}.png'.format(i))
        if not os.path.exists(path):
            raise FileNotFoundError('image not found: {}'.format(path))
        image = Image.open(path).convert('RGB')
        tensors.append(transform(image))
    return torch.stack(tensors, dim=0)      # [V, 3, 224, 224]


def _load_patches(patch_root, stem, patch_length_read, npoint, train, seed):
    path = os.path.join(patch_root, stem + '.npy')
    if not os.path.exists(path):
        raise FileNotFoundError('patch not found: {}'.format(path))
    points = np.load(path).astype(np.float32)
    if points.ndim != 3 or points.shape[-1] < 3:
        raise ValueError('patch {} has unexpected shape {}'
                         .format(path, points.shape))
    points = points[:, :, :3]

    n_patches = points.shape[0]
    rng = random.Random(seed)
    if patch_length_read is None or patch_length_read >= n_patches:
        ids = list(range(n_patches))
    else:
        ids = list(range(n_patches))
        if train:
            rng.shuffle(ids)
            ids = sorted(ids[:patch_length_read])
        else:
            ids = ids[:patch_length_read]

    selected = points[ids]                 # [P, M, 3]
    out = np.zeros((len(ids), 3, npoint), dtype=np.float32)
    for i, arr in enumerate(selected):
        r = np.random.RandomState(seed + 100003 * i)
        n = arr.shape[0]
        if n >= npoint:
            idx = r.choice(n, npoint, replace=False)
        else:
            idx = r.choice(n, npoint, replace=True)
        out[i] = arr[idx].T
    return torch.from_numpy(out), ids


class MMDataset(Dataset):
    def __init__(self, csv_file, img_root, patch_root, img_length_read=6,
                 patch_length_read=6, npoint=2048, train=False, seed=42,
                 transform=None, max_samples=None):
        self.names, self.mos = _read_csv(csv_file)
        if max_samples is not None:
            self.names = self.names[:max_samples]
            self.mos = self.mos[:max_samples]
        self.img_root = img_root
        self.patch_root = patch_root
        self.img_length_read = int(img_length_read)
        self.patch_length_read = patch_length_read
        self.npoint = int(npoint)
        self.train = bool(train)
        self.seed = int(seed)
        self.transform = transform or (
            TRAIN_TRANSFORM if train else EVAL_TRANSFORM)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = str(self.names[index])
        stem = _stem(name)
        image = _load_images(
            self.img_root, name, self.img_length_read, self.transform)
        point, _ = _load_patches(
            self.patch_root, stem, self.patch_length_read,
            self.npoint, self.train, seed=self.seed + index)
        return {
            'image': image,
            'point': point,
            'gt_label': float(self.mos[index]),
            'name': name,
            'index': index,
        }


class MMDatasetRotateDistort(Dataset):
    DEFAULT_SUFFIXES = (
        '', '_rotate1', '_rotate2',
        '_gaussian_low', '_gaussian_high', '_gpcc_low', '_gpcc_high',
    )

    def __init__(self, csv_file, img_root, patch_root, view_suffixes=None,
                 img_length_read=6, patch_length_read=6, npoint=2048,
                 seed=42, patch_seed=42, transform=None, max_samples=None):
        self.names, self.mos = _read_csv(csv_file)
        if max_samples is not None:
            self.names = self.names[:max_samples]
            self.mos = self.mos[:max_samples]
        self.img_root = img_root
        self.patch_root = patch_root
        if view_suffixes is None:
            view_suffixes = self.DEFAULT_SUFFIXES
        self.view_suffixes = list(view_suffixes)
        if '' not in self.view_suffixes:
            self.view_suffixes = [''] + self.view_suffixes
        self.rotation_suffixes = [
            s for s in self.view_suffixes if s.startswith('_rotate')]
        self.img_length_read = int(img_length_read)
        self.patch_length_read = patch_length_read
        self.npoint = int(npoint)
        self.seed = int(seed)
        self.patch_seed = int(patch_seed)
        self.transform = transform or EVAL_TRANSFORM

    def __len__(self):
        return len(self.names)

    @property
    def rotation_keys(self):
        keys = []
        for s in self.rotation_suffixes:
            keys.extend(['image' + s, 'point' + s])
        return keys

    def __getitem__(self, index):
        name = str(self.names[index])
        stem = _stem(name)

        # 所有视图共享同一组 patch 索引与点采样种子。
        data = {
            'gt_label': float(self.mos[index]),
            'name': name,
            'index': index,
        }
        for suffix in self.view_suffixes:
            image = _load_images(
                self.img_root + suffix, name, self.img_length_read,
                self.transform)
            point, _ = _load_patches(
                self.patch_root + suffix, stem, self.patch_length_read,
                self.npoint, train=True, seed=self.patch_seed + index)
            key_img = 'image' if suffix == '' else 'image' + suffix
            key_pc = 'point' if suffix == '' else 'point' + suffix
            data[key_img] = image
            data[key_pc] = point
        return data
