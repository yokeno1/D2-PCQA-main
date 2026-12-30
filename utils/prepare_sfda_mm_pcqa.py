"""为 MM-PCQA-SFDA 生成旋转 / 失真视图的两路输入。

MM-PCQA 每个样本需要：
    1. 6 视角投影图：<img_root>/<name>.ply/0..5.png
    2. 点云 patch：  <patch_root>/<stem>.npy  (P, 2048, 3)

本脚本直接复用 baseline 的：
    · utils/get_projections.py::camera_rotation
    · utils/get_patch.py::knn_patch

输出目录（与 GMS-SFDA 后缀约定一致）：

    /media/vcg8009/Data/xbx/data/mm_pcqa_data/sjtu/
        img/  patch/                      (original)
        img_rotate1/  patch_rotate1/
        img_rotate2/  patch_rotate2/
        img_gaussian_low/  patch_gaussian_low/
        ...

示例（服务器）：
    python utils/prepare_sfda_mm_pcqa.py \
        --dataset_root /media/vcg8009/Data/xbx/data/sjtu \
        --mm_root /media/vcg8009/Data/xbx/data/mm_pcqa_data/sjtu \
        --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high

本地小批量验证：
    python utils/prepare_sfda_mm_pcqa.py \
        --dataset_root /mnt/f/xbx/data/sjtu \
        --mm_root /tmp/opencode/mm_sfda --views rotate1 --limit 1
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from get_patch import knn_patch
from get_projections import camera_rotation


PRESET_VIEWS = {
    'original': ('Distortion_ply', '', ''),
    'rotate1': ('Distortion_ply_rotated/rotate1', 'img_rotate1', 'patch_rotate1'),
    'rotate2': ('Distortion_ply_rotated/rotate2', 'img_rotate2', 'patch_rotate2'),
    'gaussian_low': (
        'Distortion_ply_distorted/Distortion_ply_gaussian/low',
        'img_gaussian_low', 'patch_gaussian_low'),
    'gaussian_high': (
        'Distortion_ply_distorted/Distortion_ply_gaussian/high',
        'img_gaussian_high', 'patch_gaussian_high'),
    'gpcc_low': (
        'Distortion_ply_distorted/Distortion_ply_gpcc/low',
        'img_gpcc_low', 'patch_gpcc_low'),
    'gpcc_high': (
        'Distortion_ply_distorted/Distortion_ply_gpcc/high',
        'img_gpcc_high', 'patch_gpcc_high'),
}


def _patch_worker(args):
    ply_path, out_path, npoint = args
    if os.path.exists(out_path):
        return os.path.basename(ply_path), 'skip'
    patch = knn_patch(ply_path, patch_size=int(npoint))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, patch.astype(np.float32))
    return os.path.basename(ply_path), 'ok'


def process_view(view, src_dir, img_out, patch_out, args):
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(
            'view {} source not found: {}'.format(view, src_dir))
    files = sorted(f for f in os.listdir(src_dir)
                   if f.lower().endswith('.ply'))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print('[{}] no .ply files in {}'.format(view, src_dir))
        return

    print('[{}] {} files'.format(view, len(files)))
    start = time.time()

    if args.mode in ('both', 'projection'):
        os.makedirs(img_out, exist_ok=True)
        for i, fname in enumerate(files, 1):
            stem = os.path.splitext(fname)[0]
            target = os.path.join(img_out, fname)
            if os.path.isdir(target) and not args.overwrite:
                print('  [proj {}/{}] skip {}'.format(i, len(files), fname))
                continue
            os.makedirs(target, exist_ok=True)
            print('  [proj {}/{}] {}'.format(i, len(files), fname))
            camera_rotation('ply', os.path.join(src_dir, fname), target)

    if args.mode in ('both', 'patch'):
        os.makedirs(patch_out, exist_ok=True)
        worker_args = []
        for fname in files:
            stem = os.path.splitext(fname)[0]
            out_path = os.path.join(patch_out, stem + '.npy')
            worker_args.append(
                (os.path.join(src_dir, fname), out_path, args.npoint))

        if args.num_workers <= 1:
            for i, a in enumerate(worker_args, 1):
                name, status = _patch_worker(a)
                if status == 'ok':
                    print('  [patch {}/{}] {}'.format(i, len(files), name))
        else:
            with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                futures = {ex.submit(_patch_worker, a): a for a in worker_args}
                for i, fut in enumerate(as_completed(futures), 1):
                    name, status = fut.result()
                    if status == 'ok':
                        print('  [patch {}/{}] {}'.format(i, len(files), name))

    print('[{}] done in {:.1f}s'.format(view, time.time() - start))


def resolve_views(args):
    views = args.views or [
        'rotate1', 'rotate2', 'gaussian_low', 'gaussian_high',
        'gpcc_low', 'gpcc_high']
    tasks = []
    for view in views:
        if view not in PRESET_VIEWS:
            raise ValueError(
                'unknown view {!r}; choose from {}'
                .format(view, sorted(PRESET_VIEWS)))
        src_rel, img_sub, patch_sub = PRESET_VIEWS[view]
        if args.source_root and len(views) == 1:
            src = args.source_root
        else:
            src = os.path.join(args.dataset_root, src_rel)
        if img_sub == '' and patch_sub == '':
            img_out = os.path.join(args.mm_root, 'img')
            patch_out = os.path.join(args.mm_root, 'patch')
        else:
            img_out = os.path.join(args.mm_root, img_sub)
            patch_out = os.path.join(args.mm_root, patch_sub)
        tasks.append((view, src, img_out, patch_out))
    return tasks


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Prepare MM-PCQA projection + patch inputs for SFDA views')
    parser.add_argument('--dataset_root', type=str,
                        default='/media/vcg8009/Data/xbx/data/sjtu')
    parser.add_argument('--mm_root', type=str,
                        default='/media/vcg8009/Data/xbx/data/mm_pcqa_data/sjtu')
    parser.add_argument('--views', type=str, nargs='+', default=None)
    parser.add_argument('--source_root', type=str, default=None,
                        help='override source root (single view only)')
    parser.add_argument('--mode', type=str, default='both',
                        choices=['both', 'projection', 'patch'])
    parser.add_argument('--npoint', type=int, default=2048)
    parser.add_argument('--num_workers', type=int, default=4,
                        help='workers for patch sampling (projection is serial)')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true')
    return parser


if __name__ == '__main__':
    args = build_argparser().parse_args()
    for view, src, img_out, patch_out in resolve_views(args):
        process_view(view, src, img_out, patch_out, args)
