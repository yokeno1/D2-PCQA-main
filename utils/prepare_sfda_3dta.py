"""为 3DTA-SFDA 生成旋转 / 失真视图的 patch 输入。

3DTA 的输入是每个点云样本的 N 个 patch (``.npy``)。本脚本复用
``3DTA-PCQA-main/Baseline/1_pc_to_patch.py`` 的流程：

    1. 读取 .ply（XYZ + RGB）
    2. xyz 归一化到 1..2001
    3. FPS 选 center_points 个中心
    4. KDTree 取 k_nearest 个近邻
    5. 保存为 <out>/<stem>/<stem>__<k>.npy

视图目录按 GMS-SFDA 的后缀约定输出，例如：

    /media/vcg8009/Data/xbx/data/sjtu/
        patch_72_10000                 (original)
        patch_72_10000_rotate1
        patch_72_10000_rotate2
        patch_72_10000_gaussian_low
        patch_72_10000_gaussian_high
        patch_72_10000_gpcc_low
        patch_72_10000_gpcc_high

同一个样本在所有视图中使用相同的随机种子，使 FPS 中心尽量对应同一批点。

示例（服务器）：
    python utils/prepare_sfda_3dta.py \
        --dataset_root /media/vcg8009/Data/xbx/data/sjtu \
        --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high

本地小批量验证：
    python utils/prepare_sfda_3dta.py \
        --dataset_root /mnt/f/xbx/data/sjtu --views rotate1 \
        --output_root /tmp/opencode/patch_rotate1 --limit 1
"""

import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.neighbors import KDTree

try:
    import open3d as o3d
except ImportError:
    o3d = None

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def load_point_cloud(path):
    """读取点云，返回 (N, 3+) float32；颜色统一到 0-255 以对齐 3DTA baseline。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        points = np.load(path).astype(np.float32)
    elif ext in ('.txt', '.xyz'):
        points = np.loadtxt(path, dtype=np.float32)
    elif ext == '.ply':
        if o3d is None:
            from add_distort import load_point_cloud as _load
            points = _load(path).astype(np.float32)
            if points.shape[1] > 3:
                points[:, 3:6] = points[:, 3:6] * 255.0
            return points
        pcd = o3d.io.read_point_cloud(path)
        xyz = np.asarray(pcd.points, dtype=np.float32)
        if pcd.has_colors():
            rgb = np.asarray(pcd.colors, dtype=np.float32) * 255.0
            points = np.concatenate([xyz, rgb], axis=1)
        else:
            points = xyz
    else:
        raise ValueError('unsupported point cloud format: {}'.format(ext))

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('{} is not a valid (N, 3+) point cloud'.format(path))
    if points.shape[1] < 6:
        pad = np.zeros((points.shape[0], 6 - points.shape[1]),
                       dtype=np.float32)
        points = np.concatenate([points, pad], axis=1)
    return points.astype(np.float32)


def xyz_1_2001(xyz):
    new_xyz = np.copy(xyz)
    new_xyz = new_xyz - new_xyz.min()
    scale = xyz.max() - xyz.min()
    if scale <= 0:
        scale = 1.0
    new_xyz = new_xyz / scale
    return new_xyz * 2000 + 1


def farthest_point_sample(point, npoint, seed):
    """FPS，随机起点由 seed 固定，保证不同视图选到对应的中心点。"""
    n, _ = point.shape
    xyz = point[:, :3]
    if n <= npoint:
        idx = np.resize(np.arange(n), npoint)
        return point[idx]
    rng = np.random.RandomState(seed & 0x7fffffff)
    centroids = np.zeros((npoint,), dtype=np.int64)
    distance = np.ones((n,), dtype=np.float64) * 1e10
    farthest = rng.randint(0, n)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, axis=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = int(np.argmax(distance, -1))
    return point[centroids]


def create_patch(ply_path, out_root, center_points, k_nearest, seed,
                 overwrite=False):
    stem = os.path.splitext(os.path.basename(ply_path))[0]
    folder = os.path.join(out_root, stem)
    if os.path.isdir(folder) and not overwrite:
        return stem, 0, 'skip'
    os.makedirs(folder, exist_ok=True)

    point_cloud = load_point_cloud(ply_path)
    point_cloud[:, 0:3] = xyz_1_2001(point_cloud[:, 0:3])
    points = point_cloud[:, 0:3]
    kd_tree = KDTree(points)

    sample_seed = (int(seed) + (zlib.crc32(stem.encode('utf-8')) & 0x7fffffff))
    centers = farthest_point_sample(
        point_cloud, int(center_points), sample_seed)

    for m, center in enumerate(centers):
        center = center[0:3]
        filename = os.path.join(folder, '{}__{}'.format(stem, m))
        if point_cloud.shape[0] < 10001:
            kpoint = point_cloud
        else:
            _, knn_idx = kd_tree.query(
                X=[center], k=int(k_nearest))
            kpoint = point_cloud[knn_idx[0]][:, :6]
        np.save(filename, kpoint.astype(np.float32))
    return stem, len(centers), 'ok'


def _worker(args):
    return create_patch(*args)


PRESET_VIEWS = {
    'original': (
        'Distortion_ply',
        'patch_72_10000',
    ),
    'rotate1': (
        'Distortion_ply_rotated/rotate1',
        'patch_72_10000_rotate1',
    ),
    'rotate2': (
        'Distortion_ply_rotated/rotate2',
        'patch_72_10000_rotate2',
    ),
    'gaussian_low': (
        'Distortion_ply_distorted/Distortion_ply_gaussian/low',
        'patch_72_10000_gaussian_low',
    ),
    'gaussian_high': (
        'Distortion_ply_distorted/Distortion_ply_gaussian/high',
        'patch_72_10000_gaussian_high',
    ),
    'gpcc_low': (
        'Distortion_ply_distorted/Distortion_ply_gpcc/low',
        'patch_72_10000_gpcc_low',
    ),
    'gpcc_high': (
        'Distortion_ply_distorted/Distortion_ply_gpcc/high',
        'patch_72_10000_gpcc_high',
    ),
}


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
        src_rel, out_rel = PRESET_VIEWS[view]
        src = args.source_root or os.path.join(args.dataset_root, src_rel)
        out = args.output_root or os.path.join(args.dataset_root, out_rel)
        tasks.append((view, src, out))
    return tasks


def run_view(view, src, out, args):
    if not os.path.isdir(src):
        raise FileNotFoundError(
            'view {} source not found: {}'.format(view, src))
    files = sorted(f for f in os.listdir(src)
                   if f.lower().endswith(args.ext))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print('[{}] no {} files in {}'.format(view, args.ext, src))
        return
    os.makedirs(out, exist_ok=True)
    print('[{}] {} files -> {}'.format(view, len(files), out))

    worker_args = [
        (os.path.join(src, f), out, args.center_points, args.k_nearest,
         args.seed, args.overwrite)
        for f in files
    ]
    start = time.time()
    if args.num_workers <= 1:
        for i, a in enumerate(worker_args, 1):
            stem, n, status = _worker(a)
            if status == 'ok':
                print('  [{}/{}] {} -> {} patches'.format(i, len(files), stem, n))
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futures = {ex.submit(_worker, a): a for a in worker_args}
            for i, fut in enumerate(as_completed(futures), 1):
                stem, n, status = fut.result()
                if status == 'ok':
                    print('  [{}/{}] {} -> {} patches'
                          .format(i, len(files), stem, n))
    print('[{}] done in {:.1f}s'.format(view, time.time() - start))


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Prepare 3DTA patch inputs for SFDA views')
    parser.add_argument('--dataset_root', type=str,
                        default='/media/vcg8009/Data/xbx/data/sjtu')
    parser.add_argument('--views', type=str, nargs='+', default=None,
                        help='subset of {}'.format(sorted(PRESET_VIEWS)))
    parser.add_argument('--source_root', type=str, default=None,
                        help='override source root (single view / custom path)')
    parser.add_argument('--output_root', type=str, default=None,
                        help='override output patch root')
    parser.add_argument('--center_points', type=int, default=72)
    parser.add_argument('--k_nearest', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ext', type=str, default='.ply')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true')
    return parser


if __name__ == '__main__':
    args = build_argparser().parse_args()
    tasks = resolve_views(args)
    for view, src, out in tasks:
        run_view(view, src, out, args)
