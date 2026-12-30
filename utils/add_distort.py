"""Add distortions to point clouds.

Supported distortion types, selected with ``--distortion``:

  * ``gaussian`` : add zero-mean Gaussian noise to the point coordinates.
  * ``gpcc``     : G-PCC (MPEG Geometry-based Point Cloud Compression) distortion,
                   produced with the tmc13 reference software: the modern single
                   ``tmc3`` binary (auto-detected) or the classic
                   ``pccappencoder`` + ``pccappdecoder`` pair. If no G-PCC tool is
                   available it automatically falls back to a pure-Python
                   octree/voxel geometry quantizer that mimics G-PCC geometry
                   coding (see ``--gpcc_backend``).

Both a single file and a whole folder can be processed. The distorted point
clouds are written to ``--output_path``, keeping the original file name (an
optional ``--suffix`` like ``_gaussian`` / ``_gpcc`` can be appended).

PLY I/O uses ``open3d`` when it is importable and otherwise a pure-Python
fallback, so the script runs with only ``numpy``.

All parameters live in the argparse block at the bottom; run
``python utils/add_distort.py -h`` to see them.
"""

import argparse
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np


# --------------------------------------------------------------------------- #
# Point cloud I/O
# --------------------------------------------------------------------------- #
def load_point_cloud(filepath):
    """Load a point cloud as (N, 3+) float32, first 3 columns are XYZ,
    following columns are color in [0, 1] if the file has colors."""
    if os.path.isdir(filepath):
        raise IsADirectoryError(
            f"'{filepath}' is a directory, not a point cloud file. "
            "Pass the folder to --source_path so all files inside are processed.")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Point cloud not found: '{filepath}'")

    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.npy':
        points = np.load(filepath).astype(np.float32)
    elif ext in ('.txt', '.xyz'):
        points = np.loadtxt(filepath, dtype=np.float32)
    elif ext == '.ply':
        try:
            import open3d as o3d
        except ImportError:
            points = load_ply_fallback(filepath)
        else:
            pcd = o3d.io.read_point_cloud(filepath)
            points = np.asarray(pcd.points, dtype=np.float32)
            if pcd.has_colors():
                colors = np.asarray(pcd.colors, dtype=np.float32)
                points = np.hstack([points, colors])
    else:
        # Fall back to open3d for any other format it may support
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(filepath)
        points = np.asarray(pcd.points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(
            f"'{filepath}' did not yield a valid (N, 3+) point cloud "
            f"(got shape {getattr(points, 'shape', None)}).")
    if points.shape[0] == 0:
        raise ValueError(f"'{filepath}' contains no points.")
    return points


def save_point_cloud(point_cloud, filepath, ascii=False):
    """Save an (N, 3+) array to disk (.npy / .txt / .xyz / .ply)."""
    ext = os.path.splitext(filepath)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    if ext == '.npy':
        np.save(filepath, point_cloud)
        return
    if ext in ('.txt', '.xyz'):
        np.savetxt(filepath, point_cloud, fmt='%.6f')
        return
    if ext == '.ply':
        try:
            import open3d as o3d
        except ImportError:
            save_ply_fallback(point_cloud, filepath)
            return
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud[:, :3])
        if point_cloud.shape[1] > 3:
            colors = point_cloud[:, 3:6]
            if colors.max() > 1.0:
                colors = colors / 255.0
            pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(filepath, pcd, write_ascii=ascii)
        return

    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_cloud[:, :3])
    o3d.io.write_point_cloud(filepath, pcd, write_ascii=ascii)


# ---- Pure-Python PLY fallback (no open3d needed) -------------------------- #
_PLY_TYPE_MAP = {
    'char': ('b', 1), 'uchar': ('B', 1), 'uint8': ('B', 1), 'int8': ('b', 1),
    'short': ('h', 2), 'ushort': ('H', 2), 'uint16': ('H', 2), 'int16': ('h', 2),
    'int': ('i', 4), 'uint': ('I', 4), 'uint32': ('I', 4), 'int32': ('i', 4),
    'float': ('f', 4), 'float32': ('f', 4), 'double': ('d', 8), 'float64': ('d', 8),
}


def load_ply_fallback(filepath):
    """Load a PLY file (ASCII or binary little-endian) using pure Python."""
    with open(filepath, 'rb') as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                break
            header.append(line.decode('ascii', errors='ignore').strip())
            if line.strip() == b'end_header':
                break

        header_str = '\n'.join(header)
        if 'format ascii' in header_str:
            return _load_ply_ascii(f, header)
        if 'format binary_little_endian' in header_str:
            return _load_ply_binary(f.read(), header)
        raise ValueError(f'Unsupported PLY format: {header_str}')


def _ply_indices(header):
    """Return (vertex_count, prop_names, prop_types) for the vertex element.

    Only the ``element vertex`` section is parsed; later elements (e.g. the
    ``element face`` block written by tmc13's tmc3) and their ``property list``
    lines are ignored, so the vertex stride stays correct.
    """
    vertex_count = 0
    prop_names, prop_types = [], []
    in_vertex = False
    for line in header:
        if line.startswith('element'):
            in_vertex = line.startswith('element vertex')
            if in_vertex:
                vertex_count = int(line.split()[-1])
            continue
        if in_vertex and line.startswith('property'):
            parts = line.split()
            if len(parts) >= 3 and parts[1] != 'list':
                prop_types.append(parts[1])
                prop_names.append(parts[2])
    return vertex_count, prop_names, prop_types


def _ply_attr_indices(prop_names):
    """Locate x/y/z and RGB property indices."""
    xyz = [prop_names.index(a) if a in prop_names else i
           for i, a in enumerate(['x', 'y', 'z'])]
    rgb, rgb_types = [], []
    for name in ['red', 'green', 'blue', 'r', 'g', 'b']:
        if name in prop_names:
            rgb.append(prop_names.index(name))
    return xyz, rgb


def _load_ply_ascii(f, header):
    vertex_count, prop_names, _ = _ply_indices(header)
    xyz_idx, rgb_idx = _ply_attr_indices(prop_names)

    points = np.zeros((vertex_count, 3 + len(rgb_idx)), dtype=np.float32)
    for i in range(vertex_count):
        line = f.readline().decode('ascii', errors='ignore').strip()
        if not line:
            continue
        vals = line.split()
        points[i, 0] = float(vals[xyz_idx[0]])
        points[i, 1] = float(vals[xyz_idx[1]])
        points[i, 2] = float(vals[xyz_idx[2]])
        for j, idx in enumerate(rgb_idx):
            points[i, 3 + j] = float(vals[idx]) / 255.0
    return points


def _load_ply_binary(data, header):
    vertex_count, prop_names, prop_types = _ply_indices(header)
    xyz_idx, rgb_idx = _ply_attr_indices(prop_names)

    fmt = '<' + ''.join(_PLY_TYPE_MAP.get(t, ('f', 4))[0] for t in prop_types)
    stride = sum(_PLY_TYPE_MAP.get(t, ('f', 4))[1] for t in prop_types)

    points = np.zeros((vertex_count, 3 + len(rgb_idx)), dtype=np.float32)
    for i in range(vertex_count):
        vals = struct.unpack_from(fmt, data, i * stride)
        points[i, 0] = vals[xyz_idx[0]]
        points[i, 1] = vals[xyz_idx[1]]
        points[i, 2] = vals[xyz_idx[2]]
        for j, idx in enumerate(rgb_idx):
            val = vals[idx]
            if prop_types[idx] in ('uchar', 'uint8', 'char', 'int8'):
                val = val / 255.0
            points[i, 3 + j] = val
    return points


def save_ply_fallback(point_cloud, filepath):
    """Write an ASCII PLY file (with RGB if present) using pure Python."""
    n = point_cloud.shape[0]
    has_rgb = point_cloud.shape[1] > 3
    colors = point_cloud[:, 3:6]
    if has_rgb and colors.max() > 1.0:
        colors = colors / 255.0

    with open(filepath, 'w') as f:
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write(f'element vertex {n}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        if has_rgb:
            f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write('end_header\n')
        for i in range(n):
            x, y, z = point_cloud[i, 0], point_cloud[i, 1], point_cloud[i, 2]
            if has_rgb:
                r, g, b = (int(np.clip(colors[i, c] * 255, 0, 255)) for c in range(3))
                f.write(f'{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n')
            else:
                f.write(f'{x:.6f} {y:.6f} {z:.6f}\n')


# --------------------------------------------------------------------------- #
# Distortion: Gaussian noise
# --------------------------------------------------------------------------- #
def add_gaussian_noise(point_cloud, sigma=0.01, clip=False, noise_color=False, seed=None):
    """Add zero-mean Gaussian noise to a point cloud.

    The noise is sampled in the object's normalized space so that ``sigma`` is
    relative to the object extent and behaves consistently across models.

    Args:
        point_cloud: (N, 3+) array, first 3 columns are XYZ.
        sigma: standard deviation of the relative noise.
        clip: clip the distorted coordinates back to the original bounding box.
        noise_color: also disturb the RGB channels (kept inside [0, 1]).
        seed: optional RNG seed for reproducibility.

    Returns:
        The distorted point cloud (new array, input is not modified).
    """
    rng = np.random.default_rng(seed)
    result = point_cloud.copy()
    xyz = result[:, :3]

    center = xyz.mean(axis=0)
    scale = np.linalg.norm(xyz - center, axis=1).max()
    if scale == 0:
        scale = 1.0

    noise = rng.normal(0.0, sigma * scale, size=xyz.shape).astype(np.float32)
    xyz = xyz + noise

    if clip:
        xyz = np.clip(xyz, point_cloud[:, :3].min(axis=0), point_cloud[:, :3].max(axis=0))

    result[:, :3] = xyz

    if noise_color and result.shape[1] > 3:
        color_noise = rng.normal(0.0, sigma, size=result[:, 3:].shape).astype(np.float32)
        result[:, 3:] = np.clip(result[:, 3:] + color_noise, 0.0, 1.0)

    return result


# --------------------------------------------------------------------------- #
# Distortion: G-PCC
# --------------------------------------------------------------------------- #
def _resolve_executable(path):
    """Return an absolute path for a binary, or None if it cannot be found."""
    if path is None:
        return None
    resolved = shutil.which(path)
    if resolved is None and os.path.isfile(path):
        resolved = os.path.abspath(path)
    return resolved


# Repo root = <SFDA-main>/utils/.. ; a tmc13 build usually lives next to the repo
# or under the user's home directory.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Extra locations searched when the requested G-PCC tool is not found directly,
# so a local tmc13 build works without passing an absolute path every time.
_TMC3_SEARCH = [
    'tmc3',
    os.path.expanduser('~/tools/mpeg-pcc-tmc13/build/tmc3/tmc3'),
    os.path.expanduser('~/tmc13/build/tmc3/tmc3'),
    os.path.normpath(os.path.join(_REPO_ROOT, '..', 'third_party', 'mpeg-pcc-tmc13', 'build', 'tmc3', 'tmc3')),
    os.path.normpath(os.path.join(_REPO_ROOT, '..', 'third_party', 'mpeg-pcc-tmc13', 'build', 'bin', 'tmc3')),
    'pccappencoder',
    os.path.normpath(os.path.join(_REPO_ROOT, '..', 'third_party', 'mpeg-pcc-tmc13', 'build', 'bin', 'pccappencoder')),
]
_CLASSIC_DEC_SEARCH = [
    'pccappdecoder',
    os.path.normpath(os.path.join(_REPO_ROOT, '..', 'third_party', 'mpeg-pcc-tmc13', 'build', 'bin', 'pccappdecoder')),
]


def _find_executable(preferred, search):
    """Resolve ``preferred`` first, then fall back through ``search``."""
    for candidate in (preferred, *search):
        resolved = _resolve_executable(candidate)
        if resolved is not None:
            return resolved
    return None


def find_gpcc_encoder(preferred):
    """Locate the G-PCC encoder: the given path, else a discovered tmc13 build."""
    return _find_executable(preferred, _TMC3_SEARCH)


def find_gpcc_decoder(preferred):
    """Locate the classic pccappdecoder (only needed for the old tool pair)."""
    return _find_executable(preferred, _CLASSIC_DEC_SEARCH)


# Number of voxels along the longest axis at quant_scale = 1.0
_GPCC_MAX_VOXELS = 1024


def gpcc_approximate(point_cloud, quant_scale=0.5):
    """Pure-Python approximation of G-PCC geometry distortion.

    G-PCC codes geometry with an octree quantizer; this mimics that effect by
    snapping points to a regular voxel grid. The grid resolution along the
    longest axis grows exponentially with ``quant_scale``::

        n_voxels = round(_GPCC_MAX_VOXELS ** quant_scale)

    so smaller ``quant_scale`` => coarser occupancy grid => stronger distortion
    (``quant_scale >= 1`` is lossless). Occupied voxels are de-duplicated and
    color channels are averaged per voxel, as a G-PCC octree decoder would.

    Args:
        point_cloud: (N, 3+) array, first 3 columns are XYZ.
        quant_scale: quantization scale in (0, 1]; smaller = coarser.

    Returns:
        The distorted point cloud (new array, input is not modified).
    """
    quant_scale = float(quant_scale)
    if point_cloud.shape[0] == 0:
        return point_cloud.copy()
    if quant_scale >= 1.0:
        return point_cloud.copy()
    quant_scale = float(np.clip(quant_scale, 1e-6, 1.0))

    xyz = point_cloud[:, :3]
    mn = xyz.min(axis=0)
    extent = float((xyz.max(axis=0) - mn).max())
    if extent == 0:
        return point_cloud.copy()

    n_voxels = max(2, int(round(_GPCC_MAX_VOXELS ** quant_scale)))
    voxel = extent / n_voxels

    keys = np.round((xyz - mn) / voxel).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)

    result = np.zeros((len(uniq), point_cloud.shape[1]), dtype=np.float32)
    result[:, :3] = mn + uniq * voxel  # voxel centers

    if point_cloud.shape[1] > 3:
        counts = np.bincount(inverse, minlength=len(uniq)).astype(np.float32)
        counts[counts == 0] = 1.0
        for c in range(3, point_cloud.shape[1]):
            sums = np.bincount(inverse, weights=point_cloud[:, c], minlength=len(uniq))
            result[:, c] = sums / counts

    return result


def _is_tmc3(path):
    """tmc13's modern tool is a single binary called ``tmc3`` that both encodes
    (``--mode=0``) and decodes (``--mode=1``) and can emit the reconstruction
    itself. Older releases ship separate ``pccappencoder`` / ``pccappdecoder``."""
    return os.path.basename(str(path)).lower().startswith('tmc3')


def gpcc_available(encoder, decoder):
    """True if a usable G-PCC tool (tmc3 or the classic pair) can be located."""
    resolved = find_gpcc_encoder(encoder)
    if resolved is None:
        return False
    if _is_tmc3(resolved):
        return True
    return find_gpcc_decoder(decoder) is not None


def _gpcc_error(encoder, decoder):
    raise FileNotFoundError(
        f"G-PCC tool not found (looked for encoder '{encoder}').\n"
        "Build the MPEG G-PCC reference software (tmc13) and either put the binary "
        "on PATH or point to it explicitly, e.g.\n"
        "  modern single binary : --gpcc_encoder ~/tools/mpeg-pcc-tmc13/build/tmc3/tmc3\n"
        "  classic tools        : --gpcc_encoder .../bin/pccappencoder "
        "--gpcc_decoder .../bin/pccappdecoder\n"
        "Searched: " + ', '.join(_TMC3_SEARCH) + "\n"
        "Or use --gpcc_backend approx for the pure-Python quantizer.")


def _gpcc_run_tmc3(point_cloud, encoder, encoder_config, quant_scale, extra_args):
    """tmc13 ``tmc3``: one command encodes and writes the reconstruction."""
    tmp_dir = tempfile.mkdtemp(prefix='gpcc_')
    try:
        in_ply = os.path.join(tmp_dir, 'input.ply')
        bitstream = os.path.join(tmp_dir, 'stream.bin')
        out_ply = os.path.join(tmp_dir, 'decoded.ply')

        # tmc3 requires 32-bit float coordinates in an ASCII PLY; open3d writes
        # `double` (which tmc3 rejects with "missing coordinates"), so always use
        # the pure-Python writer here regardless of open3d availability.
        save_ply_fallback(point_cloud, in_ply)

        cmd = [encoder, '--mode=0',
               f'--uncompressedDataPath={in_ply}',
               f'--compressedStreamPath={bitstream}',
               f'--reconstructedDataPath={out_ply}',
               f'--positionQuantizationScale={quant_scale}']
        if encoder_config:
            cmd.append(f'--config={encoder_config}')
        if point_cloud.shape[1] > 3:
            cmd.append('--attribute=color')
        cmd += list(extra_args or [])
        _run(cmd)

        if not os.path.exists(out_ply):
            candidates = [f for f in os.listdir(tmp_dir)
                          if f.startswith('decoded') and f.endswith('.ply')]
            if not candidates:
                raise RuntimeError('tmc3 did not produce a reconstructed point cloud.')
            out_ply = os.path.join(tmp_dir, sorted(candidates)[0])
        return load_point_cloud(out_ply)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _gpcc_run_classic(point_cloud, encoder, decoder, encoder_config, decoder_config,
                      quant_scale, extra_encoder_args, extra_decoder_args):
    """Classic tmc13: encode with pccappencoder, then decode with pccappdecoder."""
    tmp_dir = tempfile.mkdtemp(prefix='gpcc_')
    try:
        in_ply = os.path.join(tmp_dir, 'input.ply')
        bitstream = os.path.join(tmp_dir, 'stream.bin')
        out_ply = os.path.join(tmp_dir, 'decoded.ply')

        # tmc13 wants 32-bit float ASCII PLY; avoid open3d's `double` writer.
        save_ply_fallback(point_cloud, in_ply)

        enc_cmd = [encoder]
        if encoder_config:
            enc_cmd.append(f'--config={encoder_config}')
        enc_cmd += [
            f'--uncompressedDataPath={in_ply}',
            f'--compressedStreamPath={bitstream}',
            f'--positionQuantizationScale={quant_scale}',
        ]
        enc_cmd += list(extra_encoder_args or [])
        _run(enc_cmd)

        dec_cmd = [decoder]
        if decoder_config:
            dec_cmd.append(f'--config={decoder_config}')
        dec_cmd += [
            f'--compressedStreamPath={bitstream}',
            f'--reconstructedDataPath={out_ply}',
        ]
        dec_cmd += list(extra_decoder_args or [])
        _run(dec_cmd)

        if not os.path.exists(out_ply):
            candidates = [f for f in os.listdir(tmp_dir)
                          if f.startswith('decoded') and f.endswith('.ply')]
            if not candidates:
                raise RuntimeError('G-PCC decoder did not produce a reconstructed point cloud.')
            out_ply = os.path.join(tmp_dir, sorted(candidates)[0])
        return load_point_cloud(out_ply)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def gpcc_distort(point_cloud, encoder, decoder=None, encoder_config=None, decoder_config=None,
                 quant_scale=0.5, extra_encoder_args=None, extra_decoder_args=None):
    """Apply real G-PCC distortion using the tmc13 reference software.

    Auto-detects the tool interface: the modern single ``tmc3`` binary (only
    ``encoder`` is used) or the classic ``pccappencoder`` + ``pccappdecoder``
    pair. Returns the reconstructed (distorted) point cloud."""
    if not gpcc_available(encoder, decoder):
        _gpcc_error(encoder, decoder)

    encoder = find_gpcc_encoder(encoder)
    if _is_tmc3(encoder):
        return _gpcc_run_tmc3(point_cloud, encoder, encoder_config,
                              quant_scale, extra_encoder_args)

    return _gpcc_run_classic(point_cloud, find_gpcc_decoder(decoder),
                             encoder, encoder_config, decoder_config, quant_scale,
                             extra_encoder_args, extra_decoder_args)


_VERBOSE = False


def _run(cmd):
    print('  $', ' '.join(cmd))
    if _VERBOSE:
        subprocess.run(cmd, check=True)
        return
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Surface the tool's diagnostics only when something went wrong
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise subprocess.CalledProcessError(proc.returncode, cmd)


_warned = set()


def _warn_once(key, message):
    if key not in _warned:
        _warned.add(key)
        print(message)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def distort_point_cloud(point_cloud, args):
    """Apply the distortion selected in ``args`` to a single point cloud array."""
    if args.distortion == 'gaussian':
        return add_gaussian_noise(
            point_cloud,
            sigma=args.sigma,
            clip=args.clip,
            noise_color=args.noise_color,
            seed=args.seed,
        )

    if args.distortion == 'gpcc':
        backend = args.gpcc_backend
        if backend == 'auto':
            if gpcc_available(args.gpcc_encoder, args.gpcc_decoder):
                backend = 'real'
            else:
                backend = 'approx'
                _warn_once('gpcc_approx',
                           "G-PCC tool (tmc3 / pccappencoder) not found; using the "
                           "pure-Python octree approximation. Pass --gpcc_backend real "
                           "to force the real codec, or --gpcc_backend approx to silence "
                           "this warning.")

        if backend == 'real':
            return gpcc_distort(
                point_cloud,
                encoder=args.gpcc_encoder,
                decoder=args.gpcc_decoder,
                encoder_config=args.gpcc_encoder_config,
                decoder_config=args.gpcc_decoder_config,
                quant_scale=args.gpcc_quant,
            )
        return gpcc_approximate(point_cloud, quant_scale=args.gpcc_quant)

    raise ValueError(f"Unknown distortion type: '{args.distortion}'. "
                     f"Choose from ['gaussian', 'gpcc'].")


def process(args):
    """Apply a distortion to ``args.source_path`` (file or folder) and write the
    results to ``args.output_path`` (file or folder)."""
    source_path, output_path = args.source_path, args.output_path
    suffix = args.suffix

    if not os.path.exists(source_path):
        raise FileNotFoundError(
            f"--source_path does not exist: '{source_path}'\n"
            f"Current working directory: {os.getcwd()}\n"
            "Pass a real point cloud file or a folder that contains point clouds.")

    if not os.path.isdir(source_path):
        print(f'Distortion: {args.distortion}')
        print(f'{source_path}  ->  {output_path}')
        pc = load_point_cloud(source_path)
        save_point_cloud(distort_point_cloud(pc, args), output_path)
        print(f'Done. Output saved to: {output_path}')
        return

    os.makedirs(output_path, exist_ok=True)
    files = sorted(f for f in os.listdir(source_path)
                   if os.path.isfile(os.path.join(source_path, f)))
    if args.ext:
        files = [f for f in files if f.lower().endswith(args.ext.lower())]
    if not files:
        print(f'No files found in {source_path}')
        return

    print(f'Found {len(files)} point cloud file(s) in {source_path}')
    print(f'Distortion: {args.distortion}  ->  {output_path}')

    failed = []
    for i, fname in enumerate(files, 1):
        name, ext = os.path.splitext(fname)
        dst = os.path.join(output_path, name + suffix + ext)
        print(f'[{i}/{len(files)}] {fname}')
        try:
            pc = load_point_cloud(os.path.join(source_path, fname))
            save_point_cloud(distort_point_cloud(pc, args), dst)
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            failed.append((fname, str(exc)))
            print(f'  ERROR: {exc}')
            if args.strict:
                raise

    print(f'Done. {len(files) - len(failed)}/{len(files)} succeeded. '
          f'Output saved to: {output_path}')
    if failed:
        print('Failed files:')
        for fname, err in failed:
            print(f'  {fname}: {err}')


def main():
    parser = argparse.ArgumentParser(
        description='Add distortions (gaussian / gpcc) to point clouds',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--distortion', type=str, default='gpcc',
                        choices=['gaussian', 'gpcc'], help='Distortion type')
    parser.add_argument('--source_path', '--source', type=str,
                        default=r'/mnt/f/xbx/data/sjtu/Distortion_ply',
                        help='Source point cloud file or folder')
    parser.add_argument('--output_path', '--output', type=str,
                        default=r'/mnt/f/xbx/data/sjtu/Distortion_ply_distorted/Distortion_ply_gpcc/high',
                        help='Output file or folder')
    parser.add_argument('--suffix', type=str, default='',
                        help="Suffix appended to the output file name ('' for none)")
    parser.add_argument('--ext', type=str, default='.ply',
                        help='File extension filter when the source is a folder')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for Gaussian noise (-1 for random)')
    parser.add_argument('--strict', action='store_true',
                        help='Abort on the first failing file instead of skipping it')

    # Gaussian options
    parser.add_argument('--sigma', type=float, default=0.01,
                        help='Gaussian noise std (relative to object size)')
    parser.add_argument('--clip', action='store_true',
                        help='Clip distorted coordinates to the original bbox')
    parser.add_argument('--noise_color', action='store_true',
                        help='Also distort the RGB channels')

    # G-PCC options
    parser.add_argument('--gpcc_backend', type=str, default='real',
                        choices=['auto', 'real', 'approx'],
                        help="'real' = tmc13 codec, 'approx' = Python octree "
                             "quantizer, 'auto' = real if available else approx")
    parser.add_argument('--gpcc_encoder', type=str, default='pccappencoder',
                        help='Path to the G-PCC encoder: the tmc3 binary '
                             '(modern, single-file) or pccappencoder (classic)')
    parser.add_argument('--gpcc_decoder', type=str, default='pccappdecoder',
                        help='Path to pccappdecoder (classic tools only; ignored '
                             'when --gpcc_encoder points to tmc3)')
    parser.add_argument('--gpcc_encoder_config', type=str, default=None,
                        help='tmc13 encoder config file')
    parser.add_argument('--gpcc_decoder_config', type=str, default=None,
                        help='tmc13 decoder config file')
    parser.add_argument('--gpcc_quant', type=float, default=0.6,
                        help='G-PCC quantization scale in (0, 1]; smaller = coarser')
    parser.add_argument('--gpcc_verbose', action='store_true',
                        help='Stream the full G-PCC codec output (very verbose)')

    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        args.seed = None

    global _VERBOSE
    _VERBOSE = args.gpcc_verbose

    process(args)


if __name__ == '__main__':
    main()
