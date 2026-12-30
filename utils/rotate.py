import argparse
import os
import numpy as np
import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


def skew_symmetric_matrix(u):
    """Compute the skew-symmetric matrix of a 3D vector u."""
    return np.array([
        [0, -u[2], u[1]],
        [u[2], 0, -u[0]],
        [-u[1], u[0], 0]
    ], dtype=np.float32)


def rodrigues_rotation_matrix(u, theta):
    """Compute rotation matrix using Rodrigues' formula.
    
    Args:
        u: Rotation axis (3D unit vector)
        theta: Rotation angle in radians
        
    Returns:
        R: 3x3 rotation matrix
    """
    u = u / np.linalg.norm(u)
    ux = skew_symmetric_matrix(u)
    R = np.eye(3, dtype=np.float32) + np.sin(theta) * ux + (1 - np.cos(theta)) * (ux @ ux)
    return R


def random_rotation_matrix():
    """Generate a random rotation matrix using uniformly sampled axis and angle.
    
    Returns:
        R: 3x3 rotation matrix
    """
    u = np.random.normal(0, 1, 3)
    u = u / np.linalg.norm(u)
    theta = np.random.uniform(0, 2 * np.pi)
    return rodrigues_rotation_matrix(u, theta)


def rotate_point_cloud(point_cloud, R):
    """Apply rotation matrix to point cloud. Only rotates XYZ, preserves RGB/other attributes.
    
    Args:
        point_cloud: (N, 3+) array of points where first 3 columns are XYZ
        R: (3, 3) rotation matrix
        
    Returns:
        rotated: (N, 3+) rotated point cloud with preserved attributes
    """
    xyz = point_cloud[:, :3]
    rotated_xyz = xyz @ R.T
    result = point_cloud.copy()
    result[:, :3] = rotated_xyz
    return result


def generate_rotated_views(point_cloud, M):
    """Generate M rotated views of a point cloud.
    
    Args:
        point_cloud: (N, 3) array of points
        M: Number of rotated views to generate
        
    Returns:
        rotated_views: List of M rotated point clouds, each (N, 3)
        rotation_matrices: List of M rotation matrices, each (3, 3)
    """
    rotated_views = []
    rotation_matrices = []
    
    for _ in range(M):
        R = random_rotation_matrix()
        rotated = rotate_point_cloud(point_cloud, R)
        rotated_views.append(rotated)
        rotation_matrices.append(R)
    
    return rotated_views, rotation_matrices


def generate_rotated_views_torch(point_cloud, M, device=None):
    """Generate M rotated views of a point cloud using PyTorch. Only rotates XYZ, preserves RGB/other attributes.
    
    Args:
        point_cloud: (N, 3+) tensor of points where first 3 columns are XYZ
        M: Number of rotated views to generate
        device: Target device
        
    Returns:
        rotated_views: (M, N, 3+) tensor of rotated point clouds with preserved attributes
        rotation_matrices: (M, 3, 3) tensor of rotation matrices
    """
    if device is None:
        device = point_cloud.device
    
    N = point_cloud.shape[0]
    C = point_cloud.shape[1]
    rotated_views = torch.zeros(M, N, C, device=device, dtype=point_cloud.dtype)
    rotation_matrices = torch.zeros(M, 3, 3, device=device, dtype=point_cloud.dtype)
    
    for i in range(M):
        u = torch.randn(3, device=device)
        u = u / torch.norm(u)
        theta = torch.rand(1, device=device) * 2 * np.pi
        
        ux = torch.zeros(3, 3, device=device, dtype=point_cloud.dtype)
        ux[0, 1] = -u[2]
        ux[0, 2] = u[1]
        ux[1, 0] = u[2]
        ux[1, 2] = -u[0]
        ux[2, 0] = -u[1]
        ux[2, 1] = u[0]
        
        I = torch.eye(3, device=device, dtype=point_cloud.dtype)
        R = I + torch.sin(theta) * ux + (1 - torch.cos(theta)) * (ux @ ux)
        
        rotated_xyz = point_cloud[:, :3] @ R.T
        rotated_views[i, :, :3] = rotated_xyz
        if C > 3:
            rotated_views[i, :, 3:] = point_cloud[:, 3:]
        rotation_matrices[i] = R
    
    return rotated_views, rotation_matrices


def load_point_cloud(filepath):
    """Load point cloud from file. Supports .npy, .txt, .xyz, .ply formats.
    Returns full point cloud including RGB/attributes if present (N, 3+) where first 3 are XYZ."""
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext == '.npy':
        return np.load(filepath).astype(np.float32)
    elif ext in ['.txt', '.xyz']:
        return np.loadtxt(filepath, dtype=np.float32)
    elif ext == '.ply':
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(filepath)
            points = np.asarray(pcd.points, dtype=np.float32)
            if pcd.has_colors():
                colors = np.asarray(pcd.colors, dtype=np.float32)
                return np.hstack([points, colors])
            return points
        except ImportError:
            pass
        return load_ply_fallback(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def load_ply_fallback(filepath):
    """Load PLY file using pure Python (ASCII and binary little-endian)."""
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
            return load_ply_ascii(f, header)
        elif 'format binary_little_endian' in header_str:
            return load_ply_binary(f, header)
        else:
            raise ValueError(f"Unsupported PLY format: {header_str}")


def load_ply_ascii(f, header):
    """Parse ASCII PLY format. Loads all properties including RGB."""
    vertex_count = 0
    prop_names = []
    for line in header:
        if line.startswith('element vertex'):
            vertex_count = int(line.split()[-1])
        elif line.startswith('property'):
            parts = line.split()
            if len(parts) >= 3:
                prop_names.append(parts[-1])
    
    x_idx = prop_names.index('x') if 'x' in prop_names else 0
    y_idx = prop_names.index('y') if 'y' in prop_names else 1
    z_idx = prop_names.index('z') if 'z' in prop_names else 2
    
    rgb_indices = []
    for name in ['red', 'green', 'blue', 'r', 'g', 'b']:
        if name in prop_names:
            rgb_indices.append(prop_names.index(name))
    
    num_attrs = 3 + len(rgb_indices)
    points = np.zeros((vertex_count, num_attrs), dtype=np.float32)
    for i in range(vertex_count):
        line = f.readline().decode('ascii', errors='ignore').strip()
        if not line:
            continue
        vals = line.split()
        points[i, 0] = float(vals[x_idx])
        points[i, 1] = float(vals[y_idx])
        points[i, 2] = float(vals[z_idx])
        for j, idx in enumerate(rgb_indices):
            points[i, 3 + j] = float(vals[idx]) / 255.0
    return points


def load_ply_binary(f, header):
    """Parse binary little-endian PLY format. Loads all properties including RGB."""
    import struct
    vertex_count = 0
    prop_names = []
    prop_types = []
    type_map = {
        'char': ('b', 1), 'uchar': ('B', 1), 'uint8': ('B', 1),
        'short': ('h', 2), 'ushort': ('H', 2), 'uint16': ('H', 2),
        'int': ('i', 4), 'uint': ('I', 4), 'uint32': ('I', 4),
        'float': ('f', 4), 'float32': ('f', 4), 'double': ('d', 8), 'float64': ('d', 8)
    }
    
    for line in header:
        if line.startswith('element vertex'):
            vertex_count = int(line.split()[-1])
        elif line.startswith('property'):
            parts = line.split()
            if len(parts) >= 3:
                prop_types.append(parts[1])
                prop_names.append(parts[2])
    
    x_idx = prop_names.index('x') if 'x' in prop_names else 0
    y_idx = prop_names.index('y') if 'y' in prop_names else 1
    z_idx = prop_names.index('z') if 'z' in prop_names else 2
    
    rgb_indices = []
    rgb_types = []
    for name in ['red', 'green', 'blue', 'r', 'g', 'b']:
        if name in prop_names:
            idx = prop_names.index(name)
            rgb_indices.append(idx)
            rgb_types.append(prop_types[idx])
    
    num_attrs = 3 + len(rgb_indices)
    fmt = '<' + ''.join(type_map.get(t, ('f', 4))[0] for t in prop_types)
    stride = sum(type_map.get(t, ('f', 4))[1] for t in prop_types)
    
    points = np.zeros((vertex_count, num_attrs), dtype=np.float32)
    data = f.read()
    for i in range(vertex_count):
        offset = i * stride
        vals = struct.unpack_from(fmt, data, offset)
        points[i, 0] = vals[x_idx]
        points[i, 1] = vals[y_idx]
        points[i, 2] = vals[z_idx]
        for j, idx in enumerate(rgb_indices):
            val = vals[idx]
            t = rgb_types[j]
            if t in ('uchar', 'uint8', 'char'):
                points[i, 3 + j] = val / 255.0
            else:
                points[i, 3 + j] = val
    return points


def save_point_cloud(point_cloud, filepath):
    """Save point cloud to file. Supports .npy, .txt, .xyz, .ply formats.
    Preserves RGB/attributes if point_cloud has more than 3 columns."""
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext == '.npy':
        np.save(filepath, point_cloud)
    elif ext in ['.txt', '.xyz']:
        np.savetxt(filepath, point_cloud, fmt='%.6f')
    elif ext == '.ply':
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(point_cloud[:, :3])
            if point_cloud.shape[1] > 3:
                colors = point_cloud[:, 3:6]
                if colors.max() > 1.0:
                    colors = colors / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors)
            o3d.io.write_point_cloud(filepath, pcd)
        except ImportError:
            save_ply_fallback(point_cloud, filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def save_ply_fallback(point_cloud, filepath):
    """Save PLY file using pure Python (ASCII format). Includes RGB if present."""
    N = point_cloud.shape[0]
    has_rgb = point_cloud.shape[1] > 3
    with open(filepath, 'w') as f:
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write(f'element vertex {N}\n')
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        if has_rgb:
            f.write('property uchar red\n')
            f.write('property uchar green\n')
            f.write('property uchar blue\n')
        f.write('end_header\n')
        for i in range(N):
            if has_rgb:
                r = int(np.clip(point_cloud[i, 3] * 255, 0, 255))
                g = int(np.clip(point_cloud[i, 4] * 255, 0, 255))
                b = int(np.clip(point_cloud[i, 5] * 255, 0, 255))
                f.write(f'{point_cloud[i, 0]:.6f} {point_cloud[i, 1]:.6f} {point_cloud[i, 2]:.6f} {r} {g} {b}\n')
            else:
                f.write(f'{point_cloud[i, 0]:.6f} {point_cloud[i, 1]:.6f} {point_cloud[i, 2]:.6f}\n')


def _process_single_file(args):
    """Worker function for parallel processing. Must be at module level for pickling."""
    fname, input_folder, output_base_folder, M, use_torch, device = args
    input_path = os.path.join(input_folder, fname)
    ext = os.path.splitext(fname)[1]
    
    try:
        pc = load_point_cloud(input_path)
        
        if pc.ndim != 2 or pc.shape[1] < 3:
            return fname, False, f"Skipping: expected (N, 3+) shape, got {pc.shape}"
        
        if use_torch:
            pc_tensor = torch.from_numpy(pc)
            if device:
                pc_tensor = pc_tensor.to(device)
            rotated_views, _ = generate_rotated_views_torch(pc_tensor, M, device)
            rotated_views = rotated_views.cpu().numpy()
        else:
            rotated_views, _ = generate_rotated_views(pc, M)
        
        for i, rotated in enumerate(rotated_views):
            rotate_folder = os.path.join(output_base_folder, f"rotate{i+1}")
            output_path = os.path.join(rotate_folder, fname)
            save_point_cloud(rotated, output_path)
        
        return fname, True, None
    
    except Exception as e:
        return fname, False, str(e)


def process_folder(input_folder, output_base_folder, M=2, file_ext=None, use_torch=False, device=None, num_workers=None, sequential=False):
    """Process all point cloud files, save each rotated view to separate folder (rotate1, rotate2, ...).
    
    Args:
        input_folder: Path to folder containing point cloud files
        output_base_folder: Base output folder, subfolders rotate1..rotateM will be created
        M: Number of rotated views per input point cloud
        file_ext: Filter files by extension (e.g., '.ply', '.npy'), None for all
        use_torch: Whether to use PyTorch implementation
        device: PyTorch device ('cuda', 'cpu'), auto-detected if None
        num_workers: Number of parallel workers (default: CPU count)
    """
    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"Input folder not found: {input_folder}")
    
    files = [f for f in os.listdir(input_folder) if os.path.isfile(os.path.join(input_folder, f))]
    if file_ext:
        files = [f for f in files if f.lower().endswith(file_ext.lower())]
    
    if not files:
        print(f"No files found in {input_folder}" + (f" with extension {file_ext}" if file_ext else ""))
        return
    
    for i in range(M):
        os.makedirs(os.path.join(output_base_folder, f"rotate{i+1}"), exist_ok=True)
    
    print(f"Found {len(files)} point cloud files. Generating {M} rotated views each...")
    print(f"Output folders: {output_base_folder}/rotate1 ... rotate{M}")
    
    if num_workers is None:
        num_workers = os.cpu_count()
    
    worker_args = [(fname, input_folder, output_base_folder, M, use_torch, device) for fname in files]
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_process_single_file, args): args[0] for args in worker_args}
        
        for future in tqdm(as_completed(futures), total=len(files), desc="Processing files", unit="file"):
            fname, success, error = future.result()
            if not success:
                print(f"  Error processing {fname}: {error}")
    
    print(f"Done. Output saved to: {output_base_folder}/rotate1 ... rotate{M}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate rotated views of point clouds (separate folders mode)')
    parser.add_argument('--input_folder', type=str, default=r'/mnt/e/xbx/data/sjtu/Distortion_ply', help='Input folder containing point cloud files')
    parser.add_argument('--output_folder', type=str, default=r'/mnt/e/xbx/data/sjtu/Distortion_ply_rotated', help='Output folder for rotated point clouds (subfolders rotate1..rotateM will be created)')
    parser.add_argument('-M', '--num_views', type=int, default=2, help='Number of rotated views per point cloud (default: 2)')
    parser.add_argument('--ext', help='Filter files by extension (e.g., .npy, .txt, .ply)')
    parser.add_argument('--torch', action='store_true', help='Use PyTorch implementation (GPU accelerated)')
    parser.add_argument('--device', default='cuda', help='PyTorch device (cuda, cpu), auto-detected if not specified')
    parser.add_argument('--num_workers', type=int, default=None, help='Number of parallel workers (default: CPU count)')
    
    args = parser.parse_args()
    
    process_folder(
        input_folder=args.input_folder,
        output_base_folder=args.output_folder,
        M=args.num_views,
        file_ext=args.ext,
        use_torch=args.torch,
        device=args.device,
        num_workers=args.num_workers
    )