"""
Common functions for cortical feature calculations.
"""

import numpy as np
import scipy.sparse as sp
import pyvista as pv
from typing import Tuple, Optional

from ...utils.optional_imports import cp, cp_csr_matrix, HAS_CUPY

# Fallback to numpy if CuPy is not available
if not HAS_CUPY:
    cp = np

def extract_edge_list(mesh, use_gpu: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract edge list from a mesh.
    
    Args:
        mesh: Surface mesh
        use_gpu: Whether to use GPU arrays
        
    Returns:
        Tuple of (rows, cols, data) for CSR matrix construction
    """
    pts = np.asarray(mesh.points, dtype=np.float32)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    edges = set()
    
    # Find unique edges from triangular faces
    for tri in faces:
        for i in range(3):
            a, b = sorted((int(tri[i]), int(tri[(i+1)%3])))
            edges.add((a, b))
    
    # Create CSR matrix entries
    rows, cols, data = [], [], []
    for i, j in edges:
        w = np.linalg.norm(pts[i] - pts[j])
        rows += [i, j]
        cols += [j, i]
        data += [w, w]  # Undirected graph, add both directions
    
    if use_gpu and HAS_CUPY:
        return (
            cp.array(rows, dtype=cp.int32),
            cp.array(cols, dtype=cp.int32),
            cp.array(data, dtype=cp.float32)
        )
    else:
        return (
            np.array(rows, dtype=np.int32),
            np.array(cols, dtype=np.int32),
            np.array(data, dtype=np.float32)
        )

def build_adjacency(rows, cols, data, n_vertices, use_gpu: bool = False):
    """
    Build CSR adjacency matrix.
    
    Args:
        rows, cols, data: Edge list components
        n_vertices: Number of vertices
        use_gpu: Whether to use GPU arrays
        
    Returns:
        CSR matrix
    """
    if use_gpu and HAS_CUPY:
        return cp_csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))
    else:
        return sp.csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))

def compute_laplacian_smoothing(
    mesh: pv.PolyData,
    iterations: int = 20,
    lambda_factor: float = 0.1,
    use_gpu: bool = False
) -> np.ndarray:
    """
    Compute Laplacian smoothing on a mesh.
    
    Args:
        mesh: Input mesh
        iterations: Number of smoothing iterations
        lambda_factor: Relaxation factor
        use_gpu: Whether to use GPU computation
        
    Returns:
        Smoothed points
    """
    # Extract edge list and build adjacency
    rows, cols, data = extract_edge_list(mesh, use_gpu)
    n_vertices = mesh.n_points
    adj = build_adjacency(rows, cols, data, n_vertices, use_gpu)
    
    # Get degree matrix
    if use_gpu and HAS_CUPY:
        deg = cp.asarray(adj.sum(axis=1)).ravel()
        isolated_mask = (deg == 0)
        valid_mask = ~isolated_mask
        pts = cp.asarray(mesh.points, dtype=cp.float32)
        pts_smooth = pts.copy()
        
        # Perform smoothing
        for _ in range(iterations):
            nbr_avg = adj.dot(pts_smooth) / cp.maximum(deg[:, None], 1e-6)
            pts_smooth[valid_mask] = pts_smooth[valid_mask] + lambda_factor * (nbr_avg[valid_mask] - pts_smooth[valid_mask])
        
        return cp.asnumpy(pts_smooth)
    else:
        deg = np.asarray(adj.sum(axis=1)).ravel()
        isolated_mask = (deg == 0)
        valid_mask = ~isolated_mask
        pts = np.asarray(mesh.points, dtype=np.float32)
        pts_smooth = pts.copy()
        
        # Perform smoothing
        for _ in range(iterations):
            nbr_avg = adj.dot(pts_smooth) / np.maximum(deg[:, None], 1e-6)
            pts_smooth[valid_mask] = pts_smooth[valid_mask] + lambda_factor * (nbr_avg[valid_mask] - pts_smooth[valid_mask])
        
        return pts_smooth 

def smooth_scalar_field(mesh, scalar_name, n_iter=20, lam=0.1, force_cpu=False):
    """
    Smooth a scalar field on a mesh using Laplacian smoothing.
    Uses GPU acceleration if available and not forced to CPU.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor (0 to 1)
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Smoothed scalar field
    """
    if HAS_CUPY and not force_cpu:
        return smooth_scalar_field_gpu(mesh, scalar_name, n_iter, lam)
    else:
        return smooth_scalar_field_cpu(mesh, scalar_name, n_iter, lam)


def smooth_scalar_field_gpu(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    GPU implementation of Laplacian smoothing for a scalar field.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor (0 to 1)
        
    Returns:
        Smoothed scalar field
    """
    # Prepare values and faces
    vals = cp.asarray(mesh.point_data[scalar_name], dtype=cp.float64)  # (N,)
    faces = cp.asarray(mesh.faces.reshape(-1, 4)[:, 1:4], dtype=cp.int32)  # (F,3)
    N = vals.shape[0]

    # Build bidirectional edge list for each triangle
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    # For each triangle: (0↔1), (0↔2), (1↔2)
    pairs = cp.vstack([
        cp.stack([f0, f1], axis=1), cp.stack([f1, f0], axis=1),
        cp.stack([f0, f2], axis=1), cp.stack([f2, f0], axis=1),
        cp.stack([f1, f2], axis=1), cp.stack([f2, f1], axis=1),
    ])  # shape = (6·F, 2)

    I = pairs[:, 0]
    J = pairs[:, 1]
    data = cp.ones(I.shape[0], dtype=cp.float64)

    # Adjacency matrix A (coo) and row normalization
    A = cp_csr_matrix((data, (I, J)), shape=(N, N))
    deg = cp.array(A.sum(axis=1)).ravel()  # (N,)
    Dinv = cp_csr_matrix((1.0 / cp.maximum(deg, 1.0), (cp.arange(N), cp.arange(N))))  # Avoid division by zero
    W = Dinv.dot(A).tocsr()  # Convert to CSR for fast dot product

    # Smoothing iterations: x_{k+1} = (1−λ)x_k + λ W x_k
    x = vals
    for _ in range(n_iter):
        x = (1 - lam) * x + lam * W.dot(x)

    return cp.asnumpy(x)  # Return to CPU


def smooth_scalar_field_cpu(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    CPU implementation of Laplacian smoothing for a scalar field.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor (0 to 1)
        
    Returns:
        Smoothed scalar field
    """
    # Prepare values and faces
    vals = np.array(mesh.point_data[scalar_name], dtype=np.float64)  # (N,)
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]  # (F,3)
    N = vals.shape[0]

    # Build adjacency matrix
    edges = set()
    for face in faces:
        f0, f1, f2 = face
        edges.add((int(f0), int(f1)))
        edges.add((int(f1), int(f0)))
        edges.add((int(f0), int(f2)))
        edges.add((int(f2), int(f0)))
        edges.add((int(f1), int(f2)))
        edges.add((int(f2), int(f1)))
    
    rows, cols, data = [], [], []
    for i, j in edges:
        rows.append(i)
        cols.append(j)
        data.append(1.0)
    
    # Adjacency matrix and degree
    A = sp.coo_matrix((data, (rows, cols)), shape=(N, N))
    deg = np.array(A.sum(axis=1)).ravel()  # (N,)
    Dinv = sp.diags(1.0 / np.maximum(deg, 1.0))  # Avoid division by zero
    W = Dinv.dot(A).tocsr()  # Convert to CSR for faster operations

    # Smoothing iterations
    x = vals.copy()
    for _ in range(n_iter):
        x = (1 - lam) * x + lam * W.dot(x)

    return x 