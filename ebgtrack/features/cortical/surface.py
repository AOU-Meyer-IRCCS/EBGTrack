"""
Surface-based metrics extraction module.
Calculates basic surface metrics (area, volume, curvature) for brain surfaces from both fetal and neonatal data.
"""

import os
from typing import Dict, List, Optional, Union, Tuple
from termcolor import colored
import pyvista as pv
import numpy as np
from tqdm import tqdm
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.exceptions import FeatureExtractionError
from .commons import HAS_CUPY, cp
try:
    from cupyx.scipy import sparse as cpsp
except ImportError:
    cpsp = None



def compute_vertex_area(mesh):
    """
    Compute per-vertex area for a triangular mesh.
    Uses GPU acceleration if available.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Array of vertex areas
    """
    if HAS_CUPY:
        return compute_vertex_area_gpu(mesh)
    else:
        return compute_vertex_area_cpu(mesh)


def compute_vertex_area_gpu(mesh):
    """
    GPU implementation of per-vertex area calculation.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Array of vertex areas
    """
    points = mesh.points
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]

    cp_points = cp.asarray(points)
    cp_faces = cp.asarray(faces, dtype=cp.int32)

    # Compute triangular areas
    v0, v1, v2 = [cp_points[cp_faces[:, i]] for i in range(3)]
    e0 = v1 - v0
    e1 = v2 - v0
    tri_areas = 0.5 * cp.linalg.norm(cp.cross(e0, e1), axis=1)

    # Distribute 1/3 of each area to each vertex
    N = cp_points.shape[0]
    faces_flat = cp_faces.ravel()  # (3·T,)
    weights = cp.repeat(tri_areas / 3.0, repeats=3)  # (3·T,)
    vertex_areas = cp.bincount(faces_flat, weights, minlength=N)

    return cp.asnumpy(vertex_areas)


def compute_vertex_area_cpu(mesh):
    """
    CPU implementation of vertex area calculation.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Array of vertex areas
    """
    points = np.array(mesh.points)
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]
    n_vertices = len(points)
    vertex_areas = np.zeros(n_vertices)

    # Compute triangular areas
    v0, v1, v2 = [points[faces[:, i]] for i in range(3)]
    e0 = v1 - v0
    e1 = v2 - v0
    tri_areas = 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1)

    # Distribute area to vertices
    for i, face in enumerate(faces):
        for vertex in face:
            vertex_areas[vertex] += tri_areas[i] / 3.0

    return vertex_areas


def smooth_scalar_field(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    Smooth a scalar field on a mesh using Laplacian smoothing.
    Uses GPU acceleration if available.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor (0 to 1)
        
    Returns:
        Smoothed scalar field
    """
    if HAS_CUPY:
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
    A = cpsp.coo_matrix((data, (I, J)), shape=(N, N))
    deg = cp.array(A.sum(axis=1)).ravel()  # (N,)
    Dinv = cpsp.diags(1.0 / cp.maximum(deg, 1.0))  # Avoid division by zero
    W = Dinv.dot(A).tocsr()  # Convert to CSR for fast dot product

    # Smoothing iterations: x_{k+1} = (1−λ)x_k + λ W x_k
    x = vals
    for _ in tqdm(range(n_iter), desc="Smoothing scalar field (GPU)"):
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
    import scipy.sparse as sp
    
    # Prepare values and faces
    vals = np.array(mesh.point_data[scalar_name], dtype=np.float64)  # (N,)
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]  # (F,3)
    N = vals.shape[0]

    # Build adjacency matrix
    edges = set()
    for face in tqdm(faces, desc="Building adjacency matrix"):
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
    for _ in tqdm(range(n_iter), desc="Smoothing scalar field (CPU)"):
        x = (1 - lam) * x + lam * W.dot(x)

    return x


def _calculate_surface_area(mesh: pv.PolyData) -> float:
    """
    Calculate the total surface area of a mesh.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Total surface area of the mesh
    """
    if HAS_CUPY:
        return _calculate_surface_area_gpu(mesh)
    else:
        return _calculate_surface_area_cpu(mesh)

def _calculate_surface_area_gpu(mesh: pv.PolyData) -> float:
    """GPU-accelerated implementation of surface area calculation."""
    points = cp.asarray(mesh.points)
    faces = cp.asarray(mesh.faces.reshape(-1, 4)[:, 1:4], dtype=cp.int32)

    # Compute triangular areas
    v0, v1, v2 = [points[faces[:, i]] for i in range(3)]
    e0 = v1 - v0
    e1 = v2 - v0
    tri_areas = 0.5 * cp.linalg.norm(cp.cross(e0, e1), axis=1)

    # Sum all triangle areas
    total_area = float(cp.sum(tri_areas))
    return total_area

def _calculate_surface_area_cpu(mesh: pv.PolyData) -> float:
    """CPU implementation of surface area calculation."""
    points = np.array(mesh.points)
    faces = mesh.faces.reshape(-1, 4)[:, 1:4]

    # Compute triangular areas
    v0, v1, v2 = [points[faces[:, i]] for i in range(3)]
    e0 = v1 - v0
    e1 = v2 - v0
    tri_areas = 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1)

    # Sum all triangle areas
    total_area = float(np.sum(tri_areas))
    return total_area

def compute_surface_area(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Optional[Union[str, pv.PolyData]] = None,
    force_cpu: bool = False
) -> Tuple[float, Optional[float]]:
    """
    Calculate surface area for pial and white matter surfaces.
    
    Args:
        pial_mesh: The outer (pial) surface mesh or path to mesh file
        white_mesh: Optional inner (white matter) surface mesh or path to mesh file
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple containing (pial_area, white_area)
        If white_mesh is None, white_area will be None
    """
    try:
        print_progress("Calculating surface areas...")
        
        # Load meshes
        pial = pv.read(pial_mesh) if not isinstance(pial_mesh, pv.PolyData) else pial_mesh
        white = pv.read(white_mesh) if not isinstance(white_mesh, pv.PolyData) else white_mesh
        
        # Calculate areas
        if HAS_CUPY and not force_cpu:
            pial_area = compute_vertex_area_gpu(pial)
            if white is not None:
                white_area = compute_vertex_area_gpu(white)
            else:
                white_area = None
        else:
            pial_area = compute_vertex_area_cpu(pial)
            if white is not None:
                white_area = compute_vertex_area_cpu(white)
            else:
                white_area = None
        
        print_success("Surface area calculation completed.")
        return pial_area, white_area
        
    except Exception as e:
        raise FeatureExtractionError("surface areas", f"Error calculating surface areas: {str(e)}")
        return None, None

