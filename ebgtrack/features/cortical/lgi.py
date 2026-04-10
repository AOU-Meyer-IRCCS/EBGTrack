"""
Local Gyrification Index (LGI) extraction module.
Calculates gyrification index for brain surfaces from both fetal and neonatal data.
"""

import os
from typing import Dict, List, Optional, Union, Tuple
from termcolor import colored
import pyvista as pv
import numpy as np
import scipy.sparse as sp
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
    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
except ImportError:
    cp_csr_matrix = None


def _compute_gyrification_index_gpu(
    mesh,
    geodesic_radius: float = 5.0,
    batch_size: int = 500,
    max_hops: int = 50,
    smooth_iters: int = 20,
    smooth_relax: float = 0.1
) -> np.ndarray:
    """
    GPU implementation of Local Gyrification Index calculation.
    
    Args:
        mesh: The cortical surface mesh
        geodesic_radius: Radius for geodesic neighborhood in mm
        batch_size: Number of vertices to process in each batch
        max_hops: Maximum number of hops for geodesic approximation
        smooth_iters: Number of iterations for Laplacian smoothing
        smooth_relax: Relaxation factor for Laplacian smoothing
        
    Returns:
        Array of gyrification index values (one per vertex)
    """
    # Extract edge list from mesh
    rows, cols, data = _extract_edge_list_gpu(mesh)
    n_vertices = mesh.n_points

    # Build CSR graph
    adj = _build_adjacency_gpu(rows, cols, data, n_vertices)
    deg = cp.asarray(adj.sum(axis=1)).ravel()
    isolated_mask = (deg == 0)
    valid_mask = ~isolated_mask
    valid_indices = cp.where(valid_mask)[0]
    isolated_indices = cp.where(isolated_mask)[0]

    # Upload points to GPU and compute global smoothing via Laplacian
    print_progress("Performing global smoothing (GPU)...")
    pts = cp.asarray(mesh.points, dtype=cp.float32)          # (N,3)
    pts_smooth = pts.copy()
    for _ in tqdm(range(smooth_iters), desc="Smoothing surface"):
        nbr_avg = adj.dot(pts_smooth) / cp.maximum(deg[:, None], 1e-6)
        # Only update valid vertices
        pts_smooth[valid_mask] = pts_smooth[valid_mask] + smooth_relax * (nbr_avg[valid_mask] - pts_smooth[valid_mask])
    
    # Free memory
    cp.get_default_memory_pool().free_all_blocks()

    # Precompute faces and areas (pial vs smooth)
    print_progress("Precomputing face areas (GPU)...")
    faces_v = cp.asarray(mesh.faces.reshape(-1,4)[:,1:], dtype=cp.int32)  # (F,3)
    f0, f1, f2 = faces_v[:,0], faces_v[:,1], faces_v[:,2]
    
    # Calculate areas for original (pial) surface
    v0 = pts[faces_v[:,1]] - pts[faces_v[:,0]]
    v1 = pts[faces_v[:,2]] - pts[faces_v[:,0]]
    cross0 = cp.cross(v0, v1)
    face_areas_pial = 0.5 * cp.linalg.norm(cross0, axis=1)             # (F,)
    
    # Calculate areas for smoothed surface
    v0s = pts_smooth[faces_v[:,1]] - pts_smooth[faces_v[:,0]]
    v1s = pts_smooth[faces_v[:,2]] - pts_smooth[faces_v[:,0]]
    cross1 = cp.cross(v0s, v1s)
    face_areas_smooth = 0.5 * cp.linalg.norm(cross1, axis=1)          # (F,)

    # Initialize accumulation vectors
    vertex_areas_pial = cp.zeros(n_vertices, dtype=cp.float32)
    vertex_areas_smooth = cp.zeros(n_vertices, dtype=cp.float32)

    print_progress("Processing vertices in batches...")
    MAX_MASK = 1500  # Maximum number of vertices per sub-batch to avoid memory issues

    for start in tqdm(range(0, n_vertices, batch_size), desc="Processing vertex batches"):
        end = min(start + batch_size, n_vertices)
        # Filter only valid vertices in this batch
        all_sources = [i for i in range(start, end) if valid_mask[i]]
        if not all_sources:
            continue
        
        # Split into small sub-batches to avoid memory issues
        for i in range(0, len(all_sources), MAX_MASK):
            sub_src = all_sources[i:i+MAX_MASK]
            # Compute geodesic neighborhood
            neigh = _approx_geodesic_mask_gpu(
                rows, cols, data,
                sub_src, n_vertices,
                max_iter=max_hops,
                radius=geodesic_radius
            )
            
            # Accumulate areas for pial and smooth surfaces
            m0 = neigh[:, f0]
            m1 = neigh[:, f1]
            m2 = neigh[:, f2]
            mask_faces = (m0 | m1 | m2).astype(cp.float32)  # (S,F)
            vertex_areas_pial[sub_src] = mask_faces.dot(face_areas_pial)
            vertex_areas_smooth[sub_src] = mask_faces.dot(face_areas_smooth)
            
            # Free memory
            cp.get_default_memory_pool().free_all_blocks()

    # Compute gyrification index
    print_progress("Computing final gyrification index...")
    denom = cp.maximum(vertex_areas_smooth, cp.float32(1e-6))
    gi = vertex_areas_pial / denom

    # Convert to CPU
    gi = gi.get()
    
    # Set NaN for isolated vertices
    gi[cp.asnumpy(isolated_indices)] = np.nan

    # Smooth GI values for isolated vertices using neighbors
    adj_cpu = sp.csr_matrix((cp.asnumpy(data), (cp.asnumpy(rows), cp.asnumpy(cols))), shape=(n_vertices, n_vertices))
    gi_smoothed = gi.copy()
    nan_mask = np.isnan(gi_smoothed)
    
    for idx in tqdm(np.where(nan_mask)[0], desc="Smoothing isolated vertices"):
        neighbors = adj_cpu[idx].nonzero()[1]
        if len(neighbors) > 0:
            neighbor_gi = gi[neighbors]
            neighbor_gi = neighbor_gi[~np.isnan(neighbor_gi)]
            if len(neighbor_gi) > 0:
                gi_smoothed[idx] = neighbor_gi.mean()
            else:
                gi_smoothed[idx] = 1.0  # fallback value for isolated vertices
        else:
            gi_smoothed[idx] = 1.0  # fallback value for isolated vertices

    # Cap upper outliers (e.g., above 99th percentile)
    upper_thr = np.nanpercentile(gi_smoothed, 99)
    gi_smoothed[gi_smoothed > upper_thr] = upper_thr

    return gi_smoothed


def _compute_gyrification_index_cpu(
    mesh,
    geodesic_radius: float = 5.0,
    batch_size: int = 100,
    max_hops: int = 50,
    smooth_iters: int = 20,
    smooth_relax: float = 0.1
) -> np.ndarray:
    """
    CPU implementation of Local Gyrification Index calculation.
    
    Args:
        mesh: The cortical surface mesh
        geodesic_radius: Radius for geodesic neighborhood in mm
        batch_size: Number of vertices to process in each batch
        max_hops: Maximum number of hops for geodesic approximation
        smooth_iters: Number of iterations for Laplacian smoothing
        smooth_relax: Relaxation factor for Laplacian smoothing
        
    Returns:
        Array of gyrification index values (one per vertex)
    """
    # Extract edge list from mesh
    rows, cols, data = _extract_edge_list_cpu(mesh)
    n_vertices = mesh.n_points

    # Build CSR graph
    adj = sp.csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    isolated_mask = (deg == 0)
    valid_mask = ~isolated_mask
    valid_indices = np.where(valid_mask)[0]
    isolated_indices = np.where(isolated_mask)[0]

    # Compute global smoothing via Laplacian
    pts = np.asarray(mesh.points, dtype=np.float32)
    pts_smooth = pts.copy()
    for _ in tqdm(range(smooth_iters), desc="Smoothing surface"):
        nbr_avg = adj.dot(pts_smooth) / np.maximum(deg[:, None], 1e-6)
        # Only update valid vertices
        pts_smooth[valid_mask] = pts_smooth[valid_mask] + smooth_relax * (nbr_avg[valid_mask] - pts_smooth[valid_mask])

    # Precompute faces and areas (pial vs smooth)
    faces_v = np.asarray(mesh.faces.reshape(-1,4)[:,1:], dtype=np.int32)  # (F,3)
    f0, f1, f2 = faces_v[:,0], faces_v[:,1], faces_v[:,2]
    
    # Calculate areas for original (pial) surface
    v0 = pts[faces_v[:,1]] - pts[faces_v[:,0]]
    v1 = pts[faces_v[:,2]] - pts[faces_v[:,0]]
    cross0 = np.cross(v0, v1)
    face_areas_pial = 0.5 * np.linalg.norm(cross0, axis=1)
    
    # Calculate areas for smoothed surface
    v0s = pts_smooth[faces_v[:,1]] - pts_smooth[faces_v[:,0]]
    v1s = pts_smooth[faces_v[:,2]] - pts_smooth[faces_v[:,0]]
    cross1 = np.cross(v0s, v1s)
    face_areas_smooth = 0.5 * np.linalg.norm(cross1, axis=1)

    # Initialize accumulation vectors
    vertex_areas_pial = np.zeros(n_vertices, dtype=np.float32)
    vertex_areas_smooth = np.zeros(n_vertices, dtype=np.float32)

    
    # Process only valid vertices
    valid_vertices = np.where(valid_mask)[0]
    
    for i in tqdm(range(0, len(valid_vertices), batch_size), desc="Processing vertex batches"):
        batch_vertices = valid_vertices[i:i+batch_size]
        
        for vertex in batch_vertices:
            # Compute geodesic neighborhood
            neigh_mask = _approx_geodesic_mask_cpu(
                rows, cols, data, 
                vertex, n_vertices,
                max_iter=max_hops,
                radius=geodesic_radius
            )
            
            # Find faces that have at least one vertex in the neighborhood
            face_mask = np.zeros(len(faces_v), dtype=bool)
            for j in range(3):
                face_mask |= np.isin(faces_v[:, j], np.where(neigh_mask)[0])
            
            # Accumulate areas
            vertex_areas_pial[vertex] = np.sum(face_areas_pial[face_mask])
            vertex_areas_smooth[vertex] = np.sum(face_areas_smooth[face_mask])

    # Compute gyrification index
    denom = np.maximum(vertex_areas_smooth, 1e-6)
    gi = vertex_areas_pial / denom
    
    # Set NaN for isolated vertices
    gi[isolated_indices] = np.nan

    # Smooth GI values for isolated vertices using neighbors
    gi_smoothed = gi.copy()
    nan_mask = np.isnan(gi_smoothed)
    
    for idx in tqdm(np.where(nan_mask)[0], desc="Smoothing isolated vertices"):
        neighbors = adj[idx].nonzero()[1]
        if len(neighbors) > 0:
            neighbor_gi = gi[neighbors]
            neighbor_gi = neighbor_gi[~np.isnan(neighbor_gi)]
            if len(neighbor_gi) > 0:
                gi_smoothed[idx] = np.mean(neighbor_gi)
            else:
                gi_smoothed[idx] = 1.0  # fallback value for isolated vertices
        else:
            gi_smoothed[idx] = 1.0  # fallback value for isolated vertices

    # Cap upper outliers (e.g., above 99th percentile)
    upper_thr = np.nanpercentile(gi_smoothed, 99)
    gi_smoothed[gi_smoothed > upper_thr] = upper_thr

    return gi_smoothed


def _extract_edge_list_gpu(mesh) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """
    Extract edge list from a mesh for GPU processing.
    
    Args:
        mesh: Surface mesh
        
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
    
    return (
        cp.array(rows, dtype=cp.int32),
        cp.array(cols, dtype=cp.int32),
        cp.array(data, dtype=cp.float32)
    )


def _extract_edge_list_cpu(mesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract edge list from a mesh for CPU processing.
    
    Args:
        mesh: Surface mesh
        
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
    
    return (
        np.array(rows, dtype=np.int32),
        np.array(cols, dtype=np.int32),
        np.array(data, dtype=np.float32)
    )


def _build_adjacency_gpu(rows, cols, data, n_vertices):
    """
    Build CSR adjacency matrix on GPU.
    
    Args:
        rows, cols, data: Edge list components
        n_vertices: Number of vertices
        
    Returns:
        CSR matrix on GPU
    """
    return cp_csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))


def _approx_geodesic_mask_gpu(rows, cols, data, sources, n_vertices, max_iter, radius):
    """
    GPU implementation of geodesic neighborhood approximation.
    
    Args:
        rows, cols, data: Edge list components
        sources: List of source vertices
        n_vertices: Number of vertices
        max_iter: Maximum number of hops
        radius: Geodesic radius
        
    Returns:
        Boolean mask of vertices within the geodesic neighborhood
    """
    B = len(sources)
    inf = cp.float32(1e6)
    dist = inf * cp.ones((B, n_vertices), dtype=cp.float32)
    dist[cp.arange(B), sources] = 0.0

    # Parallel Bellman-Ford algorithm
    for _ in range(max_iter):
        cand = dist[:, rows] + data[None, :]
        new_dist = dist.copy()
        # Relax all edges
        for b in range(B):
            cp.minimum.at(new_dist[b], cols, cand[b])
        # Check for convergence
        if bool(cp.all(new_dist == dist)):
            break
        dist = new_dist

    return dist <= radius


def _approx_geodesic_mask_cpu(rows, cols, data, source, n_vertices, max_iter, radius):
    """
    CPU implementation of geodesic neighborhood approximation for a single source.
    
    Args:
        rows, cols, data: Edge list components
        source: Source vertex
        n_vertices: Number of vertices
        max_iter: Maximum number of hops
        radius: Geodesic radius
        
    Returns:
        Boolean mask of vertices within the geodesic neighborhood
    """
    inf = np.float32(1e6)
    dist = inf * np.ones(n_vertices, dtype=np.float32)
    dist[source] = 0.0
    
    # Create edge dictionary for faster access
    edge_dict = {}
    for i in range(len(rows)):
        if rows[i] not in edge_dict:
            edge_dict[rows[i]] = []
        edge_dict[rows[i]].append((cols[i], data[i]))
    
    # Bellman-Ford algorithm
    for _ in range(max_iter):
        changed = False
        for u in range(n_vertices):
            if dist[u] < inf and u in edge_dict:
                for v, w in edge_dict[u]:
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        changed = True
        if not changed:
            break
    
    return dist <= radius 

def _compute_gyrification_index(
    mesh: pv.PolyData,
    radius: float = 20.0,
    smoothing_iterations: int = 100,
    smoothing_lambda: float = 0.1,
) -> np.ndarray:
    """Calculate local gyrification index."""
    try:
        if HAS_CUPY:
            return _compute_gyrification_index_gpu(mesh, radius, smoothing_iterations, smoothing_lambda)
        else:
            return _compute_gyrification_index_cpu(mesh, radius, smoothing_iterations, smoothing_lambda)
    except Exception as e:
        raise FeatureExtractionError("gyrification index", f"Error calculating gyrification index: {str(e)}")
        return {} 
    

def compute_lgi(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Union[str, pv.PolyData] = None,
    radius: float = 20.0,
    lgi_smoothing_iterations: int = 100,
    lgi_smoothing_lambda: float = 0.1,
    force_cpu: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute Local Gyrification Index (LGI) for a cortical surface.
    
    Args:
        pial_mesh: Pial surface mesh (path or PyVista mesh)
        white_mesh: White surface mesh (path or PyVista mesh)
        radius: Radius for geodesic neighborhood in mm
        smoothing_iterations: Number of iterations for Laplacian smoothing
        smoothing_lambda: Relaxation factor for Laplacian smoothing
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple of (pial_lgi, white_lgi) where white_lgi is None if white_mesh is None
    """
    if isinstance(pial_mesh, str):
        pial_mesh = pv.read(pial_mesh)
    if isinstance(white_mesh, str):
        white_mesh = pv.read(white_mesh)
        
    if HAS_CUPY and not force_cpu:
        pial_lgi = _compute_gyrification_index_gpu(
            pial_mesh,
            geodesic_radius=radius,
            smooth_iters=lgi_smoothing_iterations,
            smooth_relax=lgi_smoothing_lambda
        )
        if white_mesh is not None:
            white_lgi = _compute_gyrification_index_gpu(
                white_mesh,
                geodesic_radius=radius,
                smooth_iters=lgi_smoothing_iterations,
                smooth_relax=lgi_smoothing_lambda
            )
        else:
            white_lgi = None
    else:
        pial_lgi = _compute_gyrification_index_cpu(
            pial_mesh,
            geodesic_radius=radius,
            smooth_iters=lgi_smoothing_iterations,
            smooth_relax=lgi_smoothing_lambda
        )
        if white_mesh is not None:
            white_lgi = _compute_gyrification_index_cpu(
                white_mesh,
                geodesic_radius=radius,
                smooth_iters=lgi_smoothing_iterations,
                smooth_relax=lgi_smoothing_lambda
            )
        else:
            white_lgi = None
            
    return pial_lgi, white_lgi 