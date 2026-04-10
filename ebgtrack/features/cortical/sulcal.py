"""
Sulcal depth extraction module.
Calculates sulcal depth for brain surfaces from both fetal and neonatal data.
"""

import os
from typing import Dict, List, Optional, Union, Tuple
from termcolor import colored
import pyvista as pv
import numpy as np
from scipy.spatial import ConvexHull
from tqdm import tqdm
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.exceptions import FeatureExtractionError
from .commons import (
    extract_edge_list,
    build_adjacency,
    compute_laplacian_smoothing,
    HAS_CUPY,
    cp
)


def _compute_sulcal_depth(target_mesh, use_convex_hull=True):
    if HAS_CUPY and use_convex_hull:
        return _compute_sulcal_depth_gpu(target_mesh)
    elif HAS_CUPY and not use_convex_hull:
        return _compute_sulcal_depth_gpu_smoothed(target_mesh)
    elif not HAS_CUPY and use_convex_hull:
        return _compute_sulcal_depth_cpu(target_mesh)
    else:
        return _compute_sulcal_depth_cpu_smoothed(target_mesh)

def _compute_sulcal_depth_gpu(target_mesh, batch_size=1024):
    """
    Compute sulcal depth as the minimum distance from each vertex on the target_mesh
    to the convex hull (cerebral hull) in batches to reduce GPU memory usage.

    Args:
        target_mesh: The cortical surface mesh
        batch_size: Number of hull triangles to process in each batch
    
    Returns:
        Array of sulcal depth values (one per vertex)
    """
    # Get the points from the mesh
    points = target_mesh.points

    # Compute the convex hull using SciPy on CPU
    try:
        hull = ConvexHull(points)
    except Exception as e:
        print_warning("Convex hull computation failed. Found NANs in the mesh.")
        shape = points.shape
        print_file(f"Shape of points: {shape}")
        for i in range(shape[0]):
            if np.isnan(points[i, 0]) or np.isnan(points[i, 1]) or np.isnan(points[i, 2]):
                print_file(f"Point {i}: {points[i]}")
                
        raise e
        
    hull_triangles = points[hull.simplices]  # shape (num_triangles, 3, 3)

    # Transfer data to GPU
    cp_points = cp.array(points)              # shape (N, 3)
    cp_triangles = cp.array(hull_triangles)   # shape (num_triangles, 3, 3)

    N = cp_points.shape[0]  # number of surface points
    num_triangles = cp_triangles.shape[0]

    # Initialize sulcal_depths with a high value (infinity) for each point
    sulcal_depths = cp.full((N,), cp.inf)

    # Reshape points to (N, 1, 3) so they can broadcast with each triangle batch
    p_expanded = cp_points[:, None, :]  # shape (N, 1, 3)

    # Process triangles in batches
    for i in tqdm(range(0, num_triangles, batch_size), desc="Computing sulcal depth (GPU)"):
        # Select a batch of triangles
        triangles_batch = cp_triangles[i:i + batch_size]  # shape (B, 3, 3)
        B = triangles_batch.shape[0]

        # Separate vertices and reshape to (1, B, 3) for broadcasting
        v0 = triangles_batch[:, 0, :][None, :, :]
        v1 = triangles_batch[:, 1, :][None, :, :]
        v2 = triangles_batch[:, 2, :][None, :, :]

        # Compute the distances from all points to the current batch of triangles
        d_batch = _point_to_triangle_distance(p_expanded, v0, v1, v2)  # shape (N, B)

        # Update the minimum distance per point
        sulcal_depths = cp.minimum(sulcal_depths, cp.min(d_batch, axis=1))

    return cp.asnumpy(sulcal_depths)


def _compute_sulcal_depth_cpu(target_mesh):
    """
    CPU implementation of sulcal depth calculation.
    
    Args:
        target_mesh: The cortical surface mesh
    
    Returns:
        Array of sulcal depth values (one per vertex)
    """
    from scipy.spatial import distance

    # Get the points from the mesh
    points = np.array(target_mesh.points)

    # Compute the convex hull 
    try:
        hull = ConvexHull(points)
    except Exception as e:
        print_warning("Convex hull computation failed. Found NANs in the mesh.")
        print_warning("Nans at:")
        shape = points.shape
        print_file(f"Shape of points: {shape}")
        for i in range(shape[0]):
            if np.isnan(points[i, 0]) or np.isnan(points[i, 1]) or np.isnan(points[i, 2]):
                print_file(f"Point {i}: {points[i]}")
                
        raise e
        
    # Get hull triangles
    hull_triangles = points[hull.simplices]

    # Create a PolyData mesh from the hull to use PyVista's functionality
    hull_mesh = pv.PolyData(points, np.hstack(([3], hull.simplices.flatten())).reshape(-1, 4))
    
    # Calculate distance from each vertex to the hull
    sulcal_depths = np.zeros(len(points))
    
    # For smaller meshes, we can use a simpler approach
    if len(points) < 10000:
        for i, point in tqdm(enumerate(points), total=len(points), desc="Computing sulcal depth"):
            # Find closest point on the hull
            closest_point, _ = hull_mesh.find_closest_point(point)
            sulcal_depths[i] = np.linalg.norm(point - closest_point)
    else:
        # For larger meshes, use a more efficient batch processing approach
        batch_size = 1000
        for i in tqdm(range(0, len(points), batch_size), desc="Computing sulcal depth"):
            end_idx = min(i + batch_size, len(points))
            batch_points = points[i:end_idx]
            closest_points, _ = hull_mesh.find_closest_point(batch_points)
            sulcal_depths[i:end_idx] = np.linalg.norm(batch_points - closest_points, axis=1)
    
    return sulcal_depths

def _compute_sulcal_depth_cpu_smoothed(target_mesh):
    """
    CPU implementation of sulcal depth calculation using Laplacian smoothing.
    """
    # Get smoothed points
    pts_smooth = compute_laplacian_smoothing(target_mesh, use_gpu=False)
    pts = np.asarray(target_mesh.points, dtype=np.float32)

    # Calculate normals for original surface
    target_mesh.compute_normals(point_normals=True, cell_normals=False)
    normals = np.asarray(target_mesh.point_data['Normals'])

    # Calculate sulcal depth as signed distance along normals
    sulcal_depths = np.zeros(len(pts), dtype=np.float32)
    for i in range(len(pts)):
        # Project point difference onto normal
        diff = pts[i] - pts_smooth[i]
        sulcal_depths[i] = np.dot(diff, normals[i])

    return sulcal_depths

def _compute_sulcal_depth_gpu_smoothed(target_mesh):
    """
    GPU implementation of sulcal depth calculation using Laplacian smoothing.
    """
    # Get smoothed points
    pts_smooth = compute_laplacian_smoothing(target_mesh, use_gpu=True)
    pts = cp.asarray(target_mesh.points, dtype=cp.float32)

    # Calculate normals for original surface
    target_mesh.compute_normals(point_normals=True, cell_normals=False)
    normals = cp.asarray(target_mesh.point_data['Normals'])

    # Calculate sulcal depth as signed distance along normals
    sulcal_depths = cp.zeros(len(pts), dtype=cp.float32)
    for i in range(len(pts)):
        # Project point difference onto normal
        diff = pts[i] - pts_smooth[i]
        sulcal_depths[i] = cp.dot(diff, normals[i])

    return cp.asnumpy(sulcal_depths)

def _point_to_triangle_distance(p, v0, v1, v2):
    """
    Compute the Euclidean distance from points p to triangles defined by (v0, v1, v2)
    using a vectorized formulation in CuPy.
    
    Args:
        p: shape (N, M, 3) - Points (expanded over triangles)
        v0, v1, v2: shape (N, M, 3) - Vertices of triangles
    
    Returns:
        distances: shape (N, M) - Distance from each point to each triangle
    """
    # Triangle edges and vector from v0 to point
    edge0 = v1 - v0  # (N, M, 3)
    edge1 = v2 - v0  # (N, M, 3)
    v0p = p - v0     # (N, M, 3)

    # Compute dot products
    dot00 = cp.sum(edge0 * edge0, axis=2)
    dot01 = cp.sum(edge0 * edge1, axis=2)
    dot11 = cp.sum(edge1 * edge1, axis=2)
    dot0p = cp.sum(edge0 * v0p, axis=2)
    dot1p = cp.sum(edge1 * v0p, axis=2)

    # Compute barycentric coordinates
    denom = dot00 * dot11 - dot01**2
    # Prevent division by zero:
    denom = cp.where(denom == 0, 1e-8, denom)
    u = (dot11 * dot0p - dot01 * dot1p) / denom
    v = (dot00 * dot1p - dot01 * dot0p) / denom

    # Compute the projection on the triangle's plane
    proj = v0 + u[..., None]*edge0 + v[..., None]*edge1  # (N, M, 3)
    d_proj = cp.linalg.norm(p - proj, axis=2)  # (N, M)

    # Identify projections that lie inside the triangle
    is_inside = (u >= 0) & (v >= 0) & ((u + v) <= 1)

    # For points where projection lies outside, compute distances to triangle edges
    def dist_to_segment(p, a, b):
        # p: (N, M, 3), a, b: (N, M, 3)
        ab = b - a
        t = cp.sum((p - a) * ab, axis=2) / cp.sum(ab * ab, axis=2)
        t = cp.clip(t, 0, 1)
        projection = a + t[..., None] * ab
        return cp.linalg.norm(p - projection, axis=2)
    
    d_edge0 = dist_to_segment(p, v0, v1)
    d_edge1 = dist_to_segment(p, v1, v2)
    d_edge2 = dist_to_segment(p, v2, v0)
    d_edge = cp.minimum(cp.minimum(d_edge0, d_edge1), d_edge2)

    # For each point, choose the appropriate distance
    distances = cp.where(is_inside, d_proj, d_edge)
    return distances 

def compute_sulcal_depth(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Union[str, pv.PolyData] = None,
    use_convex_hull: bool = True,
    force_cpu: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute sulcal depth for a cortical surface.
    
    Args:
        pial_mesh: Pial surface mesh (path or PyVista mesh)
        white_mesh: White surface mesh (path or PyVista mesh)
        use_convex_hull: Whether to use convex hull method (True) or Laplacian smoothing (False)
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple of (pial_depth, white_depth) where white_depth is None if white_mesh is None
    """
    try:
        print_progress("Calculating sulcal depth...")
        
        # Load meshes
        pial = pv.read(pial_mesh) if not isinstance(pial_mesh, pv.PolyData) else pial_mesh
        white = pv.read(white_mesh) if not isinstance(white_mesh, pv.PolyData) else white_mesh
        
        # Calculate sulcal depth
        if HAS_CUPY and not force_cpu:
            if use_convex_hull:
                pial_depth = _compute_sulcal_depth_gpu(pial)
                if white is not None:
                    white_depth = _compute_sulcal_depth_gpu(white)
                else:
                    white_depth = None
            else:
                pial_depth = _compute_sulcal_depth_gpu_smoothed(pial)
                if white is not None:
                    white_depth = _compute_sulcal_depth_gpu_smoothed(white)
                else:
                    white_depth = None
        else:
            if use_convex_hull:
                pial_depth = _compute_sulcal_depth_cpu(pial)
                if white is not None:
                    white_depth = _compute_sulcal_depth_cpu(white)
                else:
                    white_depth = None
            else:
                pial_depth = _compute_sulcal_depth_cpu_smoothed(pial)
                if white is not None:
                    white_depth = _compute_sulcal_depth_cpu_smoothed(white)
                else:
                    white_depth = None
        
        print_success("Sulcal depth calculation completed.")
        return pial_depth, white_depth
        
    except Exception as e:
        raise FeatureExtractionError("sulcal depth", f"Error calculating sulcal depth: {str(e)}")
        return None, None 