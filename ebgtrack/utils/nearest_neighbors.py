"""
Nearest neighbors utility module.
Provides functions for computing nearest neighbors for brain surface meshes.
"""

from typing import Union, Optional
import numpy as np
from pyvista import PolyData

try:
    import cupy as cp
    import faiss
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

def get_nearest_neighbors(mesh, vertex_ids, k_total=3000):
    """
    Get the k nearest neighbors for multiple vertices.
    Automatically selects GPU or CPU implementation based on availability.
    
    Args:
        mesh: The mesh or point cloud (PolyData or numpy array)
        vertex_ids: Indices of vertices to find neighbors for
        k_total: Number of neighbors to find
        
    Returns:
        Array of neighbor indices for each vertex
    """
    if HAS_CUPY:
        return get_nearest_neighbors_gpu(mesh, vertex_ids, k_total=k_total)
    else:
        return get_nearest_neighbors_cpu(mesh, vertex_ids, k_total=k_total)

def get_nearest_neighbors_gpu(
    mesh: Union[PolyData, np.ndarray, "cp.ndarray"], 
    vertex_ids: Union[np.ndarray, "cp.ndarray"], 
    k_total: int = 3000, 
    k_chunk: int = 256, 
    query_batch_size: int = 512
) -> "cp.ndarray":
    """
    Get the k_total-nearest neighbors for multiple vertices using FAISS on GPU
    by chunking both the queries and the neighbors to avoid memory issues.
    
    Args:
        mesh: The mesh or point cloud (PolyData or numpy array)
        vertex_ids: Indices of vertices to find neighbors for
        k_total: Total number of neighbors to find
        k_chunk: Chunk size for neighbors to avoid memory issues
        query_batch_size: Batch size for query vertices
        
    Returns:
        CuPy array of neighbor indices for each vertex
    """
    # Convert mesh to points (on GPU)
    if isinstance(mesh, cp.ndarray):
        points = mesh
    elif isinstance(mesh, PolyData):
        points = cp.array(mesh.points, dtype=cp.float32)
    else:
        points = cp.array(mesh, dtype=cp.float32)

    # Convert vertex_ids to cupy array if needed
    if isinstance(vertex_ids, np.ndarray):
        vertex_ids = cp.array(vertex_ids)

    # Initialize FAISS GPU index
    d = points.shape[1]
    index = faiss.IndexFlatL2(d)
    res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(points.get())

    n_queries = len(vertex_ids)
    results = []

    for q_start in range(0, n_queries, query_batch_size):
        q_end = min(q_start + query_batch_size, n_queries)
        batch_ids = vertex_ids[q_start:q_end]
        batch_points = points[batch_ids]

        batch_indices = cp.empty((len(batch_ids), k_total), dtype=cp.int64)
        batch_distances = cp.empty((len(batch_ids), k_total), dtype=cp.float32)

        for chunk in range((k_total + k_chunk - 1) // k_chunk):
            start = chunk * k_chunk
            end = min(start + k_chunk, k_total)
            k = end - start
            distances, indices = index.search(batch_points.get(), k)
            batch_indices[:, start:end] = cp.asarray(indices)
            batch_distances[:, start:end] = cp.asarray(distances)

        sorted_order = cp.argsort(batch_distances, axis=1)
        sorted_indices = cp.take_along_axis(batch_indices, sorted_order, axis=1)
        results.append(sorted_indices)

    return cp.concatenate(results, axis=0)

def get_nearest_neighbors_cpu(
    mesh: Union[PolyData, np.ndarray], 
    vertex_ids: np.ndarray, 
    k_total: int = 3000, 
    batch_size: int = 100
) -> np.ndarray:
    """
    CPU implementation of nearest neighbors search using scikit-learn.
    
    Args:
        mesh: The mesh or point cloud (PolyData or numpy array)
        vertex_ids: Indices of vertices to find neighbors for
        k_total: Number of neighbors to find
        batch_size: Number of queries to process at once
        
    Returns:
        NumPy array of neighbor indices for each vertex
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError:
        raise ImportError("scikit-learn is required for CPU-based nearest neighbors search")
    
    # Convert mesh to points
    if isinstance(mesh, PolyData):
        points = np.array(mesh.points)
    else:
        points = np.array(mesh)
    
    # Build the k-d tree for fast querying
    nn = NearestNeighbors(n_neighbors=k_total, algorithm='auto', n_jobs=-1)
    nn.fit(points)
    
    # Process queries in batches to save memory
    all_indices = np.zeros((len(vertex_ids), k_total), dtype=np.int64)
    
    for i in range(0, len(vertex_ids), batch_size):
        batch_ids = vertex_ids[i:min(i+batch_size, len(vertex_ids))]
        batch_points = points[batch_ids]
        
        # Query the nearest neighbors
        distances, indices = nn.kneighbors(batch_points)
        all_indices[i:i+len(batch_ids)] = indices
    
    return all_indices 