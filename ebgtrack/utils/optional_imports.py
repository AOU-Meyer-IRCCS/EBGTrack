"""Centralized management of optional imports.

This module provides a single location for handling optional dependencies
with graceful fallbacks, avoiding duplication across the codebase.
"""

# Pandas
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    pd = None
    HAS_PANDAS = False

# PyVista
try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    pv = None
    HAS_PYVISTA = False

# Nibabel
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    nib = None
    HAS_NIBABEL = False

# CuPy and GPU libraries
try:
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
    from cupyx.scipy import sparse as cpsp
    HAS_CUPY = True
except ImportError:
    cp = None
    cp_csr_matrix = None
    cpsp = None
    HAS_CUPY = False

# Faiss (for nearest neighbors)
try:
    import faiss
    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

# Rich (for terminal formatting)
try:
    from rich.console import Console
    from rich.table import Table
    from rich import box
    from rich.style import Style
    HAS_RICH = True
except ImportError:
    Console = None
    Table = None
    box = None
    Style = None
    HAS_RICH = False

# Seaborn (for plotting)
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    sns = None
    HAS_SEABORN = False


__all__ = [
    # Pandas
    'pd', 'HAS_PANDAS',
    # PyVista
    'pv', 'HAS_PYVISTA',
    # Nibabel
    'nib', 'HAS_NIBABEL',
    # CuPy
    'cp', 'cp_csr_matrix', 'cpsp', 'HAS_CUPY',
    # Faiss
    'faiss', 'HAS_FAISS',
    # Rich
    'Console', 'Table', 'box', 'Style', 'HAS_RICH',
    # Seaborn
    'sns', 'HAS_SEABORN',
]
