# Segmentation Module

The `segmentation` module provides interfaces for automated brain segmentation tools. It supports both fetal and neonatal segmentation pipelines.

## Supported Methods

### `TWAI` (Trustworthy AI)
A deep learning-based segmentation tool for fetal brains.
-   **Target**: Fetal MRI.
-   **Implementation**: Wraps the external TWAI repository.
-   **Output**: Segmentation of cortical plate, white matter, ventricles, cerebellum, brainstem, etc.

### `SynthSeg`
A robust segmentation tool that works with diverse MRI contrasts and resolutions.
-   **Target**: Neonatal and adult MRI.
-   **Implementation**: Wraps the external SynthSeg repository.
-   **Output**: Detailed segmentation of cortical and subcortical structures.

To use SynthSeg, ensure you have set up the SynthSeg repository:

>Clone this repository.
>
>Create a virtual environment (i.e., with pip or conda) and install all the required packages.
>These depend on your python version, and here we list the requirements for Python 3.6 (requirements_3.6) and Python 3.8 (see requirements_3.8). The choice is yours, but in each case, please stick to the exact package versions.
>A first solution to install the dependencies, if you use pip, is to run setup.py (with and activated virtual environment): python setup.py install. Otherwise, we also give here the minimal commands to install the required packages using pip/conda for Python 3.6/3.8.
>
># Conda, Python 3.6:
>```bash
>conda create -n synthseg_36 python=3.6 tensorflow-gpu=2.0.0 keras=2.3.1 h5py==2.10.0 nibabel matplotlib -c anaconda -c conda-forge
>```
># Conda, Python 3.8:
>```bash
>conda create -n synthseg_38 python=3.8 tensorflow-gpu=2.2.0 keras=2.3.1 nibabel matplotlib -c anaconda -c conda-forge
>```

### Windows note (recommended)

On recent NVIDIA GPUs (e.g., RTX 30xx), the legacy `tensorflow-gpu=2.0/2.2` environments above can fail at runtime on Windows (e.g., cuBLAS execution errors).
We have validated the following environment on Windows with EBGTrack + SynthSeg, which also avoids the common `NumPy 2.x` incompatibility crash with TensorFlow 2.10.

> **Conda, Windows (tested): `synthseg_39`**
```bash
# Create a clean environment
conda create -n synthseg_39 python=3.9 -y

# Install CUDA runtime libraries (TensorFlow 2.10 on Windows expects CUDA 11.2 + cuDNN 8.1)
conda install -n synthseg_39 -c conda-forge cudatoolkit=11.2 cudnn=8.1 -y

# Install Python dependencies (keep NumPy <2 for TF 2.10)
conda run -n synthseg_39 pip install "tensorflow==2.10.*" "keras==2.10.*" "numpy==1.23.5" "scipy==1.10.1" nibabel matplotlib
```

If you see errors mentioning **NumPy 2.x** (e.g., `_ARRAY_API not found`), re-pin NumPy explicitly:
```bash
conda run -n synthseg_39 pip install "numpy==1.23.5"
```
># Pip, Python 3.6:
>```bash
>pip install tensorflow-gpu==2.0.0 keras==2.3.1 nibabel==3.2.2 matplotlib==3.3.4
>```
>
># Pip, Python 3.8:
>```bash
>pip install tensorflow-gpu==2.2.0 keras==2.3.1 protobuf==3.20.3 numpy==1.23.5 nibabel==5.0.1 matplotlib==3.6.2
>```
>


### `BIBSNet`
Deep learning-based segmentation for neonatal MRI.
-   **Target**: Neonatal MRI.
-   **Implementation**: Docker-based
-   **Docker Image**: `dcanumn/bibsnet:latest`
-   **Strengths**: Robust to variations in neonatal brain development
-   **Configuration**: Configurable through `ebgtrack` (backed by `ebgtrack.configs.configuration`)

## Implementation
Each method is implemented as a class inheriting from `SegmentationMethod` (in `methods.py`), which handles:
-   Preparing input data.
-   Running the external tool (via Docker or local environment).
-   Post-processing the output (e.g., label mapping).
-   Error handling and logging.
-   Label mapping and standardization.

## Usage
Segmentation methods are typically invoked automatically when running a subject's pipeline:
```python
from ebgtrack import Subject

subject = Subject("sub-001")
subject.fetal.run_pipeline("scan-28.5w")  # Automatically runs TWAI for fetal
subject.neonatal.run_pipeline("scan-2.0w")  # Automatically runs SynthSeg for neonatal
```

See `examples/02_pipelines.ipynb` for more details.
