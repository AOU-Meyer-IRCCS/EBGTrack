<div align="center">
  <img src="images/ebgtrack-logo-ref.png" alt="EBGTrack Logo" width="350">

  [![Paper](https://img.shields.io/badge/paper-IEEE%20MetroXRAINE%202025-blue)](https://doi.org/10.1109/MetroXRAINE66377.2025.11340175) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
  
  **EBGTrack** (Early Brain Growth Tracking) is a comprehensive Python package designed for the processing, analysis, and tracking of fetal and neonatal brain development using MRI data. It provides a complete framework for managing subjects, executing complex processing pipelines (reconstruction, segmentation, surface extraction), extracting morphological features, and analyzing growth trajectories across gestational and postnatal ages.
  
</div>


<div align="center">
  <img src="images/featurediag.svg" 
  alt="EBGTrack Features" >
<ul>
</div>
<li> <b>Subject Management</b>: Create and manage subjects with multiple scans (fetal and neonatal) and associated metadata.
<li> <b>Automated Pipelines</b>: Execute end-to-end processing pipelines including super-resolution reconstruction, brain segmentation, and surface extraction.
<li> <b>Morphological Feature Extraction</b>: Extract cortical (thickness, curvature, LGI), subcortical (volumes, asymmetries) features.
<li> <b>Cohort Management</b>: Group subjects into cohorts with filtering capabilities based on demographics, findings, and features.
<li> <b>Clinical Findings System</b>: Record and manage clinical observations and anomalies associated with subjects.
<li> <b>Growth Trajectory Analysis</b>: Model and analyze developmental trajectories of morphological features over gestational and postnatal ages.
</ul>

## Project Structure

The package is organized into the following modules:
```text
project_root/
├── core/                   # Subject management & pipeline orchestration
│   ├── domain_entities/    # Scan, ScanSet, Modality classes
│   └── pipeline/           # Execution framework
├── cohorts/                # Filtering logic & dataset creation
├── features/               # Morphological extraction algorithms
│   ├── cortical/           # Thickness, curvature, LGI
│   ├── subcortical/        # Volume & asymmetry metrics
│   └── cerebellar/         # TCD regression (WIP)
├── findings/               # Clinical definitions & anomalies
├── labels/                 # Atlas definitions (TWAI, SynthSeg, etc.)
├── preprocessing/          # N4 Bias, Brain extraction, Registration
├── reconstruction/         # SRR interfaces (NeSVoR, SVRTK, NiftyMIC)
├── segmentation/           # AI Segmentation tools
├── surface/                # Mesh generation & topology correction
├── trajectories/           # Statistical growth modeling
├── utils/                  # I/O, Docker integration, GPU tools
├── visualizations/         # Plotting & EBGTrack styling
└── configs/                # External tools configuration
```
## Installation

### 1. Clone the repository:
```bash
git clone https://github.com/AOU-Meyer-IRCCS/EBGTrack/
cd EBGTrack
```

### 2. Configure the environment:
The package requires its dependencies to be installed via `conda`. We provide an `environment.yaml` file that can be used as follows:
```bash
conda env create -f environment.yaml
conda activate ebgtrack-env
```
While `pip` installation is possible, some modules, such as `faiss-gpu`, which is required for accelerated nearest-neighbor computations, may encounter issues on Windows when installed via `pip`. Using conda is the way.

### 3. Setup Docker:

**Linux (Ubuntu/Debian example):**
```bash
sudo apt-get update
sudo apt-get install docker.io
sudo usermod -aG docker $USER
newgrp docker
```
Windows:
- Install [Docker Desktop for Windows](https://www.docker.com/products/docker-desktop/)
- During installation, enable WSL 2 integration if using Windows Subsystem for Linux.
- After installation, log out and log back in to apply group/permission changes.

### 4. Pull Docker images:

| Docker Image | Repository Link |
| :--- | :--- |
| `twai:latest` | [TWAI GitHub](https://github.com/LucasFidon/trustworthy-ai-fetal-brain-segmentation) |
| `dcanumn/bibsnet:latest` | [BIBSnet GitHub](https://github.com/DCAN-Labs/BIBSnet) |
| `biomedia/dhcp-structural-pipeline:fetal` | [dHCP Pipeline GitHub](https://github.com/BioMedIA/dhcp-structural-pipeline/tree/fetal) |
| `fetalsvrtk/svrtk:general_auto_amd` | [SVRTK GitHub](https://github.com/SVRTK/SVRTK) |
| `renbem/niftymic:latest` | [NiftyMIC GitHub](https://github.com/gift-surg/NiftyMIC) |
| `junshenxu/nesvor` | [NeSVoR GitHub](https://github.com/MBYazdani/nesvor) |
| `faghihpirayesh/fetal-bet` | [Fetal-BET GitHub](https://github.com/faghihpirayesh/Fetal-BET) |

```
docker pull twai:latest
docker pull dcanumn/bibsnet:latest
docker pull biomedia/dhcp-structural-pipeline:fetal
docker pull fetalsvrtk/svrtk:general_auto_amd
docker pull renbem/niftymic:latest
docker pull junshenxu/nesvor
docker pull faghihpirayesh/fetal-bet
```

### 5. Download Required Repositories:

TWAI :
```
git clone https://github.com/LucasFidon/trustworthy-ai-fetal-brain-segmentation
```
for better integration we suggest using our fork of TWAI:
```
git clone https://github.com/FrancescoCorrenti/trustworthy-ai-fetal-brain-segmentation-backbone-only
```
[SynthSeg](https://github.com/BBillot/SynthSeg) :
```
git clone https://github.com/BBillot/SynthSeg
```
SynthSeg is used required for the parcellation of neonatal brains, if you are not interestend in parcellation of specific regions you can skip this step, but remember to use the `quick` pipeline preset to avoid parcellation steps. If you plan to use SynthSeg, follow the installation instructions in the SynthSeg repository to set it up properly: more details can be found in the [Segmentation README](ebgtrack/segmentation/README.md).
These repositories are mandatory to execute segmentation steps.

## Quick Start

For a quick overview of the package capabilities, see the interactive Jupyter notebooks in the `examples/` directory.

## Configuration

Before processing any data, you need to configure the data directories and external repositories. This ensures the package can locate necessary input data and external tools. Always start by restoring defaults for clean configuration.

See **[00_configuration.ipynb](examples/00_configuration.ipynb)** for an interactive tutorial.

## Usage Guide

### 1. Creating Subjects and Adding Scans

The `Subject` class is central to managing individual participant data. You can create a subject and add different types of scans (fetal or neonatal) to them.

See **[01_subjects.ipynb](examples/01_subjects.ipynb)** for a complete tutorial.

```python
from ebgtrack.core.domain_entities.subject import Subject

# Create a new subject instance
subject = Subject("sub-001")

# Add a fetal scan at 28 weeks 3 days
subject.add_fetal_scan(
    scan_id="scan-28w3d",
    scan_age={'weeks': 28, 'days': 3}, 
    scan_path="/path/to/raw/scan", 
  # Optional: copy only files matching this regex when scan_path is a directory
  scan_regex=r".*\\.nii(\\.gz)?$",
    needs_reconstruction=True
)

# Access scan information
scan = subject.fetal.scans["scan-28w3d"]
```

### 2. Running Pipelines

The package provides automated pipelines for processing scans. You can run the full pipeline or specific steps (e.g., just segmentation).

See **[02_pipelines.ipynb](examples/02_pipelines.ipynb)** for detailed examples.

```python
import ebgtrack as ebgt

# Run the full pipeline for a fetal scan
subject.fetal.run_pipeline(scan_id="scan-28w3d")

# Run specific pipeline steps
subject.fetal.run_pipeline(
    scan_id="scan-28w3d",
    force_steps=["brain_segmentation", "surface_extraction"]
)

# Visualize pipeline outputs
subject.fetal.plot(scan_id="scan-28w3d", step=ebgt.steps.pipeline.SRR)
subject.fetal.plot(scan_id="scan-28w3d", step=ebgt.steps.pipeline.SEGMENTATION)
```

### 3. Cohort Management and Analysis

Group subjects into cohorts for population-level analysis with filtering capabilities.

See **[03_cohorts.ipynb](examples/03_cohorts.ipynb)** for comprehensive examples.

```python
from ebgtrack.cohorts import create_cohort, load_cohort

# Create a cohort
cohort = create_cohort(
    name="study_cohort", 
    subjects=[subject1, subject2, subject3],
    save_immediately=True
)
```

### 4. Clinical Findings

Record and manage clinical observations and anomalies associated with subjects.

```python
import ebgtrack as ebgt
from ebgtrack.findings import (
    Ventriculomegaly, CCAgenesis
)
from ebgtrack.findings.enums import Lateralization, Severity, BrainRegion

# Add clinical findings to a subject
vm_finding = Ventriculomegaly(
    side=Lateralization.BILATERAL,
    severity=Severity.SEVERE,
    description="Severe bilateral ventriculomegaly"
)
subject.add_finding(vm_finding)

# Add corpus callosum agenesis
cc_finding = CCAgenesis(
    description="Complete agenesis of corpus callosum"
)
subject.add_finding(cc_finding)

# Retrieve all findings
all_findings = subject.get_findings()

# Filter cohort by findings
cohort_with_vm = cohort.where(has_finding(ebgt.findings.Ventriculomegaly))
cohort_without_ccagenesis = cohort.where(~has_finding(ebgt.findings.CCAgenesis))
```

### 5. Feature Extraction and Analysis

Extract morphological features from processed brain data.
Those can be accessed from a pandas dataframe inside python, easily, at the subject or cohort level.
See more in [03_cohorts.ipynb](examples/03_cohorts.ipynb).

```python
# Features are automatically extracted during pipeline execution
subject.fetal.run_pipeline(scan_id="scan-28w3d")
subject.enroll_features(scan_type="fetal")
subject.features.pial.l.curvature.get_stats()
```

### 6. Trajectory Analysis and Modeling

Model growth trajectories and analyze feature development over gestational age.

See **[04_trajectories.ipynb](examples/04_trajectories.ipynb)** for a complete tutorial.

```python
from ebgtrack.trajectories import LinearModel
from ebgtrack.cohorts.filters import has_finding
from ebgtrack.findings import CerebellumHypoplasia

# Fit a growth curve directly on an accessor's (age, value) pairs
# volume_mm3 is already scalar per scan, so no reduction is needed here
# (reduction is only required for vertex-level cortical features like lgi/curvature)
model = cohort.features.cerebellum.l.volume_mm3.fit_model(LinearModel)
model.predict([25, 30, 35])  # weeks GA -> predicted volume

# Or let EBGTrack pick the best-fitting model by AIC
best_model, best_model_name, aic_scores = cohort.features.cerebellum.l.volume_mm3.select_best_model()

# Fit a normative trajectory on a reference set, then flag deviating subjects
detector = cohort.features.cerebellum.l.volume_mm3.fit_anomaly_detector(
    reference=~has_finding(CerebellumHypoplasia),
    model_class=LinearModel,
    full_cohort=cohort,
)
result = detector.flag(test=has_finding(CerebellumHypoplasia), method="residual_zscore", full_cohort=cohort)
detector.plot()
```



## Examples

The `examples/` directory contains interactive Jupyter notebooks demonstrating key features:

- **[00_configuration.ipynb](examples/00_configuration.ipynb)**: Setting up EBGTrack configuration
- **[01_subjects.ipynb](examples/01_subjects.ipynb)**: Creating subjects and managing scans
- **[02_pipelines.ipynb](examples/02_pipelines.ipynb)**: Running processing pipelines
- **[03_cohorts.ipynb](examples/03_cohorts.ipynb)**: Cohort management and filtering
- **[04_trajectories.ipynb](examples/04_trajectories.ipynb)**: Growth trajectory modeling, anomaly detection, and longitudinal prediction

Each notebook includes practical examples and explanations to help you get started quickly.
EBGTrack is under active development, and more examples will be added over time.

We have successfully applied EBGTrack to fit growth trajectories from healthy subjects and analyze morphological features in pathological subjects. 
We present here an example of trajectory analysis for cerebellar volume in a cohort of healthy subjects, along with a pathological case and its deviation from the normative trajectory.
<div align="center">
  <img src="images/cerebellar_volume_trajectory_example.jpg" 
  width="500"
  alt="Cerebellar Volume Trajectory Example" >
</div>

## Troubleshooting

**Out of Memory Errors**
- Reduce batch size of cortical feature extraction operations
- Use CPU instead of GPU for memory-intensive operations

**Segmentation Quality Issues**
- Ensure input SRR quality is good
- Try different reconstruction methods or parameters

## Module Documentation

For detailed documentation on each module, see the README files in each subdirectory:

- [cohorts/README.md](ebgtrack/cohorts/README.md) - Cohort management and filtering
- [core/README.md](ebgtrack/core/README.md) - Core classes and pipeline execution
- [features/README.md](ebgtrack/features/README.md) - Feature extraction methods
- [findings/README.md](ebgtrack/findings/README.md) - Clinical findings system
- [labels/README.md](ebgtrack/labels/README.md) - Brain atlas labels
- [preprocessing/README.md](ebgtrack/preprocessing/README.md) - Preprocessing steps
- [reconstruction/README.md](ebgtrack/reconstruction/README.md) - SRR methods
- [segmentation/README.md](ebgtrack/segmentation/README.md) - Segmentation tools
- [surface/README.md](ebgtrack/surface/README.md) - Surface extraction and processing
- [trajectories/README.md](ebgtrack/trajectories/README.md) - Growth trajectory analysis
- [utils/README.md](ebgtrack/utils/README.md) - Utility functions
- [visualizations/README.md](ebgtrack/visualizations/README.md) - Visualization tools



## Contributing

Please refer to `COPILOT_INSTRUCTIONS.md` for guidelines on code structure and development practices.

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes with appropriate tests
4. Submit a pull request with a clear description

## Support

For questions and issues:
- Open an issue on GitHub
- Check existing documentation in module README files
- Review example notebooks in `examples/`

## Acknowledgments

This package integrates several external tools:
- **TWAI**: Trustworthy AI for fetal brain segmentation
- **SynthSeg**: Robust segmentation across contrasts
- **NeSVoR**: Neural slice-to-volume reconstruction
- **NiftyMIC**: Traditional super-resolution reconstruction
- **SVRTK**: Advanced slice-to-volume reconstruction toolkit
- **BIBSNet**: Baby Imaging for Behavioral Studies Network segmentation
- **DHCP**: Developing Human Connectome Project pipeline

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@inproceedings{EBGTrack2025,
  title={Tracking Structural Patterns in Early Brain Growth: an Automated Pipeline for Longitudinal Fetal and Neonatal MRI},
  author={Correnti, F. and Fiori, S. and Guerrini, R. and Lenge, M.},
  booktitle={2025 IEEE International Conference on Metrology for eXtended Reality, Artificial Intelligence and Neural Engineering (MetroXRAINE)},
  year={2025},
  pages={972-977},
  doi={10.1109/MetroXRAINE66377.2025.11340175},
  url={https://github.com/AOU-Meyer-IRCCS/EBGTrack}
}
```

---

**Developed and maintained by AOU Meyer IRCCS**
