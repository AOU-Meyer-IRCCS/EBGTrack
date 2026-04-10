# Trajectories Module

The `trajectories` module is designed for the statistical analysis and modeling of brain growth trajectories.

## Key Components

### `Container` (`container.py`)
Provides data structures for organizing feature data across multiple subjects and timepoints.

### `Features` (`features.py`)
A data structure that aggregates feature data from multiple subjects in a cohort. It organizes data into a "tidy" format suitable for statistical analysis (e.g., pandas DataFrame).

### `SubjectFeatureContainer` (`subject_features.py`)
Data structure for organizing feature data for a single subject across multiple timepoints.

### Growth Models (`models.py`)
Implements various mathematical models to fit growth data:
-   **Linear**: $y = ax + b$
-   **Exponential**: $y = ae^{bx}$
-   **Logistic**: $y = \frac{L}{1 + e^{-k(x-x_0)}}$
-   **Biphasic**: Models with different growth rates in different phases.

### Filtering (`feature_filters.py`)
Provides tools to filter cohort data based on:
-   Clinical findings (e.g., exclude subjects with specific anomalies).
-   Pathological status.
-   Gestational age ranges.

### `Hierarchy` (`hierarchy.py`)
Tools for hierarchical organization and analysis of brain structures.

### `Visualization` (`visualization.py`)
Visualization tools for trajectory analysis and growth modeling.

## Usage
This module allows researchers to:
1.  Extract features from processed brain data.
2.  Fit growth models to feature data across gestational ages.
3.  Compare individual subjects against normative trajectories (e.g., calculate Z-scores).
4.  Visualize feature trajectories and distributions.

**Usage Examples:**
- `examples/03_cohorts.ipynb` for creating cohorts and enrolling features.
- `examples/02_pipelines.ipynb` for producing the processed data that feeds trajectory analysis.
