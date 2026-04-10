# Cohorts Subpackage

Cohort management and filtering system for EBGTrack.

## Overview

This package provides:

- **Cohort Management**: Create, load, save cohorts of subjects
- **Filtering System**: Filter cohorts with complex logical expressions
- **Status Reporting**: Check pipeline step completion and volume availability

## Quick Start

```python
from ebgtrack.cohorts import (
    Cohort, create_cohort, load_cohort,
    has_step, has_finding, ga_greater_than
)
from ebgtrack.core.domain_entities.subject import Subject

# Create a cohort
subjects = [subject1, subject2, subject3]
cohort = create_cohort("my_study", subjects, save_immediately=True)

# Load existing cohort
cohort = load_cohort("/path/to/my_study.ebgt.cohort")

# Simple filtering
filtered = cohort.where(has_step("brain_srr"))

# Complex filtering with logical operators
filtered = cohort.where(
    has_step("brain_srr") & 
    has_finding("Dilation") & 
    ga_greater_than(25)
)

# Exclude subjects
filtered = cohort.where(~has_finding("Cyst"))

# Method chaining
filtered = cohort.where(has_step("brain_srr")).where(ga_greater_than(20))
```

## Filtering System

The new filtering system uses `FilterCondition` objects that can be combined with logical operators.

### Factory Functions

```python
from ebgtrack.cohorts import (
    has_step, has_finding, 
    ga_greater_than, ga_less_than, ga_between,
    has_any_findings, matches_custom
)
from ebgtrack.cohorts.filters import FilterLevel

# Filter by pipeline step completion
cohort.where(has_step("brain_srr"))
cohort.where(has_step("brain_segmentation"))

# Filter by findings
cohort.where(has_finding("Dilation"))
cohort.where(has_finding(identifier="Cyst", region="temporal"))
cohort.where(has_any_findings())  # Any pathological finding

# Filter by gestational age
cohort.where(ga_greater_than(25))
cohort.where(ga_less_than(30))
cohort.where(ga_between(20, 30))

# Filter by pathological status
cohort.where(matches_custom(
    lambda subject: subject.has_pathological_findings(),
    level=FilterLevel.SUBJECT,
    description="subjects with pathological findings"
))
cohort.where(matches_custom(
    lambda subject: not subject.has_pathological_findings(),
    level=FilterLevel.SUBJECT,
    description="subjects without pathological findings"
))

# Custom filtering
cohort.where(matches_custom(
    lambda scan: scan.modality == "T2",
    description="T2 scans only"
))
```

### Logical Operators

Combine conditions using Python's `&` (AND), `|` (OR), and `~` (NOT) operators:

```python
# AND: all conditions must be true
filtered = cohort.where(
    has_step("brain_srr") & ga_greater_than(25) &
    matches_custom(lambda subject: subject.has_pathological_findings(), level=FilterLevel.SUBJECT)
)

# OR: at least one condition must be true
filtered = cohort.where(
    has_finding("Dilation") | has_finding("Cyst")
)

# NOT: negate a condition
filtered = cohort.where(~has_finding("Cyst"))

# Complex expressions
filtered = cohort.where(
    (has_step("brain_srr") & ga_greater_than(20)) |
    (has_step("brain_segmentation") & ga_greater_than(25))
)

# Exclude pathological subjects with complete segmentation
neurotypical_processed = cohort.where(
    matches_custom(
        lambda subject: not subject.has_pathological_findings(),
        level=FilterLevel.SUBJECT
    ) & has_step("brain_segmentation")
)
```

### Scan Type Filtering

Filter specific scan types (fetal/neonatal):

```python
# Only fetal scans
filtered = cohort.where(
    has_step("brain_srr"), 
    scan_type_filter="fetal"
)

# Only neonatal scans
filtered = cohort.where(
    has_step("brain_srr"),
    scan_type_filter="neonatal"
)
```

### Custom Filtering

Create custom filters for complex logic:

```python
from ebgtrack.cohorts import matches_custom, FilterLevel

# Scan-level custom filter
high_res = cohort.where(matches_custom(
    lambda scan: scan.zooms and scan.zooms[0][0] < 1.0,
    level=FilterLevel.SCAN,
    description="high resolution scans"
))

# Subject-level custom filter
young_mothers = cohort.where(matches_custom(
    lambda subject: subject.maternal_age < 30,
    level=FilterLevel.SUBJECT,
    description="young maternal age"
))
```

## Status Reporting

Check pipeline completion and volume availability:

```python
from ebgtrack.cohorts import load_cohort
from ebgtrack.cohorts.status import create_cohort_status_report

cohort = load_cohort("my_study.ebgt.cohort")

# Get complete status report
report = create_cohort_status_report(cohort)
# Or use the cohort method
report = cohort.get_status_report()
print(report.summary())

# Check specific step completion
has_srr = cohort.check_volume_availability("brain_srr")
# Returns: {'sub-001': True, 'sub-002': False, ...}

# Get subjects with/without volumes
processed = cohort.get_subjects_with_volume("segmentation")
need_processing = cohort.get_subjects_missing_volume("brain_srr")

# Filter by volume availability
cohort_with_seg = cohort.filter_by_volume_availability(
    "segmentation", 
    must_have=True
)
```

### Status Report Methods

```python
from ebgtrack.cohorts.status import create_cohort_status_report

report = create_cohort_status_report(cohort)

# Get availability matrix
matrix = report.get_volume_availability_matrix()
# Returns: {subject_id: {volume_name: is_available}}

# Get paths for specific volume
paths = report.get_volume_paths_for_subjects("segmentation")
# Returns: {subject_id: "/path/to/file.nii.gz" or None}

# Summary statistics
print(report.summary())
```

## Dataset Creation

Create flexible datasets from cohorts with modular exporters.

### Basic Usage

```python
from ebgtrack.cohorts.dataset import (
    FindingExporter, AgeExporter, FeaturesExporter, StepOutputExporter
)
from ebgtrack.structures import CorticalStructure, Hemisphere, MorphologicalFeature

# Create a dataset
df = cohort.to_dataset(
    include_findings=[
        FindingExporter("Ventriculomegaly", presence=True, severity=True, severity_missing="N/A")
    ],
    include_age=AgeExporter(units=["weeks", "days"]),  # Multi-unit decomposition
    include_features=FeaturesExporter(
        structures=[CorticalStructure.WHITE],
        hemispheres=[Hemisphere.LEFT, Hemisphere.RIGHT],
        features=[MorphologicalFeature.LGI],
        aggregation="mean"
    ),
    store_inplace="my_data",      # Access via cohort.my_data
    export_csv="output.csv",      # Export to CSV
    save_ebgt_dataset=True,       # Save for later reuse
    dataset_name="study_2024"
)

# Access stored dataset
print(cohort.my_data.head())
```

### Available Exporters

**FindingExporter**: Export clinical findings with configurable attributes
```python
FindingExporter(
    finding_identifier="Ventriculomegaly",
    presence=True,              # Binary presence column
    severity=True,              # Severity column
    severity_missing="N/A",     # Value when finding absent
    additional_attributes=["lateralization"]  # Custom attributes
)
```

**AgeExporter**: Export age in multiple units with intelligent decomposition
```python
# 140 days → months=4, days=20
AgeExporter(units=["months", "days"])
# 140 days → weeks=20, days=0
AgeExporter(units=["weeks", "days"])
```

**FeaturesExporter**: Export morphological features using enum-based selection
```python
FeaturesExporter(
    structures=[CorticalStructure.WHITE, SubcorticalStructure.CEREBELLUM],
    hemispheres=[Hemisphere.LEFT, Hemisphere.RIGHT],
    features=[MorphologicalFeature.LGI, MorphologicalFeature.THICKNESS],
    aggregation="mean"  # Options: mean, std, median, min, max
)
```

**StepOutputExporter**: Export pipeline step outputs
```python
StepOutputExporter(
    pipeline_step=NesvorStep,
    tidy=True,  # One row per file (recommended)
    max_files=1
)
```

### Dataset Persistence

```python
# Save and list datasets
df = cohort.to_dataset(
    include_findings=[...],
    save_ebgt_dataset=True,
    dataset_name="my_study"
)

# List all saved datasets
datasets = cohort.list_datasets()

# Load saved dataset
df = cohort.load_dataset("my_study", store_inplace="loaded_data")
```

### Integration with Filtering

```python
# Filter cohort then create dataset
filtered = cohort.where(
    has_finding("Ventriculomegaly") & ga_greater_than(25)
)
df = filtered.to_dataset(
    include_age=AgeExporter(units=["weeks"]),
    export_csv="vmeg_filtered.csv"
)
```



## Advanced Examples

### Multi-criteria Filtering

```python
# Complex research cohort
research_cohort = cohort.where(
    has_step("brain_segmentation") &
    ga_between(24, 32) &
    (has_finding("Dilation") | has_finding("Asymmetry")) &
    ~has_finding("Cyst")
)

# Quality control: subjects with complete pipeline
complete = cohort.where(
    has_step("brain_srr") &
    has_step("brain_extraction") &
    has_step("brain_segmentation")
)

# Incomplete processing
need_processing = cohort.where(
    has_step("brain_srr") & ~has_step("brain_segmentation")
)
```

### Iterative Filtering

```python
# Start with all subjects
working_cohort = cohort

# Apply filters iteratively
working_cohort = working_cohort.where(has_step("brain_srr"))
working_cohort = working_cohort.where(ga_greater_than(20))
working_cohort = working_cohort.where(matches_custom(
    lambda subject: subject.has_pathological_findings(),
    level=FilterLevel.SUBJECT,
    description="pathological subjects"
))

# Each step creates a new filtered cohort
print(f"Final cohort size: {working_cohort.num_subjects()}")
```

### Comparison Cohorts

```python
# Create comparison groups
pathological = cohort.where(
    matches_custom(lambda subject: subject.has_pathological_findings(),
    level=FilterLevel.SUBJECT) & has_step("segmentation")
)
neurotypical = cohort.where(
    matches_custom(lambda subject: not subject.has_pathological_findings(),
    level=FilterLevel.SUBJECT) & has_step("segmentation")
)

print(f"Pathological: {pathological.num_subjects()} subjects")
print(f"Neurotypical: {neurotypical.num_subjects()} subjects")
```

## API Reference

### Main Classes

- `Cohort`: Main cohort class
- `FilterCondition`: Base class for filter conditions
- `FilterExpression`: Combines conditions with logical operators
- `CohortStatusReport`: Status reporting for cohorts

### Factory Functions

- `has_step(step)`: Filter by pipeline step completion
- `has_finding(identifier, type, region)`: Filter by clinical findings
- `ga_greater_than(weeks)`: Filter by GA > threshold
- `ga_less_than(weeks)`: Filter by GA < threshold
- `ga_between(min, max)`: Filter by GA range
- `has_any_findings()`: Filter subjects with any findings
- `matches_custom(func, level, description)`: Custom filtering function

### Management Functions

- `create_cohort(name, subjects, **kwargs)`: Create new cohort
- `load_cohort(path)`: Load cohort from disk
- `list_cohorts(directory)`: List available cohorts
- `delete_cohort(name, directory)`: Delete cohort

### Dataset Functions

- `cohort.to_dataset(...)`: Create flexible dataset with various exporters
- `cohort.list_datasets()`: List saved datasets
- `cohort.load_dataset(name)`: Load saved dataset

## See Also

- `ebgtrack.core.statusreport`: Scan-level status checking
- `ebgtrack.core.pipeline`: Pipeline step definitions
- `ebgtrack.core.subject`: Subject management
