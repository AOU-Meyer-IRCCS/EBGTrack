# Findings Module

The `findings` module defines a structured way to represent clinical findings and anomalies associated with a subject.

## Key Components

### `ClinicalFinding` (`finding.py`)
The base class for all findings. It includes:
-   `description`: Textual description.
-   `first_detected`: The scan where the finding was first observed.
-   `pathological`: Boolean flag indicating if the finding is pathological.

### Specific Findings
The module defines specialized dataclasses for various types of findings:

#### Structural Findings
Base class: `StructuralFinding`
- `Cyst`: Fluid-filled sacs (e.g., `ArachnoidCyst`, `ChoroidalCyst`, `LateralVentricleCyst`)
- `Hypoplasia`: Underdevelopment of tissue (e.g., `CCHypoplasia`, `CerebellarHypoplasia`)
- `Agenesis`: Complete absence of tissue (e.g., `CCAgensis`, `VermianAgenesis`)
- `Dilation`: Enlargement (e.g., `Ventriculomegaly`)
- `MigrationDisorder`: Abnormal neuronal migration (e.g., `Lissencephaly`, `Polymicrogyria`)

#### Infectious Findings
Base class: `InfectiousFinding`
- `Infection`: General infection (e.g., `CMV`, `Zika`, `Toxoplasmosis`)
- `Hematoma`: Blood collections

#### Predefined Findings (`predefined.py`)
The module provides predefined finding classes for common conditions:
- Corpus callosum abnormalities: `CCAgensis`, `CCHypoplasia`
- Ventricular system: `Ventriculomegaly`, `ChoroidalCyst`, `LateralVentricleCyst`
- Cerebellar abnormalities: `CerebellarHypoplasia`, `VermianAgenesis`
- Cortical abnormalities: `Lissencephaly`, `Polymicrogyria`
- Other conditions: `ArachnoidCyst`, `Schizencephaly`

## Enums (`enums.py`)
Defines standard enumerations for:
- `Lateralization` (Left, Right, Bilateral, Midline, Diffuse, Unknown)
- `Severity` (Mild, Moderate, Severe, Unknown)
- `BrainRegion` (Corpus Callosum, Cerebellum, Posterior Fossa, Ventricles, Cortex, Extra-Axial, Whole Brain)

## Usage

### Adding Findings to Subjects
```python
from ebgtrack import Subject
from ebgtrack.findings import Ventriculomegaly, CCAgenesis
from ebgtrack.findings.finding import Dilation
from ebgtrack.findings.enums import Lateralization, Severity

# Create subject
subject = Subject("sub-001")

# Add findings
vm_finding = Ventriculomegaly(
    side=Lateralization.LEFT,
    severity=Severity.SEVERE,
    description="Dilated left lateral ventricle"
)
subject.add_finding(vm_finding)

cc_finding = CCAgenesis()
subject.add_finding(cc_finding)
```

### Accessing Findings
```python
# Get all findings
all_findings = subject.get_findings()

# Get only pathological findings
pathological_findings = subject.get_findings(pathological_only=True)

# Get findings by category/type
dilation_findings = subject.get_findings(finding_category=Dilation)
```

## Module Structure
- `finding.py`: Base classes for all finding types
- `enums.py`: Enumerations for lateralization, severity, and brain regions
- `predefined.py`: Predefined finding classes for common conditions
