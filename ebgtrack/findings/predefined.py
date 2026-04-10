from .finding import (
    ClinicalFinding, Cyst, Hypoplasia, Agenesis, Dilation, MigrationDisorder, 
    InfectiousFinding, StructuralFinding
)
from .finding import mark, FindingMark
from .enums import Lateralization, Severity, BrainRegion

# --- CORPUS CALLOSUM ---
@mark(FindingMark.SPECIFIC)
class CCAgenesis(Agenesis):
    IDENTIFIER = "Corpus Callosum Agenesis"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CORPUS_CALLOSUM,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class CCHypoplasia(Hypoplasia):
    IDENTIFIER = "Corpus Callosum Hypoplasia"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CORPUS_CALLOSUM,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

# --- VENTRICLES & CYSTS ---
@mark(FindingMark.SPECIFIC)
class Ventriculomegaly(Dilation):
    IDENTIFIER = "Ventriculomegaly"
    def __init__(self, side: Lateralization = Lateralization.BILATERAL, **kwargs):
        super().__init__(
            region=BrainRegion.VENTRICLES,
            lateralization=side,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class ChoroidalCyst(Cyst):
    IDENTIFIER = "Choroidal Plexus Cyst"
    def __init__(self, side: Lateralization = Lateralization.BILATERAL, **kwargs):
        super().__init__(
            region=BrainRegion.VENTRICLES,
            lateralization=side,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class LateralVentricleCyst(Cyst):
    """Mapping for 'cyst of VL sn'"""
    IDENTIFIER = "Cyst of Lateral Ventricle"
    def __init__(self, side: Lateralization, **kwargs):
        super().__init__(
            region=BrainRegion.VENTRICLES,
            lateralization=side,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class ArachnoidCyst(Cyst):
    IDENTIFIER = "Arachnoid Cyst"
    def __init__(self, location_description: str, **kwargs):
        super().__init__(
            region=BrainRegion.EXTRA_AXIAL,
            description=location_description,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class BlakePouchCyst(Cyst):
    IDENTIFIER = "Blake's Pouch Cyst"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.POSTERIOR_FOSSA,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

# --- CEREBELLUM ---
@mark(FindingMark.SPECIFIC)
class CerebellumHypoplasia(Hypoplasia):
    IDENTIFIER = "Cerebellum Hypoplasia"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CEREBELLUM,
            lateralization=Lateralization.BILATERAL,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class MegacisternaMagna(Dilation):
    IDENTIFIER = "Megacisterna Magna"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.POSTERIOR_FOSSA,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class VermisHypoplasia(Hypoplasia):
    IDENTIFIER = "Cerebellar Vermis Hypoplasia"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CEREBELLUM,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class VermisAgenesis(Agenesis):
    IDENTIFIER = "Cerebellar Vermis Agenesis"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CEREBELLUM,
            lateralization=Lateralization.MIDLINE,
            **kwargs
        )

# --- WHITE MATTER ---

@mark(FindingMark.SPECIFIC)
class WhiteMatterAlteration(StructuralFinding):
    IDENTIFIER = "White Matter Alteration"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.WHOLE_BRAIN,
            **kwargs
        )

# --- CORTICAL / MIGRATION ---
@mark(FindingMark.SPECIFIC)
class CorticalDysplasia(MigrationDisorder):
    IDENTIFIER = "Cortical Dysplasia"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CORTEX,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class Schizencephaly(MigrationDisorder):
    IDENTIFIER = "Schizencephaly"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CORTEX,
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class GrayMatterHeterotopia(MigrationDisorder):
    IDENTIFIER = "Gray Matter Heterotopia"
    def __init__(self, **kwargs):
        super().__init__(
            region=BrainRegion.CORTEX,
            **kwargs
        )

# --- INFECTIOUS ---
@mark(FindingMark.SPECIFIC)
class CMVInfection(InfectiousFinding):
    IDENTIFIER = "Cytomegalovirus Infection"
    def __init__(self, **kwargs):
        super().__init__(
            pathogen="CMV",
            **kwargs
        )

@mark(FindingMark.SPECIFIC)
class ParvovirusInfection(InfectiousFinding):
    IDENTIFIER = "Parvovirus B19 Infection"
    def __init__(self, **kwargs):
        super().__init__(
            pathogen="Parvovirus B19",
            **kwargs
        )
        
def print_predefined_findings() -> list[ClinicalFinding]:
    """Returns a list of all predefined clinical finding classes."""
    for cls in [
        CCAgenesis ,
        CCHypoplasia ,
        Ventriculomegaly ,
        ChoroidalCyst ,
        LateralVentricleCyst ,
        ArachnoidCyst ,
        BlakePouchCyst ,
        CerebellumHypoplasia ,
        MegacisternaMagna ,
        VermisHypoplasia ,
        VermisAgenesis ,
        WhiteMatterAlteration ,
        CorticalDysplasia ,
        Schizencephaly ,
        GrayMatterHeterotopia ,
        CMVInfection ,
        ParvovirusInfection
    ] :
        cls.print_formatted_mro()