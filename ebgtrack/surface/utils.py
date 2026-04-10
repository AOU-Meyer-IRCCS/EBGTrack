import enum

class CoricalLobeEnum(enum.Enum):
    FRONTAL = 1
    PARIETAL = 2
    TEMPORAL = 3
    OCCIPITAL = 4
    LIMBIC = 5
    INSULA = 6

def get_cortical_lobes_identifiers():
    """Get identifiers for cortical lobes."""
    return [
        CoricalLobeEnum.FRONTAL,
        CoricalLobeEnum.PARIETAL,
        CoricalLobeEnum.TEMPORAL,
        CoricalLobeEnum.OCCIPITAL,
        CoricalLobeEnum.LIMBIC,
        CoricalLobeEnum.INSULA
    ]