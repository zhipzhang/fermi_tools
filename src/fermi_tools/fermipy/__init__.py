"""Schema-validated FermiPy configuration wrapper with Pass 8 and pulsar-phase builders."""

from __future__ import annotations

from .config import (
    FERMIPY_CONFIG_SCHEMA_VERSION,
    FermipyConfig,
    PhaseSegment,
    PhaseWindow,
    find_galdiffuse_dir,
    load_fermipy_config,
    resolve_isodiff_file,
)
from .schema import (
    EVCLASS_BY_BIT,
    EVTYPE_BITS,
    EVTYPE_BY_BIT,
    IRF_CLASS_TO_EVCLASS,
    describe_option,
    expected_evclass_for_irfs,
    get_fermipy_schema,
    is_evtype_subset,
    parse_evtype,
    validate_physics,
    validate_schema_dict,
)

__all__ = [
    "EVCLASS_BY_BIT",
    "EVTYPE_BITS",
    "EVTYPE_BY_BIT",
    "FERMIPY_CONFIG_SCHEMA_VERSION",
    "IRF_CLASS_TO_EVCLASS",
    "FermipyConfig",
    "PhaseSegment",
    "PhaseWindow",
    "describe_option",
    "expected_evclass_for_irfs",
    "find_galdiffuse_dir",
    "get_fermipy_schema",
    "is_evtype_subset",
    "load_fermipy_config",
    "parse_evtype",
    "resolve_isodiff_file",
    "validate_physics",
    "validate_schema_dict",
]
