"""FermiPy schema introspection (via ``GTAnalysis.defaults``) and Pass 8 validation."""

from __future__ import annotations

import copy
import functools
import math
import re
from collections.abc import Mapping
from typing import Any

from fermipy.gtanalysis import GTAnalysis, GTBinnedAnalysis

from ..prep.loader import PreparedSelection

# Pass 8 event class bitmasks (NASA FSSC Pass 8 documentation)
EVCLASS_BY_BIT: dict[int, str] = {
    4: "TRANSIENT015S",
    8: "TRANSIENT020E",
    16: "TRANSIENT020",
    32: "TRANSIENT010E",
    64: "TRANSIENT010",
    128: "SOURCE",
    256: "CLEAN",
    512: "ULTRACLEAN",
    1024: "ULTRACLEANVETO",
    2048: "SOURCEVETO",
    65536: "GALPROP",
    131072: "LLE",
}
IRF_CLASS_TO_EVCLASS: dict[str, int] = {name: bit for bit, name in EVCLASS_BY_BIT.items()}

# Pass 8 event type bitmasks
EVTYPE_BITS: dict[str, int] = {
    "FRONT": 1,
    "BACK": 2,
    "FRONT+BACK": 3,
    "PSF0": 4,
    "PSF1": 8,
    "PSF2": 16,
    "PSF3": 32,
    "EDISP0": 64,
    "EDISP1": 128,
    "EDISP2": 256,
    "EDISP3": 512,
}
EVTYPE_BY_BIT: dict[int, str] = {bit: name for name, bit in EVTYPE_BITS.items()}
ALL_VALID_EVTYPE_MASK = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512
FULL_EVENT_SET_MASKS = frozenset({3, 4 | 8 | 16 | 32, 64 | 128 | 256 | 512})

_IRF_CLASS_RE = re.compile(r"^P8R[23]_([A-Z0-9]+)_V\d+[A-Z0-9_]*$")


def parse_evtype(spec: str | int) -> tuple[int, str]:
    """Parse an event type name (e.g. ``'PSF1'``, ``'FRONT'``) or bitmask to ``(mask, label)``."""
    if isinstance(spec, bool):
        raise ValueError(f"Invalid evtype specification: {spec!r}.")
    if isinstance(spec, int):
        if spec <= 0 or (spec & ~ALL_VALID_EVTYPE_MASK) != 0:
            raise ValueError(
                f"Invalid Pass 8 evtype bitmask {spec!r} "
                f"(valid bits: 1..512, combined mask <= {ALL_VALID_EVTYPE_MASK})."
            )
        label = EVTYPE_BY_BIT.get(spec, f"evtype{spec}")
        return spec, label
    if isinstance(spec, str):
        key = spec.strip().upper().replace(" ", "")
        if key in EVTYPE_BITS:
            return EVTYPE_BITS[key], key
        if key.isdigit():
            return parse_evtype(int(key))
        raise ValueError(
            f"Unknown Pass 8 evtype {spec!r}. Supported names: {', '.join(EVTYPE_BITS)}."
        )
    raise ValueError(f"Invalid evtype specification: {spec!r}.")


def expected_evclass_for_irfs(irfs: str) -> int | None:
    """Return the Pass 8 ``evclass`` bitmask corresponding to an IRF string, or ``None``."""
    if not isinstance(irfs, str):
        return None
    token = irfs.strip().upper()
    if token == "CALDB":
        return None
    match = _IRF_CLASS_RE.match(token)
    if not match:
        return None
    return IRF_CLASS_TO_EVCLASS.get(match.group(1))


def is_evtype_subset(child: int, parent: int) -> bool:
    """Return ``True`` if Pass 8 event type ``child`` is a subset of ``parent``."""
    if child <= 0 or parent <= 0:
        return False
    if parent in FULL_EVENT_SET_MASKS:
        return (child & ~ALL_VALID_EVTYPE_MASK) == 0
    return (child & parent) == child


def angular_separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle angular separation in degrees between two ICRS positions."""
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sin_d = math.sin((d2 - d1) / 2.0)
    sin_r = math.sin((r2 - r1) / 2.0)
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


@functools.lru_cache(maxsize=1)
def get_fermipy_schema() -> dict[str, dict[str, tuple[Any, str, Any]]]:
    """Return merged section schema from ``GTAnalysis.defaults`` & ``GTBinnedAnalysis.defaults``."""
    schema: dict[str, dict[str, tuple[Any, str, Any]]] = {}
    for defaults in (GTBinnedAnalysis.defaults, GTAnalysis.defaults):
        for section, body in defaults.items():
            if section == "components":
                continue
            if isinstance(body, Mapping):
                sec_map = schema.setdefault(section, {})
                for key, spec in body.items():
                    if isinstance(spec, tuple) and len(spec) >= 3:
                        sec_map[key] = (spec[0], str(spec[1]), spec[2])
    return schema


def describe_option(dotted_key: str) -> str:
    """Return a human-readable description of a FermiPy section or ``section.key`` option."""
    schema = get_fermipy_schema()
    cleaned = dotted_key.strip()
    if not cleaned:
        sections = ", ".join(sorted(schema))
        return f"Available FermiPy sections ({len(schema)}): {sections}"

    if "." not in cleaned:
        if cleaned == "components":
            return (
                "components (list of dict): List of per-component section override dicts for "
                "joint-likelihood analyses (e.g. PSF0-3, FRONT/BACK, or pulsar phase bins)."
            )
        if cleaned not in schema:
            raise KeyError(
                f"Unknown FermiPy section {cleaned!r}. Available: {', '.join(sorted(schema))}."
            )
        lines = [f"[{cleaned}] ({len(schema[cleaned])} options):"]
        for key, (default, doc, typ) in schema[cleaned].items():
            tname = getattr(typ, "__name__", str(typ))
            short_doc = " ".join(doc.split())
            suffix = f" — {short_doc}" if short_doc else ""
            lines.append(f"  {key} ({tname}, default={default!r}){suffix}")
        return "\n".join(lines)

    section, key = cleaned.split(".", 1)
    if section not in schema:
        raise KeyError(
            f"Unknown FermiPy section {section!r}. Available: {', '.join(sorted(schema))}."
        )
    if key not in schema[section]:
        raise KeyError(
            f"Unknown option {key!r} in section [{section}]. "
            f"Available: {', '.join(sorted(schema[section]))}."
        )
    default, doc, typ = schema[section][key]
    tname = getattr(typ, "__name__", str(typ))
    clean_doc = " ".join(doc.split()) or "(no upstream docstring in fermipy)"
    return f"{section}.{key}\n  type:    {tname}\n  default: {default!r}\n  help:    {clean_doc}"


def _check_value_type(value: Any, expected_type: Any, *, dotted_key: str, context: str) -> None:
    if value is None:
        return
    if expected_type is None:
        return

    # FermiPy accepts float or int interchangeably for numeric fields (incl. selection.tmin/tmax)
    if expected_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected float, got {value!r}."
            )
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite number for {dotted_key} in {context}: {value!r}.")
        return

    if expected_type is int:
        # FermiPy's GTAnalysis.defaults types tmin/tmax as int, while MET values are often floats
        if dotted_key in {"selection.tmin", "selection.tmax"}:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Invalid type for {dotted_key} in {context}: expected number, got {value!r}."
                )
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite number for {dotted_key} in {context}: {value!r}.")
            return
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected int, got {value!r}."
            )
        return

    if expected_type is bool:
        if not isinstance(value, bool):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected bool, got {value!r}."
            )
        return

    if expected_type is str:
        # FermiPy accepts str or list[str] for data.evfile
        if dotted_key == "data.evfile" and isinstance(value, list):
            if not all(isinstance(item, str) for item in value):
                raise ValueError(
                    f"Invalid list elements for {dotted_key} in {context}: expected list[str]."
                )
            return
        if not isinstance(value, str):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected str, got {value!r}."
            )
        return

    if expected_type is list:
        # FermiPy allows either str or list[str] for model.galdiff / model.isodiff / model.catalogs
        if dotted_key in {"model.galdiff", "model.isodiff", "model.catalogs"} and isinstance(
            value, str
        ):
            return
        if not isinstance(value, list):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected list, got {value!r}."
            )
        return

    if expected_type is dict:
        if not isinstance(value, Mapping):
            raise ValueError(
                f"Invalid type for {dotted_key} in {context}: expected dict/table, got {value!r}."
            )
        return


def validate_schema_dict(
    config: Mapping[str, Any],
    *,
    context: str = "root",
    allow_components: bool = True,
) -> None:
    """Strictly validate sections, keys, value types, and nested ``components`` against FermiPy."""
    schema = get_fermipy_schema()

    for section, body in config.items():
        if section == "components":
            if not allow_components:
                raise ValueError(f"Nested 'components' is not allowed inside {context}.")
            if body is None:
                continue
            if not isinstance(body, list):
                raise ValueError(
                    f"FermiPy requires 'components' to be a list, got {type(body).__name__}."
                )
            for idx, comp in enumerate(body):
                if not isinstance(comp, Mapping):
                    raise ValueError(
                        f"components[{idx}] must be a mapping/dict, got {type(comp).__name__}."
                    )
                validate_schema_dict(
                    comp, context=f"components[{idx}]", allow_components=False
                )
            continue

        if section not in schema:
            raise ValueError(
                f"Unknown FermiPy section {section!r} in {context}. "
                f"Valid sections: {', '.join(sorted(schema))}."
            )
        if body is None:
            continue
        if not isinstance(body, Mapping):
            raise ValueError(
                f"Section [{section}] in {context} must be a mapping, got {type(body).__name__}."
            )

        allowed = schema[section]
        for key, value in body.items():
            if key not in allowed:
                raise ValueError(
                    f"Unknown option {key!r} in [{section}] ({context}). "
                    f"Run 'fermi-tools fermipy describe {section}' to list valid options."
                )
            _, _, expected_type = allowed[key]
            _check_value_type(
                value, expected_type, dotted_key=f"{section}.{key}", context=context
            )


def deep_merge_sections(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a merged copy of FermiPy section dicts without mutating inputs."""
    merged = copy.deepcopy(dict(base))
    merged.pop("components", None)
    for sec, body in override.items():
        if sec == "components" or body is None:
            continue
        if isinstance(body, Mapping) and isinstance(merged.get(sec), Mapping):
            sec_copy = dict(merged[sec])
            for k, v in body.items():
                if v is not None:
                    sec_copy[k] = copy.deepcopy(v)
            merged[sec] = sec_copy
        else:
            merged[sec] = copy.deepcopy(body)
    return merged


def _validate_single_component_physics(
    eff: Mapping[str, Any],
    *,
    label: str,
    prep_selection: PreparedSelection | None,
    ltcube_zmax_deg: float | None,
    strict_expscale: bool,
    warnings: list[str],
) -> None:
    sel = eff.get("selection") or {}
    binning = eff.get("binning") or {}
    model = eff.get("model") or {}
    gtlike = eff.get("gtlike") or {}
    data = eff.get("data") or {}

    # 1. Energy bounds
    emin = sel.get("emin")
    emax = sel.get("emax")
    logemin = sel.get("logemin")
    logemax = sel.get("logemax")
    if emin is not None and logemin is not None:
        raise ValueError(f"[{label}] Cannot specify both selection.emin and selection.logemin.")
    if emax is not None and logemax is not None:
        raise ValueError(f"[{label}] Cannot specify both selection.emax and selection.logemax.")
    if emin is not None and float(emin) <= 0.0:
        raise ValueError(f"[{label}] selection.emin must be > 0, got {emin!r}.")
    if emin is not None and emax is not None and float(emin) >= float(emax):
        raise ValueError(
            f"[{label}] selection.emin ({emin}) must be < selection.emax ({emax})."
        )
    if logemin is not None and logemax is not None and float(logemin) >= float(logemax):
        raise ValueError(
            f"[{label}] selection.logemin ({logemin}) must be < selection.logemax ({logemax})."
        )

    # 2. Time bounds
    tmin = sel.get("tmin")
    tmax = sel.get("tmax")
    if tmin is not None and float(tmin) < 0.0:
        raise ValueError(f"[{label}] selection.tmin must be >= 0 MET, got {tmin!r}.")
    if tmax is not None and float(tmax) < 0.0:
        raise ValueError(f"[{label}] selection.tmax must be >= 0 MET, got {tmax!r}.")
    if tmin is not None and tmax is not None and float(tmin) >= float(tmax):
        raise ValueError(
            f"[{label}] selection.tmin ({tmin}) must be < selection.tmax ({tmax})."
        )

    # 3. Zenith cut
    zmax = sel.get("zmax")
    if zmax is not None and not (0.0 < float(zmax) <= 180.0):
        raise ValueError(f"[{label}] selection.zmax must be in (0, 180], got {zmax!r}.")

    # 4. Coordinates
    has_eq = sel.get("ra") is not None or sel.get("dec") is not None
    has_gal = sel.get("glon") is not None or sel.get("glat") is not None
    has_target = sel.get("target") is not None
    coord_modes = sum((has_eq, has_gal, has_target))
    if coord_modes > 1:
        raise ValueError(
            f"[{label}] Coordinates must choose only one of (ra, dec), (glon, glat), or target."
        )
    if has_eq:
        if sel.get("ra") is None or sel.get("dec") is None:
            raise ValueError(f"[{label}] Both selection.ra and selection.dec must be specified.")
        ra, dec = float(sel["ra"]), float(sel["dec"])
        if not (0.0 <= ra <= 360.0) or not (-90.0 <= dec <= 90.0):
            raise ValueError(f"[{label}] Out-of-range (ra, dec)=({ra}, {dec}).")
    if has_gal:
        if sel.get("glon") is None or sel.get("glat") is None:
            raise ValueError(
                f"[{label}] Both selection.glon and selection.glat must be specified."
            )
        glat = float(sel["glat"])
        if not (-90.0 <= glat <= 90.0):
            raise ValueError(f"[{label}] Out-of-range selection.glat={glat}.")

    # 5. Binning & ROI geometry
    roiwidth = binning.get("roiwidth")
    binsz = binning.get("binsz")
    if roiwidth is not None and float(roiwidth) <= 0.0:
        raise ValueError(f"[{label}] binning.roiwidth must be > 0, got {roiwidth!r}.")
    if binsz is not None and float(binsz) <= 0.0:
        raise ValueError(f"[{label}] binning.binsz must be > 0, got {binsz!r}.")
    if roiwidth is not None and binsz is not None and float(binsz) >= float(roiwidth):
        raise ValueError(
            f"[{label}] binning.binsz ({binsz}) must be < binning.roiwidth ({roiwidth})."
        )
    src_roiwidth = model.get("src_roiwidth")
    if roiwidth is not None and src_roiwidth is not None and float(src_roiwidth) < float(roiwidth):
        raise ValueError(
            f"[{label}] model.src_roiwidth ({src_roiwidth}) must be >= "
            f"binning.roiwidth ({roiwidth})."
        )

    # 6. Event class / type & IRF consistency
    evclass = sel.get("evclass")
    irfs = gtlike.get("irfs")
    if evclass is not None and irfs is not None:
        expected = expected_evclass_for_irfs(str(irfs))
        if expected is not None and int(evclass) != expected:
            raise ValueError(
                f"[{label}] selection.evclass ({evclass}) does not match gtlike.irfs ({irfs!r}, "
                f"expected evclass={expected})."
            )
    evtype = sel.get("evtype")
    if evtype is not None:
        parse_evtype(int(evtype))

    # 7. Phase & exposure scale checks
    pmin = sel.get("phasemin")
    pmax = sel.get("phasemax")
    if (pmin is None) != (pmax is None):
        raise ValueError(
            f"[{label}] Both selection.phasemin and selection.phasemax must be set together."
        )
    expscale = gtlike.get("expscale")
    if expscale is not None and float(expscale) <= 0.0:
        raise ValueError(
            f"[{label}] gtlike.expscale must be > 0 (use gtlike.src_expscale for zeroed "
            f"sources), got {expscale!r}."
        )
    src_expscale = gtlike.get("src_expscale")
    if src_expscale is not None:
        for sname, sval in src_expscale.items():
            if isinstance(sval, bool) or not isinstance(sval, (int, float)):
                raise ValueError(
                    f"[{label}] gtlike.src_expscale[{sname!r}] must be a number, got {sval!r}."
                )
            if not math.isfinite(float(sval)) or float(sval) < 0.0:
                raise ValueError(
                    f"[{label}] gtlike.src_expscale[{sname!r}] must be finite and >= 0, "
                    f"got {sval!r}."
                )

    if pmin is not None and pmax is not None:
        lo, hi = float(pmin), float(pmax)
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(
                f"[{label}] selection phase bounds require 0 <= phasemin < phasemax <= 1, "
                f"got [{lo}, {hi}]."
            )
        width = hi - lo
        if width < 1.0 - 1e-9:
            if expscale is None:
                msg = (
                    f"[{label}] Phase cut [{lo:g}, {hi:g}] (width={width:g}) has no "
                    "gtlike.expscale set."
                )
                if strict_expscale:
                    raise ValueError(msg)
                warnings.append(msg)
            elif abs(float(expscale) - width) > 1e-6:
                msg = (
                    f"[{label}] gtlike.expscale ({expscale:g}) differs from phase width "
                    f"{width:g} for [{lo:g}, {hi:g}]."
                )
                if strict_expscale:
                    raise ValueError(msg)
                warnings.append(msg)

    # 8. Stage 1 (PreparedSelection) subset & consistency guardrails
    if prep_selection is not None:
        if evclass is not None and int(evclass) != prep_selection.evclass:
            raise ValueError(
                f"[{label}] selection.evclass ({evclass}) mismatches Stage 1 prep evclass "
                f"({prep_selection.evclass})."
            )
        sel_filter = sel.get("filter")
        if sel_filter is not None and str(sel_filter) != prep_selection.gtmktime_filter:
            raise ValueError(
                f"[{label}] selection.filter ({sel_filter!r}) mismatches Stage 1 prep "
                f"gtmktime_filter ({prep_selection.gtmktime_filter!r})."
            )
        sel_roicut = sel.get("roicut")
        if sel_roicut is not None:
            expected_rc = "yes" if prep_selection.roicut else "no"
            if str(sel_roicut).strip().lower() != expected_rc:
                raise ValueError(
                    f"[{label}] selection.roicut ({sel_roicut!r}) mismatches Stage 1 prep "
                    f"roicut ({expected_rc!r})."
                )
        if emin is not None and float(emin) < prep_selection.emin_mev - 1e-6:
            raise ValueError(
                f"[{label}] selection.emin ({emin} MeV) is below Stage 1 prep emin_mev "
                f"({prep_selection.emin_mev} MeV)."
            )
        if emax is not None and float(emax) > prep_selection.emax_mev + 1e-6:
            raise ValueError(
                f"[{label}] selection.emax ({emax} MeV) exceeds Stage 1 prep emax_mev "
                f"({prep_selection.emax_mev} MeV)."
            )
        if tmin is not None and float(tmin) < prep_selection.tmin_met - 1e-3:
            raise ValueError(
                f"[{label}] selection.tmin ({tmin}) precedes Stage 1 prep tmin_met "
                f"({prep_selection.tmin_met})."
            )
        if tmax is not None and float(tmax) > prep_selection.tmax_met + 1e-3:
            raise ValueError(
                f"[{label}] selection.tmax ({tmax}) exceeds Stage 1 prep tmax_met "
                f"({prep_selection.tmax_met})."
            )
        if (
            data.get("ltcube") is not None
            and tmin is not None
            and tmax is not None
            and (
                abs(float(tmin) - prep_selection.tmin_met) > 1.0
                or abs(float(tmax) - prep_selection.tmax_met) > 1.0
            )
        ):
            warnings.append(
                f"[{label}] Narrowed time window [{tmin}, {tmax}] reuses full-window Stage 1 "
                "ltcube; exposure may not match the sub-window unless a matching ltcube is used."
            )
        if zmax is not None:
            if float(zmax) > prep_selection.zmax_deg + 1e-6:
                raise ValueError(
                    f"[{label}] selection.zmax ({zmax} deg) exceeds Stage 1 prep zmax_deg "
                    f"({prep_selection.zmax_deg} deg)."
                )
            if (
                data.get("ltcube") is not None
                and ltcube_zmax_deg is not None
                and abs(float(zmax) - ltcube_zmax_deg) > 1e-6
            ):
                warnings.append(
                    f"[{label}] selection.zmax ({zmax:g} deg) differs from Stage 1 ltcube "
                    f"zmax ({ltcube_zmax_deg:g} deg); reusing that ltcube can bias exposure."
                )
        if evtype is not None and not is_evtype_subset(int(evtype), prep_selection.evtype):
            raise ValueError(
                f"[{label}] selection.evtype ({evtype}) is not a subset of Stage 1 prep "
                f"evtype ({prep_selection.evtype})."
            )
        if has_eq and roiwidth is not None:
            offset = angular_separation_deg(
                float(sel["ra"]),
                float(sel["dec"]),
                prep_selection.ra_deg,
                prep_selection.dec_deg,
            )
            half_diag = (math.sqrt(2.0) / 2.0) * float(roiwidth)
            if offset + half_diag > prep_selection.extract_radius_deg + 1e-6:
                raise ValueError(
                    f"[{label}] ROI half-diagonal ({half_diag:.2f} deg) + center offset "
                    f"({offset:.2f} deg) = {offset + half_diag:.2f} deg exceeds Stage 1 "
                    f"extract_radius_deg ({prep_selection.extract_radius_deg:.2f} deg)."
                )


def validate_physics(
    config: Mapping[str, Any],
    *,
    component_labels: tuple[str, ...] = (),
    prep_selection: PreparedSelection | None = None,
    ltcube_zmax_deg: float | None = None,
    strict_expscale: bool = False,
) -> list[str]:
    """Validate physical constraints across the base config or all expanded components."""
    warnings: list[str] = []
    components = config.get("components")
    if isinstance(components, list) and components:
        effective_list = [
            (
                component_labels[idx] if idx < len(component_labels) else f"component_{idx:02d}",
                deep_merge_sections(config, comp),
            )
            for idx, comp in enumerate(components)
        ]
    else:
        effective_list = [("root", dict(config))]

    # Per-component validation + phase overlap check grouped by evtype
    phase_by_evtype: dict[int | None, list[tuple[float, float, str]]] = {}
    for label, eff in effective_list:
        _validate_single_component_physics(
            eff,
            label=label,
            prep_selection=prep_selection,
            ltcube_zmax_deg=ltcube_zmax_deg,
            strict_expscale=strict_expscale,
            warnings=warnings,
        )
        sel = eff.get("selection") or {}
        if sel.get("phasemin") is not None and sel.get("phasemax") is not None:
            evtype = int(sel["evtype"]) if sel.get("evtype") is not None else None
            phase_by_evtype.setdefault(evtype, []).append(
                (float(sel["phasemin"]), float(sel["phasemax"]), label)
            )

    for evtype, intervals in phase_by_evtype.items():
        ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
        for (lo1, hi1, lbl1), (lo2, hi2, lbl2) in zip(ordered, ordered[1:], strict=False):
            if lo2 < hi1 - 1e-9:
                raise ValueError(
                    f"Overlapping phase intervals for evtype={evtype}: "
                    f"{lbl1} [{lo1:g}, {hi1:g}] overlaps {lbl2} [{lo2:g}, {hi2:g}]."
                )

    return warnings
