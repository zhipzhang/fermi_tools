"""Schema-driven FermiPy configuration wrapper with ``[prep]``, ``[psf]``, and ``[phase]`` sugar."""

from __future__ import annotations

import copy
import math
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomlkit
import yaml

from ..catalog import resolve_catalog_path
from ..catalog.lookup import resolve_extended_template_dirs
from ..prep import PreparedSelection, PreparedTarget, load_prepared_target
from ..time import parse_time_spec
from .schema import (
    deep_merge_sections,
    describe_option,
    get_fermipy_schema,
    parse_evtype,
    validate_physics,
    validate_schema_dict,
)

FERMIPY_CONFIG_SCHEMA_VERSION = 1

_FERMI_TOOLS_KEYS = frozenset({"link_inputs", "resolve_catalogs", "auto_extdir"})
_PREP_KEYS = frozenset(
    {
        "output_dir",
        "target",
        "data_dirs",
        "scfile",
        "ltcube",
        "require_ltcube",
        "inherit_selection",
        "verify_size",
    }
)
_PSF_KEYS = frozenset(
    {
        "types",
        "zmax",
        "emin",
        "emax",
        "edisp_bins",
        "isodiff",
        "isodiff_dir",
        "isodiff_pattern",
        "overrides",
    }
)
_PHASE_KEYS = frozenset(
    {
        "windows",
        "labels",
        "auto_expscale",
        "zero_sources",
        "src_expscale",
        "split_src_expscale",
    }
)
_PHASE_WINDOW_TABLE_KEYS = frozenset(
    {"range", "label", "expscale", "zero_sources", "src_expscale"}
)

_NON_PHYSICS_SECTIONS = frozenset({"fileio", "logging", "plotting"})
_NON_PHYSICS_DATA_KEYS = frozenset({"cacheft1"})


def _clean_float(value: float) -> float:
    return round(float(value), 12)


def _resolve_rel_path(raw: str | Path, base_dir: Path | None) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute() and base_dir is not None:
        return (base_dir / p).resolve()
    return p.resolve()


def _check_unknown_keys(raw: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown key {unknown[0]!r} in {context}.")


def _normalize_src_expscale_inputs(
    src_expscale: Mapping[str, Any] | None,
    zero_sources: Sequence[str] | None,
    *,
    context: str,
) -> dict[str, float]:
    merged: dict[str, float] = {}
    if src_expscale is not None:
        if not isinstance(src_expscale, Mapping):
            raise ValueError(f"{context}.src_expscale must be a mapping of source_name -> number.")
        for name, val in src_expscale.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{context}.src_expscale keys must be non-empty source names.")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"{context}.src_expscale[{name!r}] must be a number, got {val!r}."
                )
            num = float(val)
            if not math.isfinite(num) or num < 0.0:
                raise ValueError(
                    f"{context}.src_expscale[{name!r}] must be finite and >= 0, got {val!r}."
                )
            merged[name.strip()] = _clean_float(num)

    if zero_sources is not None:
        if isinstance(zero_sources, str) or not isinstance(zero_sources, Sequence):
            raise ValueError(f"{context}.zero_sources must be a list of source names.")
        for item in zero_sources:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"{context}.zero_sources entries must be non-empty strings.")
            sname = item.strip()
            if sname in merged and merged[sname] != 0.0:
                raise ValueError(
                    f"Conflicting {context} settings for {sname!r}: listed in zero_sources "
                    f"but src_expscale[{sname!r}]={merged[sname]}."
                )
            merged[sname] = 0.0

    return merged


@dataclass(frozen=True)
class PhaseSegment:
    """One non-wrapping pulsar phase segment ``0 <= phasemin < phasemax <= 1``."""

    phasemin: float
    phasemax: float
    label: str
    expscale: float | None = None
    src_expscale: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PhaseWindow:
    """Pulsar phase window supporting wrap-around intervals (e.g. ``0.85 -> 0.15``).

    For off-pulse analyses, pass ``zero_sources=("4FGL J...",)`` or
    ``src_expscale={"4FGL J...": 0.0}`` so steady sources inherit the phase width
    ``gtlike.expscale`` while the pulsed source's exposure is set to ``0.0``.
    """

    start: float
    stop: float
    label: str | None = None
    expscale: float | None = None
    src_expscale: dict[str, float] = field(default_factory=dict)
    zero_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.stop, bool)
            or not math.isfinite(float(self.start))
            or not math.isfinite(float(self.stop))
        ):
            raise ValueError(
                f"PhaseWindow bounds must be finite numbers: ({self.start}, {self.stop})"
            )
        s, e = float(self.start), float(self.stop)
        if not (0.0 <= s <= 1.0) or not (0.0 <= e <= 1.0):
            raise ValueError(f"PhaseWindow bounds must lie in [0, 1], got [{s}, {e}].")
        if abs(s - e) <= 1e-12:
            raise ValueError(f"PhaseWindow cannot have zero width: [{s}, {e}].")
        if self.expscale is not None and (
            isinstance(self.expscale, bool)
            or not math.isfinite(float(self.expscale))
            or float(self.expscale) <= 0.0
        ):
            raise ValueError(f"PhaseWindow expscale must be > 0, got {self.expscale!r}.")

    def expand(
        self,
        *,
        default_label: str,
        auto_expscale: bool = True,
        default_src_expscale: Mapping[str, float] | None = None,
        split_src_expscale: bool = True,
    ) -> list[PhaseSegment]:
        """Expand into 1 (standard) or 2 (cross-zero) FermiPy-compatible phase segments."""
        label = (self.label or default_label).strip()
        local_src = _normalize_src_expscale_inputs(
            self.src_expscale, self.zero_sources, context=f"phase[{label}]"
        )
        merged_src = dict(default_src_expscale or {})
        merged_src.update(local_src)

        s, e = _clean_float(self.start), _clean_float(self.stop)
        if s < e:
            width = _clean_float(e - s)
            exp = (
                _clean_float(self.expscale)
                if self.expscale is not None
                else (width if auto_expscale else None)
            )
            return [
                PhaseSegment(
                    phasemin=s,
                    phasemax=e,
                    label=label,
                    expscale=exp,
                    src_expscale=merged_src,
                )
            ]

        # Wrap-around window: [s, 1.0] and [0.0, e]
        raw_parts: list[tuple[float, float, str]] = []
        if s < 1.0 - 1e-12:
            raw_parts.append((s, 1.0, f"{label}_a"))
        if e > 1e-12:
            raw_parts.append((0.0, e, f"{label}_b"))

        total_w = sum(hi - lo for lo, hi, _ in raw_parts)
        segments: list[PhaseSegment] = []
        for lo, hi, seg_label in raw_parts:
            w_k = _clean_float(hi - lo)
            frac = w_k / total_w
            if self.expscale is not None:
                exp = _clean_float(self.expscale * frac)
            elif auto_expscale:
                exp = w_k
            else:
                exp = None

            seg_src: dict[str, float] = {}
            for sname, sval in merged_src.items():
                if sval == 0.0 or not split_src_expscale:
                    seg_src[sname] = _clean_float(sval)
                else:
                    seg_src[sname] = _clean_float(sval * frac)

            segments.append(
                PhaseSegment(
                    phasemin=_clean_float(lo),
                    phasemax=_clean_float(hi),
                    label=seg_label,
                    expscale=exp,
                    src_expscale=seg_src,
                )
            )
        return segments


def find_galdiffuse_dir() -> Path:
    """Locate the Fermitools ``galdiffuse`` reference directory from the active environment."""
    candidates: list[Path] = []
    fermi_dir = os.environ.get("FERMI_DIR")
    if fermi_dir:
        candidates.append(Path(fermi_dir) / "refdata" / "fermi" / "galdiffuse")
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(
            Path(conda_prefix) / "share" / "fermitools" / "refdata" / "fermi" / "galdiffuse"
        )
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates) or "<FERMI_DIR and CONDA_PREFIX unset>"
    raise FileNotFoundError(
        f"Could not locate Fermitools galdiffuse directory (checked: {searched}). "
        "Pass an explicit isodiff_dir path or activate the fermi conda environment."
    )


def resolve_isodiff_file(
    irfs: str,
    evtype_name: str,
    *,
    isodiff_dir: str | Path = "auto",
    isodiff_pattern: str | None = None,
) -> str:
    """Resolve the isotropic diffuse template path for ``(irfs, evtype_name)``."""
    irf_clean = irfs.strip()
    type_clean = evtype_name.strip().upper()
    if isodiff_pattern is not None:
        formatted = isodiff_pattern.format(irfs=irf_clean, type=type_clean)
        if str(isodiff_dir) == "auto":
            base = find_galdiffuse_dir()
            cand = (base / formatted).resolve()
            if cand.is_file():
                return str(cand)
            return formatted
        cand = (Path(isodiff_dir).expanduser().resolve() / formatted).resolve()
        return str(cand)

    base = (
        find_galdiffuse_dir()
        if str(isodiff_dir) == "auto"
        else Path(isodiff_dir).expanduser().resolve()
    )
    if not base.is_dir():
        raise FileNotFoundError(f"Configured isodiff_dir does not exist: {base}")

    for name in (
        f"iso_{irf_clean}_{type_clean}_v1.txt",
        f"iso_{irf_clean}_{type_clean}_v06.txt",
    ):
        cand = base / name
        if cand.is_file():
            return str(cand.resolve())

    matches = sorted(base.glob(f"iso_{irf_clean}_{type_clean}_v*.txt"))
    if matches:
        return str(matches[-1].resolve())

    raise FileNotFoundError(
        f"No isotropic diffuse template matching iso_{irf_clean}_{type_clean}_v*.txt "
        f"found in {base}."
    )


def _strip_nones(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if v is None:
                continue
            cleaned[k] = _strip_nones(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_nones(item) for item in obj]
    return copy.deepcopy(obj)


def _normalize_standard_sections(
    data: dict[str, Any],
    *,
    base_dir: Path | None,
    resolve_catalogs: bool,
    auto_extdir: bool,
) -> dict[str, Any]:
    out = _strip_nones(data)

    sel = out.get("selection")
    if isinstance(sel, dict):
        for tkey in ("tmin", "tmax"):
            if tkey in sel and isinstance(sel[tkey], str):
                parsed = parse_time_spec(sel[tkey])
                if parsed is None:
                    raise ValueError(f"selection.{tkey} cannot be 'auto' in a FermiPy config.")
                sel[tkey] = float(parsed)
        if "roicut" in sel and isinstance(sel["roicut"], bool):
            sel["roicut"] = "yes" if sel["roicut"] else "no"

    fileio = out.get("fileio")
    if isinstance(fileio, dict) and isinstance(fileio.get("outdir"), str):
        fileio["outdir"] = str(_resolve_rel_path(fileio["outdir"], base_dir))

    model = out.get("model")
    if isinstance(model, dict) and resolve_catalogs and "catalogs" in model:
        raw_cats = model["catalogs"]
        cat_list = [raw_cats] if isinstance(raw_cats, str) else list(raw_cats)
        resolved_cats: list[str] = []
        first_spec: str | None = None
        first_path: Path | None = None
        for spec in cat_list:
            if not isinstance(spec, str):
                resolved_cats.append(spec)
                continue
            cpath = resolve_catalog_path(spec)
            resolved_cats.append(str(cpath))
            if first_spec is None:
                first_spec = spec
                first_path = cpath
        model["catalogs"] = resolved_cats
        if (
            auto_extdir
            and "extdir" not in model
            and first_spec is not None
            and first_path is not None
        ):
            ext_dirs = resolve_extended_template_dirs(first_spec, first_path)
            if ext_dirs:
                model["extdir"] = str(ext_dirs[0])

    # Also normalize nested components if user supplied them directly
    comps = out.get("components")
    if isinstance(comps, list):
        norm_comps: list[dict[str, Any]] = []
        for comp in comps:
            if isinstance(comp, dict):
                csel = comp.get("selection")
                if isinstance(csel, dict):
                    for tkey in ("tmin", "tmax"):
                        if tkey in csel and isinstance(csel[tkey], str):
                            parsed = parse_time_spec(csel[tkey])
                            if parsed is None:
                                raise ValueError(f"Component selection.{tkey} cannot be 'auto'.")
                            csel[tkey] = float(parsed)
                    if "roicut" in csel and isinstance(csel["roicut"], bool):
                        csel["roicut"] = "yes" if csel["roicut"] else "no"
                norm_comps.append(comp)
        out["components"] = norm_comps

    return out


class FermipyConfig:
    """Immutable, schema-validated wrapper around a FermiPy analysis configuration."""

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        component_labels: Sequence[str] = (),
        link_inputs: bool = True,
        prep_selection: PreparedSelection | None = None,
        ltcube_zmax_deg: float | None = None,
        source_path: Path | None = None,
    ) -> None:
        self._data: dict[str, Any] = _strip_nones(dict(data))
        comps = self._data.get("components")
        if isinstance(comps, list):
            if component_labels and len(component_labels) == len(comps):
                self._component_labels = tuple(str(lbl) for lbl in component_labels)
            else:
                self._component_labels = tuple(f"component_{i:02d}" for i in range(len(comps)))
        else:
            self._component_labels = ()
        self._link_inputs = bool(link_inputs)
        self._prep_selection = prep_selection
        self._ltcube_zmax_deg = ltcube_zmax_deg
        self._source_path = source_path

    @property
    def link_inputs(self) -> bool:
        """Whether rendering to YAML creates ``<outdir>/inputs/`` symlinks to raw/prep files."""
        return self._link_inputs

    @property
    def component_labels(self) -> tuple[str, ...]:
        """Human-readable labels for each expanded FermiPy component."""
        return self._component_labels

    @property
    def source_path(self) -> Path | None:
        """Original TOML/YAML file path if loaded from disk."""
        return self._source_path

    @property
    def outdir(self) -> Path | None:
        """Configured ``fileio.outdir`` path, if present."""
        fileio = self._data.get("fileio")
        if isinstance(fileio, Mapping) and isinstance(fileio.get("outdir"), str):
            return Path(fileio["outdir"])
        return None

    def section(self, name: str) -> dict[str, Any]:
        """Return a deep copy of one standard FermiPy section (or empty dict if absent)."""
        sec = self._data.get(name)
        return copy.deepcopy(sec) if isinstance(sec, Mapping) else {}

    def describe(self, dotted_key: str = "") -> str:
        """Return FermiPy's native type, default, and help text for a section or key."""
        return describe_option(dotted_key)

    def with_section(self, section: str, **kwargs: Any) -> FermipyConfig:
        """Return a new config updating keys in ``section`` (``None`` removes a key)."""
        schema = get_fermipy_schema()
        if section not in schema:
            raise ValueError(f"Unknown FermiPy section {section!r}.")
        new_data = copy.deepcopy(self._data)
        sec = dict(new_data.get(section) or {})
        for k, v in kwargs.items():
            if v is None:
                sec.pop(k, None)
            else:
                if section == "selection" and k in {"tmin", "tmax"} and isinstance(v, str):
                    parsed = parse_time_spec(v)
                    if parsed is None:
                        raise ValueError(f"selection.{k} cannot be 'auto'.")
                    v = float(parsed)
                elif section == "selection" and k == "roicut" and isinstance(v, bool):
                    v = "yes" if v else "no"
                sec[k] = copy.deepcopy(v)
        if sec:
            new_data[section] = sec
        else:
            new_data.pop(section, None)
        return FermipyConfig(
            new_data,
            component_labels=self._component_labels,
            link_inputs=self._link_inputs,
            prep_selection=self._prep_selection,
            ltcube_zmax_deg=self._ltcube_zmax_deg,
            source_path=self._source_path,
        )

    def bind_prepared_target(
        self,
        target: PreparedTarget,
        *,
        outdir: Path | str | None = None,
        inherit_selection: bool = True,
    ) -> FermipyConfig:
        """Return a new :class:`FermipyConfig` bound to a Stage 1 :class:`PreparedTarget`."""
        new_data = copy.deepcopy(self._data)
        data_sec = dict(new_data.get("data") or {})
        data_sec["evfile"] = str(target.evfile)
        data_sec["scfile"] = str(target.scfile)
        if target.ltcube is not None:
            data_sec["ltcube"] = str(target.ltcube)
        new_data["data"] = data_sec

        if outdir is not None:
            fileio_sec = dict(new_data.get("fileio") or {})
            fileio_sec["outdir"] = str(Path(outdir).expanduser().resolve())
            new_data["fileio"] = fileio_sec

        sel_sec = dict(new_data.get("selection") or {})
        psel = target.selection

        # Locked fields (always filled if absent; validated against psel in validate())
        sel_sec.setdefault("evclass", psel.evclass)
        sel_sec.setdefault("filter", psel.gtmktime_filter)
        sel_sec.setdefault("roicut", "yes" if psel.roicut else "no")

        if inherit_selection:
            sel_sec.setdefault("emin", psel.emin_mev)
            sel_sec.setdefault("emax", psel.emax_mev)
            sel_sec.setdefault("tmin", psel.tmin_met)
            sel_sec.setdefault("tmax", psel.tmax_met)
            sel_sec.setdefault("zmax", psel.zmax_deg)
            has_coords = any(
                sel_sec.get(k) is not None for k in ("ra", "dec", "glon", "glat", "target")
            )
            if not has_coords:
                sel_sec["ra"] = psel.ra_deg
                sel_sec["dec"] = psel.dec_deg
            bin_sec = dict(new_data.get("binning") or {})
            bin_sec.setdefault("roiwidth", psel.roi_width_deg)
            new_data["binning"] = bin_sec

        new_data["selection"] = sel_sec

        return FermipyConfig(
            new_data,
            component_labels=self._component_labels,
            link_inputs=self._link_inputs,
            prep_selection=psel,
            ltcube_zmax_deg=target.ltcube_zmax_deg,
            source_path=self._source_path,
        )

    def _expand_cartesian(
        self,
        existing_comps: list[dict[str, Any]],
        existing_labels: tuple[str, ...],
        new_slices: list[tuple[str, dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
        if not existing_comps:
            return [copy.deepcopy(c) for _, c in new_slices], tuple(lbl for lbl, _ in new_slices)
        combined_comps: list[dict[str, Any]] = []
        combined_labels: list[str] = []
        for idx, base_comp in enumerate(existing_comps):
            base_lbl = existing_labels[idx] if idx < len(existing_labels) else f"c{idx:02d}"
            for new_lbl, new_comp in new_slices:
                combined_comps.append(deep_merge_sections(base_comp, new_comp))
                combined_labels.append(f"{base_lbl}_{new_lbl}")
        return combined_comps, tuple(combined_labels)

    def split_psf(
        self,
        types: Sequence[str | int],
        *,
        zmax: Mapping[str, float] | None = None,
        emin: Mapping[str, float] | None = None,
        emax: Mapping[str, float] | None = None,
        edisp_bins: Mapping[str, int] | None = None,
        isodiff: Mapping[str, str] | None = None,
        isodiff_dir: str | Path | None = None,
        isodiff_pattern: str | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> FermipyConfig:
        """Split this config into Pass 8 event-type components (PSF0-3, FRONT/BACK, EDISP0-3)."""
        if not types:
            raise ValueError("split_psf requires at least one event type (e.g. ['PSF1', 'PSF2']).")

        def _lookup_typed(
            table: Mapping[str, Any] | None, raw_name: str, norm_name: str
        ) -> Any:
            if not table:
                return None
            for candidate in (norm_name, raw_name, norm_name.lower()):
                if candidate in table:
                    return table[candidate]
            for k, v in table.items():
                if str(k).strip().upper() == norm_name:
                    return v
            return None

        new_data = copy.deepcopy(self._data)
        irfs = (new_data.get("gtlike") or {}).get("irfs")
        has_iso_spec = isodiff is not None or isodiff_dir is not None or isodiff_pattern is not None
        if (isodiff_dir is not None or isodiff_pattern is not None) and not irfs:
            raise ValueError(
                "gtlike.irfs must be set when resolving per-component isodiff via "
                "isodiff_dir or isodiff_pattern."
            )

        # Remove top-level conflicting keys
        if isinstance(new_data.get("selection"), dict):
            new_data["selection"].pop("evtype", None)
        if has_iso_spec and isinstance(new_data.get("model"), dict):
            new_data["model"].pop("isodiff", None)

        slices: list[tuple[str, dict[str, Any]]] = []
        seen_masks: set[int] = set()
        for raw_t in types:
            mask, norm_name = parse_evtype(raw_t)
            if mask in seen_masks:
                raise ValueError(f"Duplicate event type {raw_t!r} (evtype={mask}) in split_psf.")
            seen_masks.add(mask)
            raw_str = str(raw_t)

            comp: dict[str, Any] = {"selection": {"evtype": mask}}
            if (val := _lookup_typed(zmax, raw_str, norm_name)) is not None:
                comp["selection"]["zmax"] = float(val)
            if (val := _lookup_typed(emin, raw_str, norm_name)) is not None:
                comp["selection"]["emin"] = float(val)
            if (val := _lookup_typed(emax, raw_str, norm_name)) is not None:
                comp["selection"]["emax"] = float(val)
            if (val := _lookup_typed(edisp_bins, raw_str, norm_name)) is not None:
                comp.setdefault("gtlike", {})["edisp_bins"] = int(val)

            explicit_iso = _lookup_typed(isodiff, raw_str, norm_name)
            if explicit_iso is not None:
                comp.setdefault("model", {})["isodiff"] = str(explicit_iso)
            elif isodiff_dir is not None or isodiff_pattern is not None:
                resolved_iso = resolve_isodiff_file(
                    str(irfs),
                    norm_name,
                    isodiff_dir="auto" if isodiff_dir is None else isodiff_dir,
                    isodiff_pattern=isodiff_pattern,
                )
                comp.setdefault("model", {})["isodiff"] = resolved_iso

            extra = _lookup_typed(overrides, raw_str, norm_name)
            if extra is not None:
                if not isinstance(extra, Mapping):
                    raise ValueError(f"psf.overrides[{raw_t!r}] must be a mapping of sections.")
                comp = deep_merge_sections(comp, extra)

            slices.append((norm_name.lower(), comp))

        existing_comps = list(new_data.get("components") or [])
        combined_comps, combined_labels = self._expand_cartesian(
            existing_comps, self._component_labels, slices
        )
        new_data["components"] = combined_comps

        return FermipyConfig(
            new_data,
            component_labels=combined_labels,
            link_inputs=self._link_inputs,
            prep_selection=self._prep_selection,
            ltcube_zmax_deg=self._ltcube_zmax_deg,
            source_path=self._source_path,
        )

    def split_front_back(
        self,
        *,
        zmax: Mapping[str, float] | None = None,
        emin: Mapping[str, float] | None = None,
        emax: Mapping[str, float] | None = None,
        edisp_bins: Mapping[str, int] | None = None,
        isodiff: Mapping[str, str] | None = None,
        isodiff_dir: str | Path | None = None,
        isodiff_pattern: str | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> FermipyConfig:
        """Convenience wrapper calling :meth:`split_psf` with ``('FRONT', 'BACK')``."""
        return self.split_psf(
            ("FRONT", "BACK"),
            zmax=zmax,
            emin=emin,
            emax=emax,
            edisp_bins=edisp_bins,
            isodiff=isodiff,
            isodiff_dir=isodiff_dir,
            isodiff_pattern=isodiff_pattern,
            overrides=overrides,
        )

    def with_phase_cut(
        self,
        windows: Sequence[PhaseWindow | tuple[float, float] | Sequence[float]],
        *,
        labels: Sequence[str] | None = None,
        auto_expscale: bool = True,
        zero_sources: Sequence[str] = (),
        src_expscale: Mapping[str, float] | None = None,
        split_src_expscale: bool = True,
    ) -> FermipyConfig:
        """Apply pulsar phase window(s), automatic wrap-around splitting, and exposure scaling."""
        if not windows:
            raise ValueError("with_phase_cut requires at least one phase window.")
        if labels is not None and len(labels) != len(windows):
            raise ValueError(
                f"phase.labels length ({len(labels)}) must match phase.windows ({len(windows)})."
            )

        default_src = _normalize_src_expscale_inputs(
            src_expscale, zero_sources, context="phase"
        )

        segments: list[PhaseSegment] = []
        for idx, item in enumerate(windows):
            default_lbl = labels[idx] if labels is not None else f"p{idx}"
            if isinstance(item, PhaseWindow):
                win = item
            else:
                if len(item) != 2:
                    raise ValueError(
                        f"Phase window #{idx} must be a 2-element [start, stop] pair, got {item!r}."
                    )
                win = PhaseWindow(start=float(item[0]), stop=float(item[1]), label=default_lbl)
            segments.extend(
                win.expand(
                    default_label=default_lbl,
                    auto_expscale=auto_expscale,
                    default_src_expscale=default_src,
                    split_src_expscale=split_src_expscale,
                )
            )

        # Reject overlapping expanded phase segments early
        ordered = sorted(segments, key=lambda s: (s.phasemin, s.phasemax))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if curr.phasemin < prev.phasemax - 1e-9:
                raise ValueError(
                    f"Overlapping phase segments: {prev.label} [{prev.phasemin:g}, "
                    f"{prev.phasemax:g}] overlaps {curr.label} [{curr.phasemin:g}, "
                    f"{curr.phasemax:g}]."
                )

        new_data = copy.deepcopy(self._data)

        # Single non-wrapping segment: attach cleanly at top level (inherited by any PSF components)
        if len(segments) == 1:
            seg = segments[0]
            sel = dict(new_data.get("selection") or {})
            sel["phasemin"] = seg.phasemin
            sel["phasemax"] = seg.phasemax
            new_data["selection"] = sel

            gtlike = dict(new_data.get("gtlike") or {})
            if seg.expscale is not None:
                gtlike["expscale"] = seg.expscale
            if seg.src_expscale:
                merged_src = dict(gtlike.get("src_expscale") or {})
                merged_src.update(seg.src_expscale)
                gtlike["src_expscale"] = merged_src
            if gtlike:
                new_data["gtlike"] = gtlike

            return FermipyConfig(
                new_data,
                component_labels=self._component_labels,
                link_inputs=self._link_inputs,
                prep_selection=self._prep_selection,
                ltcube_zmax_deg=self._ltcube_zmax_deg,
                source_path=self._source_path,
            )

        # Multiple segments (wrap-around or multi-bin): remove conflicting top-level keys & expand
        if isinstance(new_data.get("selection"), dict):
            new_data["selection"].pop("phasemin", None)
            new_data["selection"].pop("phasemax", None)
        if isinstance(new_data.get("gtlike"), dict):
            if auto_expscale or any(seg.expscale is not None for seg in segments):
                new_data["gtlike"].pop("expscale", None)
            if any(seg.src_expscale for seg in segments):
                new_data["gtlike"].pop("src_expscale", None)

        slices: list[tuple[str, dict[str, Any]]] = []
        for seg in segments:
            comp: dict[str, Any] = {
                "selection": {"phasemin": seg.phasemin, "phasemax": seg.phasemax}
            }
            gt_part: dict[str, Any] = {}
            if seg.expscale is not None:
                gt_part["expscale"] = seg.expscale
            if seg.src_expscale:
                gt_part["src_expscale"] = dict(seg.src_expscale)
            if gt_part:
                comp["gtlike"] = gt_part
            slices.append((seg.label, comp))

        existing_comps = list(new_data.get("components") or [])
        combined_comps, combined_labels = self._expand_cartesian(
            existing_comps, self._component_labels, slices
        )
        new_data["components"] = combined_comps

        return FermipyConfig(
            new_data,
            component_labels=combined_labels,
            link_inputs=self._link_inputs,
            prep_selection=self._prep_selection,
            ltcube_zmax_deg=self._ltcube_zmax_deg,
            source_path=self._source_path,
        )

    def validate(self, *, strict_expscale: bool = False) -> list[str]:
        """Validate schema and physical rules; raises ``ValueError`` on errors, returns warnings."""
        validate_schema_dict(self._data)
        return validate_physics(
            self._data,
            component_labels=self._component_labels,
            prep_selection=self._prep_selection,
            ltcube_zmax_deg=self._ltcube_zmax_deg,
            strict_expscale=strict_expscale,
        )

    def resolved_components(self) -> list[tuple[str, dict[str, Any]]]:
        """Return ``[(label, effective_config_dict), ...]`` for inspection or diagnostics."""
        comps = self._data.get("components")
        if isinstance(comps, list) and comps:
            return [
                (
                    self._component_labels[idx]
                    if idx < len(self._component_labels)
                    else f"component_{idx:02d}",
                    deep_merge_sections(self._data, comp),
                )
                for idx, comp in enumerate(comps)
            ]
        return [("root", copy.deepcopy(self._data))]

    def stage_input_links(self, outdir: Path | str | None = None) -> dict[str, Path]:
        """Create ``<outdir>/inputs/<basename>`` symlinks to ``evfile``, ``scfile``, ``ltcube``."""
        target_outdir = Path(outdir).expanduser().resolve() if outdir is not None else self.outdir
        if target_outdir is None:
            raise ValueError("Cannot stage input symlinks without fileio.outdir configured.")
        inputs_dir = target_outdir / "inputs"
        data_sec = self._data.get("data") or {}
        staged: dict[str, Path] = {}

        for key in ("evfile", "scfile", "ltcube"):
            raw_val = data_sec.get(key)
            if not isinstance(raw_val, str) or not raw_val.strip():
                continue
            real_path = Path(raw_val).expanduser().resolve()
            if not real_path.is_file():
                continue
            inputs_dir.mkdir(parents=True, exist_ok=True)
            link_path = inputs_dir / real_path.name
            if link_path.is_symlink():
                if link_path.resolve() != real_path:
                    link_path.unlink()
                    link_path.symlink_to(real_path)
            elif link_path.exists():
                if not os.path.samefile(link_path, real_path):
                    raise FileExistsError(
                        f"Refusing to overwrite non-symlink file at {link_path} while staging "
                        f"input {key!r} -> {real_path}."
                    )
            else:
                link_path.symlink_to(real_path)
            staged[key] = link_path

        return staged

    def to_fermipy_dict(
        self, *, staged_inputs: Mapping[str, Path] | None = None
    ) -> dict[str, Any]:
        """Return a 100% standard FermiPy configuration dict ready for ``GTAnalysis``."""
        self.validate()
        exported = copy.deepcopy(self._data)
        if staged_inputs and isinstance(exported.get("data"), dict):
            for key, lpath in staged_inputs.items():
                if key in exported["data"]:
                    exported["data"][key] = str(lpath)
        return exported

    def to_yaml_string(
        self,
        *,
        include_comments: bool = True,
        staged_inputs: Mapping[str, Path] | None = None,
    ) -> str:
        """Render the validated standard FermiPy YAML string (with optional component comments)."""
        exported = self.to_fermipy_dict(staged_inputs=staged_inputs)
        comps = exported.pop("components", None)

        chunks: list[str] = []
        if exported:
            chunks.append(yaml.safe_dump(exported, sort_keys=False, default_flow_style=False))

        if isinstance(comps, list) and comps:
            if include_comments:
                comp_lines = ["components:"]
                for idx, comp in enumerate(comps):
                    lbl = (
                        self._component_labels[idx]
                        if idx < len(self._component_labels)
                        else f"component_{idx:02d}"
                    )
                    comp_lines.append(f"# component {idx:02d}: {lbl}")
                    dumped = yaml.safe_dump([comp], sort_keys=False, default_flow_style=False)
                    comp_lines.append(dumped.rstrip("\n"))
                chunks.append("\n".join(comp_lines) + "\n")
            else:
                chunks.append(
                    yaml.safe_dump({"components": comps}, sort_keys=False, default_flow_style=False)
                )

        return "".join(chunks)

    def to_yaml(
        self,
        path: Path | str,
        *,
        include_comments: bool = True,
        link_inputs: bool | None = None,
    ) -> Path:
        """Write a validated native FermiPy ``config.yaml`` (optionally staging input symlinks)."""
        out_path = Path(path).expanduser().resolve()
        use_links = self._link_inputs if link_inputs is None else bool(link_inputs)
        staged: dict[str, Path] | None = None
        if use_links and self.outdir is not None:
            staged = self.stage_input_links(self.outdir)

        text = self.to_yaml_string(include_comments=include_comments, staged_inputs=staged)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        return out_path

    def to_toml(self, path: Path | str) -> Path:
        """Serialize the normalized configuration to a TOML file."""
        out_path = Path(path).expanduser().resolve()
        exported = self.to_fermipy_dict()
        doc = tomlkit.document()
        doc["schema_version"] = FERMIPY_CONFIG_SCHEMA_VERSION
        for key, value in exported.items():
            doc[key] = value
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
        return out_path

    def to_trackyou_params(self) -> dict[str, Any]:
        """Return a physics-only normalized dict suitable for ``trackyou`` step fingerprinting."""
        exported = self.to_fermipy_dict()
        params: dict[str, Any] = {}
        for sec, body in exported.items():
            if sec in _NON_PHYSICS_SECTIONS:
                continue
            if sec == "data" and isinstance(body, Mapping):
                cleaned_data: dict[str, Any] = {}
                for k, v in body.items():
                    if k in _NON_PHYSICS_DATA_KEYS:
                        continue
                    if isinstance(v, str) and k in {"evfile", "scfile", "ltcube"}:
                        p = Path(v).expanduser()
                        cleaned_data[k] = str(p.resolve()) if p.exists() else v
                    else:
                        cleaned_data[k] = copy.deepcopy(v)
                if cleaned_data:
                    params["data"] = cleaned_data
            else:
                params[sec] = copy.deepcopy(body)
        return params

    def create_analysis(
        self,
        yaml_path: Path | str | None = None,
        *,
        link_inputs: bool | None = None,
        **gta_kwargs: Any,
    ) -> Any:
        """Render ``config.yaml`` (if needed) and instantiate ``fermipy.gtanalysis.GTAnalysis``."""
        from fermipy.gtanalysis import GTAnalysis

        if yaml_path is not None:
            written = self.to_yaml(yaml_path, link_inputs=link_inputs)
            return GTAnalysis(str(written), **gta_kwargs)
        if self.outdir is not None:
            written = self.to_yaml(self.outdir / "config.yaml", link_inputs=link_inputs)
            return GTAnalysis(str(written), **gta_kwargs)
        return GTAnalysis(self.to_fermipy_dict(), **gta_kwargs)

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        source_path: Path | None = None,
        data_dirs: Sequence[Path | str] = (),
        scfile: Path | str | None = None,
        ltcube: Path | str | None = None,
        verify_size: bool | None = None,
    ) -> FermipyConfig:
        """Parse and compile a raw TOML/YAML dictionary (including syntax-sugar blocks)."""
        if not isinstance(raw, Mapping):
            raise ValueError("Configuration root must be a table/mapping.")

        data = copy.deepcopy(dict(raw))

        # 1. Optional schema_version
        if "schema_version" in data:
            sv = data.pop("schema_version")
            if isinstance(sv, bool) or sv != FERMIPY_CONFIG_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported fermipy config schema_version={sv!r} "
                    f"(supported: {FERMIPY_CONFIG_SCHEMA_VERSION})."
                )

        # 2. Extract syntax-sugar sections
        ft_raw = data.pop("fermi_tools", None) or {}
        if not isinstance(ft_raw, Mapping):
            raise ValueError("[fermi_tools] must be a TOML table.")
        _check_unknown_keys(ft_raw, _FERMI_TOOLS_KEYS, "[fermi_tools]")
        link_inputs = bool(ft_raw.get("link_inputs", True))
        resolve_catalogs = bool(ft_raw.get("resolve_catalogs", False))
        auto_extdir = bool(ft_raw.get("auto_extdir", True))

        prep_raw = data.pop("prep", None)
        psf_raw = data.pop("psf", None)
        evtypes_raw = data.pop("event_types", None)
        if psf_raw is not None and evtypes_raw is not None:
            raise ValueError("Specify either [psf] or [event_types], not both.")
        psf_block = psf_raw if psf_raw is not None else evtypes_raw
        phase_raw = data.pop("phase", None)

        # 3. Normalize standard FermiPy sections
        normalized = _normalize_standard_sections(
            data,
            base_dir=base_dir,
            resolve_catalogs=resolve_catalogs,
            auto_extdir=auto_extdir,
        )
        cfg = cls(normalized, link_inputs=link_inputs, source_path=source_path)

        # 4. Apply [prep] binding via Stage 1 Public API
        if prep_raw is not None:
            if not isinstance(prep_raw, Mapping):
                raise ValueError("[prep] must be a TOML table.")
            _check_unknown_keys(prep_raw, _PREP_KEYS, "[prep]")
            raw_out = prep_raw.get("output_dir")
            raw_tid = prep_raw.get("target")
            if not isinstance(raw_out, str) or not raw_out.strip():
                raise ValueError("[prep].output_dir must be a non-empty path string.")
            if not isinstance(raw_tid, str) or not raw_tid.strip():
                raise ValueError("[prep].target must be a non-empty target ID.")

            prep_out_dir = _resolve_rel_path(raw_out, base_dir)
            raw_ddirs = prep_raw.get("data_dirs") or []
            if isinstance(raw_ddirs, str) or not isinstance(raw_ddirs, Sequence):
                raise ValueError("[prep].data_dirs must be a list of directory paths.")
            merged_ddirs: list[Path] = [Path(d).expanduser().resolve() for d in data_dirs]
            merged_ddirs.extend(_resolve_rel_path(str(d), base_dir) for d in raw_ddirs)

            eff_sc = (
                Path(scfile).expanduser().resolve()
                if scfile is not None
                else (
                    _resolve_rel_path(str(prep_raw["scfile"]), base_dir)
                    if prep_raw.get("scfile")
                    else None
                )
            )
            eff_lt = (
                Path(ltcube).expanduser().resolve()
                if ltcube is not None
                else (
                    _resolve_rel_path(str(prep_raw["ltcube"]), base_dir)
                    if prep_raw.get("ltcube")
                    else None
                )
            )
            eff_verify_size = (
                bool(verify_size)
                if verify_size is not None
                else bool(prep_raw.get("verify_size", True))
            )
            target = load_prepared_target(
                prep_out_dir,
                raw_tid.strip(),
                require_ltcube=bool(prep_raw.get("require_ltcube", True)),
                data_dirs=merged_ddirs,
                scfile=eff_sc,
                ltcube=eff_lt,
                verify_size=eff_verify_size,
            )
            cfg = cfg.bind_prepared_target(
                target,
                inherit_selection=bool(prep_raw.get("inherit_selection", True)),
            )

        # 5. Apply [psf] / [event_types]
        if psf_block is not None:
            if not isinstance(psf_block, Mapping):
                raise ValueError("[psf] / [event_types] must be a TOML table.")
            _check_unknown_keys(psf_block, _PSF_KEYS, "[psf]")
            raw_types = psf_block.get("types")
            if isinstance(raw_types, str) or not isinstance(raw_types, Sequence) or not raw_types:
                raise ValueError("[psf].types must be a non-empty list of Pass 8 event types.")
            iso_dir = psf_block.get("isodiff_dir")
            if isinstance(iso_dir, str) and iso_dir != "auto":
                iso_dir = _resolve_rel_path(iso_dir, base_dir)
            cfg = cfg.split_psf(
                raw_types,
                zmax=psf_block.get("zmax"),
                emin=psf_block.get("emin"),
                emax=psf_block.get("emax"),
                edisp_bins=psf_block.get("edisp_bins"),
                isodiff=psf_block.get("isodiff"),
                isodiff_dir=iso_dir,
                isodiff_pattern=psf_block.get("isodiff_pattern"),
                overrides=psf_block.get("overrides"),
            )

        # 6. Apply [phase]
        if phase_raw is not None:
            if not isinstance(phase_raw, Mapping):
                raise ValueError("[phase] must be a TOML table.")
            _check_unknown_keys(phase_raw, _PHASE_KEYS, "[phase]")
            raw_windows = phase_raw.get("windows")
            if not isinstance(raw_windows, list) or not raw_windows:
                raise ValueError("[phase].windows must be a non-empty list of phase windows.")

            parsed_windows: list[PhaseWindow] = []
            raw_labels = phase_raw.get("labels")
            if raw_labels is not None and (
                isinstance(raw_labels, str) or not isinstance(raw_labels, Sequence)
            ):
                raise ValueError("[phase].labels must be a list of strings.")

            for idx, item in enumerate(raw_windows):
                if isinstance(item, Mapping):
                    _check_unknown_keys(item, _PHASE_WINDOW_TABLE_KEYS, f"phase.windows[{idx}]")
                    rng = item.get("range")
                    if not isinstance(rng, list) or len(rng) != 2:
                        raise ValueError(
                            f"phase.windows[{idx}].range must be a 2-element [start, stop] list."
                        )
                    lbl = item.get("label")
                    if lbl is None and raw_labels is not None and idx < len(raw_labels):
                        lbl = str(raw_labels[idx])
                    win_src = _normalize_src_expscale_inputs(
                        item.get("src_expscale"),
                        item.get("zero_sources"),
                        context=f"phase.windows[{idx}]",
                    )
                    parsed_windows.append(
                        PhaseWindow(
                            start=float(rng[0]),
                            stop=float(rng[1]),
                            label=str(lbl) if lbl is not None else None,
                            expscale=(
                                float(item["expscale"])
                                if item.get("expscale") is not None
                                else None
                            ),
                            src_expscale=win_src,
                        )
                    )
                elif isinstance(item, list) and len(item) == 2:
                    lbl = (
                        str(raw_labels[idx])
                        if raw_labels is not None and idx < len(raw_labels)
                        else None
                    )
                    parsed_windows.append(
                        PhaseWindow(start=float(item[0]), stop=float(item[1]), label=lbl)
                    )
                else:
                    raise ValueError(
                        f"phase.windows[{idx}] must be [start, stop] or a table with 'range'."
                    )

            cfg = cfg.with_phase_cut(
                parsed_windows,
                auto_expscale=bool(phase_raw.get("auto_expscale", True)),
                zero_sources=phase_raw.get("zero_sources") or (),
                src_expscale=phase_raw.get("src_expscale"),
                split_src_expscale=bool(phase_raw.get("split_src_expscale", True)),
            )

        cfg.validate()
        return cfg

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        data_dirs: Sequence[Path | str] = (),
        scfile: Path | str | None = None,
        ltcube: Path | str | None = None,
        verify_size: bool | None = None,
    ) -> FermipyConfig:
        """Load and validate a FermiPy configuration from a ``.toml`` or ``.yaml``/``.yml`` file."""
        cfg_path = Path(path).expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"FermiPy configuration file not found: {cfg_path}")

        suffix = cfg_path.suffix.lower()
        text = cfg_path.read_text(encoding="utf-8")
        if suffix == ".toml":
            raw = tomllib.loads(text)
        elif suffix in {".yaml", ".yml"}:
            raw = yaml.safe_load(text)
            if raw is None:
                raw = {}
        else:
            raise ValueError(
                f"Unsupported config extension {suffix!r} for {cfg_path} "
                "(expected .toml, .yaml, or .yml)."
            )
        if not isinstance(raw, Mapping):
            raise ValueError(f"Configuration file {cfg_path} must contain a top-level mapping.")

        return cls.from_dict(
            raw,
            base_dir=cfg_path.parent,
            source_path=cfg_path,
            data_dirs=data_dirs,
            scfile=scfile,
            ltcube=ltcube,
            verify_size=verify_size,
        )


def load_fermipy_config(
    path: Path | str,
    *,
    data_dirs: Sequence[Path | str] = (),
    scfile: Path | str | None = None,
    ltcube: Path | str | None = None,
    verify_size: bool | None = None,
) -> FermipyConfig:
    """Public entry point to load and validate a TOML or YAML FermiPy configuration."""
    return FermipyConfig.load(
        path,
        data_dirs=data_dirs,
        scfile=scfile,
        ltcube=ltcube,
        verify_size=verify_size,
    )
