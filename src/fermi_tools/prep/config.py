"""Configuration loading, validation, and target resolution for ``fermi_tools.prep``."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..catalog import galactic_to_icrs, lookup_catalog_source, sanitize_target_id
from ..time import parse_time_spec

_FILESYSTEM_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

_TOP_LEVEL_KEYS = frozenset({"schema_version", "data", "selection", "ltcube", "runtime", "targets"})
_DATA_KEYS = frozenset(
    {
        "weekly_dir",
        "weekly_glob",
        "spacecraft_file",
        "copy_spacecraft",
        "output_dir",
        "default_catalog",
    }
)
_SELECTION_KEYS = frozenset(
    {
        "tmin",
        "tmax",
        "emin_mev",
        "emax_mev",
        "zmax_deg",
        "evclass",
        "evtype",
        "gtmktime_filter",
        "roicut",
        "roi_width_deg",
        "extract_radius_deg",
        "extract_radius_margin_deg",
    }
)
_LTCUBE_KEYS = frozenset(
    {
        "enabled",
        "reuse_file",
        "verify_reuse_header",
        "use_time_bins",
        "time_bin_days",
        "time_bin_edges",
        "merge_time_bins",
        "dcostheta",
        "sky_binsz_deg",
        "phibins",
    }
)
_RUNTIME_KEYS = frozenset({"n_workers", "chatter", "keep_gtselect_files"})
_TARGET_KEYS = frozenset(
    {
        "id",
        "ra_deg",
        "dec_deg",
        "glon_deg",
        "glat_deg",
        "catalog_source",
        "catalog",
        "enabled",
        "notes",
        "meta",
        "roi_width_deg",
        "extract_radius_deg",
        "emin_mev",
        "emax_mev",
        "evclass",
        "evtype",
    }
)


def _resolve_path(raw: str | Path) -> Path:
    return Path(raw).expanduser().resolve()


def _check_unknown_keys(raw: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown key {unknown[0]!r} in {context}.")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {value!r}.")
    stripped = value.strip()
    return stripped or None


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {value!r}.")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    return value


def _require_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return num


def _parse_time_bin_edges(raw: Any) -> tuple[float, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("ltcube.time_bin_edges must be a list of at least 2 timestamps.")
    edges: list[float] = []
    for idx, item in enumerate(raw):
        parsed = parse_time_spec(item)
        if parsed is None:
            raise ValueError(f"ltcube.time_bin_edges[{idx}] cannot be 'auto' or null.")
        edges.append(parsed)
    return tuple(edges)


@dataclass(frozen=True)
class DataConfig:
    """Raw weekly Fermi-LAT data locations, output root, and default catalog."""

    weekly_dir: Path
    spacecraft_file: Path
    weekly_glob: str = "lat_photon_weekly_w*_p305_v001.fits"
    copy_spacecraft: bool = False
    output_dir: Path = Path("./outputs")
    default_catalog: str | None = "4FGL-DR4"

    def validate(self) -> None:
        if not self.weekly_glob.strip():
            raise ValueError("data.weekly_glob must be a non-empty glob pattern.")


@dataclass(frozen=True)
class SelectionConfig:
    """Top-level observation window and default photon/GTI selection cuts."""

    tmin: float | None = None
    tmax: float | None = None
    emin_mev: float = 100.0
    emax_mev: float = 1000000.0
    zmax_deg: float = 90.0
    evclass: int = 128
    evtype: int = 3
    gtmktime_filter: str = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
    roicut: bool = False
    roi_width_deg: float = 10.0
    extract_radius_deg: float | None = None
    extract_radius_margin_deg: float = 2.0

    def validate(self) -> None:
        if self.tmin is not None and (not math.isfinite(self.tmin) or self.tmin < 0.0):
            raise ValueError(f"selection.tmin must be >= 0 MET seconds, got {self.tmin!r}.")
        if self.tmax is not None and (not math.isfinite(self.tmax) or self.tmax < 0.0):
            raise ValueError(f"selection.tmax must be >= 0 MET seconds, got {self.tmax!r}.")
        if self.tmin is not None and self.tmax is not None and self.tmin >= self.tmax:
            raise ValueError(
                f"selection.tmin ({self.tmin}) must be strictly less than "
                f"selection.tmax ({self.tmax})."
            )
        if (
            not math.isfinite(self.emin_mev)
            or not math.isfinite(self.emax_mev)
            or self.emin_mev <= 0.0
            or self.emin_mev >= self.emax_mev
        ):
            raise ValueError(
                f"selection energy bounds require 0 < emin_mev < emax_mev, "
                f"got ({self.emin_mev!r}, {self.emax_mev!r})."
            )
        if not math.isfinite(self.zmax_deg) or not (0.0 < self.zmax_deg <= 180.0):
            raise ValueError(f"selection.zmax_deg must be in (0, 180], got {self.zmax_deg!r}.")
        if self.evclass < 0 or self.evtype < 0:
            raise ValueError(
                f"selection.evclass and evtype must be >= 0, "
                f"got ({self.evclass!r}, {self.evtype!r})."
            )
        if not self.gtmktime_filter.strip():
            raise ValueError("selection.gtmktime_filter must be non-empty.")
        if not math.isfinite(self.roi_width_deg) or self.roi_width_deg <= 0.0:
            raise ValueError(
                f"selection.roi_width_deg must be > 0, got {self.roi_width_deg!r}."
            )
        if self.extract_radius_deg is not None and (
            not math.isfinite(self.extract_radius_deg)
            or not (0.0 < self.extract_radius_deg <= 180.0)
        ):
            raise ValueError(
                f"selection.extract_radius_deg must be in (0, 180], "
                f"got {self.extract_radius_deg!r}."
            )
        if (
            not math.isfinite(self.extract_radius_margin_deg)
            or self.extract_radius_margin_deg < 0.0
        ):
            raise ValueError(
                f"selection.extract_radius_margin_deg must be >= 0, "
                f"got {self.extract_radius_margin_deg!r}."
            )


@dataclass(frozen=True)
class LtcubeConfig:
    """Livetime cube execution, reuse, time-binning, and spatial grid settings."""

    enabled: bool = True
    reuse_file: Path | None = None
    verify_reuse_header: bool = True
    use_time_bins: bool = True
    time_bin_days: float = 182.625
    time_bin_edges: tuple[float, ...] | None = None
    merge_time_bins: bool = True
    dcostheta: float = 0.025
    sky_binsz_deg: float = 1.0
    phibins: int = 0

    def validate(self) -> None:
        if not math.isfinite(self.time_bin_days) or self.time_bin_days <= 0.0:
            raise ValueError(f"ltcube.time_bin_days must be > 0, got {self.time_bin_days!r}.")
        if self.time_bin_edges is not None:
            if len(self.time_bin_edges) < 2:
                raise ValueError("ltcube.time_bin_edges must contain at least 2 timestamps.")
            for prev, curr in zip(self.time_bin_edges, self.time_bin_edges[1:], strict=False):
                if not math.isfinite(prev) or not math.isfinite(curr) or curr <= prev:
                    raise ValueError(
                        "ltcube.time_bin_edges must be finite and strictly increasing."
                    )
        if not math.isfinite(self.dcostheta) or not (0.0 < self.dcostheta <= 1.0):
            raise ValueError(f"ltcube.dcostheta must be in (0, 1], got {self.dcostheta!r}.")
        if not math.isfinite(self.sky_binsz_deg) or self.sky_binsz_deg <= 0.0:
            raise ValueError(f"ltcube.sky_binsz_deg must be > 0, got {self.sky_binsz_deg!r}.")
        if self.phibins < 0:
            raise ValueError(f"ltcube.phibins must be >= 0, got {self.phibins!r}.")


@dataclass(frozen=True)
class RuntimeConfig:
    """Concurrency, Fermitools verbosity, and intermediate file retention."""

    n_workers: int = 4
    chatter: int = 2
    keep_gtselect_files: bool = False

    def validate(self) -> None:
        if self.n_workers < 1:
            raise ValueError(f"runtime.n_workers must be >= 1, got {self.n_workers!r}.")
        if not (0 <= self.chatter <= 4):
            raise ValueError(f"runtime.chatter must be in [0, 4], got {self.chatter!r}.")


@dataclass(frozen=True)
class TargetSpec:
    """Target/region specification supporting equatorial, Galactic, or catalog coordinates."""

    id: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    glon_deg: float | None = None
    glat_deg: float | None = None
    catalog_source: str | None = None
    catalog: str | None = None
    enabled: bool = True
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    roi_width_deg: float | None = None
    extract_radius_deg: float | None = None
    emin_mev: float | None = None
    emax_mev: float | None = None
    evclass: int | None = None
    evtype: int | None = None

    @property
    def effective_id(self) -> str:
        """Return explicit ``id`` or derive a filesystem-safe ID from ``catalog_source``."""
        if self.id is not None:
            return self.id
        if self.catalog_source is not None:
            return sanitize_target_id(self.catalog_source)
        raise ValueError("Target must specify 'id' when 'catalog_source' is not set.")

    @property
    def coord_mode(self) -> str:
        has_eq = self.ra_deg is not None or self.dec_deg is not None
        has_gal = self.glon_deg is not None or self.glat_deg is not None
        has_cat = self.catalog_source is not None
        modes = [
            mode
            for flag, mode in ((has_eq, "equatorial"), (has_gal, "galactic"), (has_cat, "catalog"))
            if flag
        ]
        if len(modes) != 1:
            raise ValueError(
                f"Target {self.id or self.catalog_source or '<unnamed>'!r} must specify exactly "
                "one coordinate source: (ra_deg, dec_deg), (glon_deg, glat_deg), or catalog_source."
            )
        return modes[0]

    def validate(self, *, default_catalog: str | None = None) -> None:
        mode = self.coord_mode
        tid = self.effective_id
        if not tid or tid in {".", ".."} or not _FILESYSTEM_SAFE_ID_RE.match(tid):
            raise ValueError(
                f"Target id {tid!r} must be non-empty and filesystem-safe "
                "(letters, digits, '.', '_', '+', '-')."
            )

        if mode == "equatorial":
            if self.ra_deg is None or self.dec_deg is None:
                raise ValueError(f"Target {tid!r} must specify both ra_deg and dec_deg.")
            if not math.isfinite(self.ra_deg) or not (0.0 <= self.ra_deg <= 360.0):
                raise ValueError(f"Target {tid!r} ra_deg must be in [0, 360], got {self.ra_deg}.")
            if not math.isfinite(self.dec_deg) or not (-90.0 <= self.dec_deg <= 90.0):
                raise ValueError(
                    f"Target {tid!r} dec_deg must be in [-90, 90], got {self.dec_deg}."
                )
        elif mode == "galactic":
            if self.glon_deg is None or self.glat_deg is None:
                raise ValueError(f"Target {tid!r} must specify both glon_deg and glat_deg.")
            if not math.isfinite(self.glon_deg) or not (-360.0 <= self.glon_deg <= 360.0):
                raise ValueError(
                    f"Target {tid!r} glon_deg must be in [-360, 360], got {self.glon_deg}."
                )
            if not math.isfinite(self.glat_deg) or not (-90.0 <= self.glat_deg <= 90.0):
                raise ValueError(
                    f"Target {tid!r} glat_deg must be in [-90, 90], got {self.glat_deg}."
                )
        else:
            if not (self.catalog or default_catalog):
                raise ValueError(
                    f"Target {tid!r} uses catalog_source={self.catalog_source!r}, so either "
                    "target.catalog or data.default_catalog must be set."
                )

        if self.roi_width_deg is not None and (
            not math.isfinite(self.roi_width_deg) or self.roi_width_deg <= 0.0
        ):
            raise ValueError(
                f"Target {tid!r} roi_width_deg must be > 0, got {self.roi_width_deg}."
            )
        if self.extract_radius_deg is not None and (
            not math.isfinite(self.extract_radius_deg)
            or not (0.0 < self.extract_radius_deg <= 180.0)
        ):
            raise ValueError(
                f"Target {tid!r} extract_radius_deg must be in (0, 180], "
                f"got {self.extract_radius_deg}."
            )
        if self.emin_mev is not None and (not math.isfinite(self.emin_mev) or self.emin_mev <= 0.0):
            raise ValueError(f"Target {tid!r} emin_mev must be > 0, got {self.emin_mev}.")
        if self.emax_mev is not None and (not math.isfinite(self.emax_mev) or self.emax_mev <= 0.0):
            raise ValueError(f"Target {tid!r} emax_mev must be > 0, got {self.emax_mev}.")
        if (
            self.emin_mev is not None
            and self.emax_mev is not None
            and self.emin_mev >= self.emax_mev
        ):
            raise ValueError(
                f"Target {tid!r} emin_mev ({self.emin_mev}) must be < emax_mev ({self.emax_mev})."
            )
        if self.evclass is not None and self.evclass < 0:
            raise ValueError(f"Target {tid!r} evclass must be >= 0, got {self.evclass}.")
        if self.evtype is not None and self.evtype < 0:
            raise ValueError(f"Target {tid!r} evtype must be >= 0, got {self.evtype}.")


@dataclass(frozen=True)
class ResolvedTarget:
    """Target with concrete ICRS coordinates and effective extraction parameters."""

    id: str
    ra_deg: float
    dec_deg: float
    coord_source: str
    roi_width_deg: float
    extract_radius_deg: float
    emin_mev: float
    emax_mev: float
    evclass: int
    evtype: int
    enabled: bool = True
    catalog_source: str | None = None
    catalog_spec: str | None = None
    catalog_path: Path | None = None
    catalog_matched_column: str | None = None
    glon_deg: float | None = None
    glat_deg: float | None = None
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def nearby_catalog_sources(
        self,
        radius_deg: float | None = None,
        *,
        catalog: str | Path | Any = "4FGL-DR4",
        min_signif: float | None = None,
        only_extended: bool = False,
        max_sources: int | None = None,
    ) -> list[Any]:
        """Query nearby ``4FGL-DR4`` / ``FL16Y`` sources within ``radius_deg`` of this target."""
        from ..catalog import query_nearby_sources

        rad = self.extract_radius_deg if radius_deg is None else radius_deg
        return query_nearby_sources(
            self.ra_deg,
            self.dec_deg,
            rad,
            catalog=catalog,
            min_signif=min_signif,
            only_extended=only_extended,
            max_sources=max_sources,
        )


@dataclass(frozen=True)
class PrepConfig:
    """Validated top-level configuration for ``fermi_tools.prep``."""

    data: DataConfig
    selection: SelectionConfig
    ltcube: LtcubeConfig
    runtime: RuntimeConfig
    targets: tuple[TargetSpec, ...]
    config_path: Path | None = None

    @property
    def output_dir(self) -> Path:
        return self.data.output_dir

    def validate(self) -> None:
        self.data.validate()
        self.selection.validate()
        self.ltcube.validate()
        self.runtime.validate()

        if self.ltcube.enabled and self.ltcube.reuse_file is None and self.selection.roicut:
            raise ValueError(
                "Building an all-sky livetime cube requires selection.roicut = false. "
                "Either set selection.roicut = false, provide ltcube.reuse_file, "
                "or set ltcube.enabled = false."
            )

        if not self.targets:
            raise ValueError("Configuration must define at least one [[targets]] entry.")

        seen_ids: set[str] = set()
        for target in self.targets:
            target.validate(default_catalog=self.data.default_catalog)
            tid = target.effective_id
            if tid in seen_ids:
                raise ValueError(f"Duplicate target id {tid!r}.")
            seen_ids.add(tid)
            self._effective_extract_params(target)

    def _effective_extract_params(
        self, target: TargetSpec
    ) -> tuple[float, float, float, float, int, int]:
        sel = self.selection
        tid = target.effective_id
        roi_width = target.roi_width_deg if target.roi_width_deg is not None else sel.roi_width_deg

        if target.extract_radius_deg is not None:
            radius = target.extract_radius_deg
        elif target.roi_width_deg is not None:
            radius = (math.sqrt(2.0) / 2.0) * roi_width + sel.extract_radius_margin_deg
        elif sel.extract_radius_deg is not None:
            radius = sel.extract_radius_deg
        else:
            radius = (math.sqrt(2.0) / 2.0) * roi_width + sel.extract_radius_margin_deg

        if not (0.0 < radius <= 180.0):
            raise ValueError(
                f"Target {tid!r} resolved extract_radius_deg ({radius:.4f}) must be in (0, 180]."
            )

        emin = target.emin_mev if target.emin_mev is not None else sel.emin_mev
        emax = target.emax_mev if target.emax_mev is not None else sel.emax_mev
        if emin >= emax:
            raise ValueError(
                f"Target {tid!r} effective emin_mev ({emin}) must be < emax_mev ({emax})."
            )
        evclass = target.evclass if target.evclass is not None else sel.evclass
        evtype = target.evtype if target.evtype is not None else sel.evtype
        return roi_width, radius, emin, emax, evclass, evtype

    def get_target_spec(self, target_id: str) -> TargetSpec:
        """Return target spec by exact effective ID or raise ``ValueError``."""
        for target in self.targets:
            if target.effective_id == target_id:
                return target
        raise ValueError(f"Unknown target id {target_id!r}.")

    def select_target_specs(self, target_ids: Sequence[str] | None = None) -> list[TargetSpec]:
        """Return enabled target specs, optionally filtered to explicit target IDs."""
        if not target_ids:
            selected = [t for t in self.targets if t.enabled]
            if not selected:
                raise ValueError("No enabled targets found in configuration.")
            return selected

        selected: list[TargetSpec] = []
        seen: set[str] = set()
        for tid in target_ids:
            if tid in seen:
                continue
            target = self.get_target_spec(tid)
            if not target.enabled:
                raise ValueError(f"Requested target {tid!r} is disabled (enabled=false).")
            selected.append(target)
            seen.add(tid)
        return selected

    def resolve_target(self, target: TargetSpec) -> ResolvedTarget:
        """Resolve one ``TargetSpec`` into concrete ICRS coordinates and extraction parameters."""
        roi_width, radius, emin, emax, evclass, evtype = self._effective_extract_params(target)
        tid = target.effective_id
        mode = target.coord_mode

        if mode == "equatorial":
            assert target.ra_deg is not None and target.dec_deg is not None
            return ResolvedTarget(
                id=tid,
                ra_deg=float(target.ra_deg % 360.0),
                dec_deg=float(target.dec_deg),
                coord_source="equatorial",
                roi_width_deg=roi_width,
                extract_radius_deg=radius,
                emin_mev=emin,
                emax_mev=emax,
                evclass=evclass,
                evtype=evtype,
                enabled=target.enabled,
                notes=target.notes,
                meta=dict(target.meta),
            )

        if mode == "galactic":
            assert target.glon_deg is not None and target.glat_deg is not None
            ra_deg, dec_deg = galactic_to_icrs(target.glon_deg, target.glat_deg)
            return ResolvedTarget(
                id=tid,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                coord_source="galactic",
                roi_width_deg=roi_width,
                extract_radius_deg=radius,
                emin_mev=emin,
                emax_mev=emax,
                evclass=evclass,
                evtype=evtype,
                enabled=target.enabled,
                glon_deg=target.glon_deg,
                glat_deg=target.glat_deg,
                notes=target.notes,
                meta=dict(target.meta),
            )

        assert target.catalog_source is not None
        cat_spec = target.catalog or self.data.default_catalog
        if not cat_spec:
            raise ValueError(
                f"Target {tid!r} requires a catalog to look up {target.catalog_source!r}."
            )
        match = lookup_catalog_source(target.catalog_source, cat_spec)
        return ResolvedTarget(
            id=tid,
            ra_deg=match.ra_deg,
            dec_deg=match.dec_deg,
            coord_source="catalog",
            roi_width_deg=roi_width,
            extract_radius_deg=radius,
            emin_mev=emin,
            emax_mev=emax,
            evclass=evclass,
            evtype=evtype,
            enabled=target.enabled,
            catalog_source=match.source_name,
            catalog_spec=match.catalog_spec,
            catalog_path=match.catalog_path,
            catalog_matched_column=match.matched_column,
            notes=target.notes,
            meta=dict(target.meta),
        )

    def resolve_targets(
        self,
        target_ids: Sequence[str] | None = None,
        *,
        include_disabled: bool = False,
    ) -> list[ResolvedTarget]:
        """Resolve all selected (or all) targets to concrete ICRS coordinates."""
        if include_disabled and not target_ids:
            specs = list(self.targets)
        else:
            specs = self.select_target_specs(target_ids)
        return [self.resolve_target(spec) for spec in specs]


def _section(raw: Mapping[str, Any], name: str, *, required: bool = True) -> Mapping[str, Any]:
    section = raw.get(name)
    if section is None:
        if required:
            raise ValueError(f"Missing [{name}] table in configuration.")
        return {}
    if not isinstance(section, Mapping):
        raise ValueError(f"Invalid [{name}] table in configuration.")
    return section


def load_config(path: str | Path) -> PrepConfig:
    """Load, parse, and strictly validate a ``prep.toml`` configuration file."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _check_unknown_keys(raw, _TOP_LEVEL_KEYS, "configuration root")
    if "schema_version" in raw:
        sv = _require_int(raw["schema_version"], "schema_version")
        if sv != 1:
            raise ValueError(f"Unsupported prep.toml schema_version={sv!r} (supported: 1).")

    data_raw = _section(raw, "data", required=True)
    _check_unknown_keys(data_raw, _DATA_KEYS, "[data]")
    default_cat = (
        _optional_str(data_raw["default_catalog"], "data.default_catalog")
        if "default_catalog" in data_raw
        else "4FGL-DR4"
    )
    data = DataConfig(
        weekly_dir=_resolve_path(
            _require_non_empty_str(data_raw.get("weekly_dir"), "data.weekly_dir")
        ),
        weekly_glob=_require_non_empty_str(
            data_raw.get("weekly_glob", "lat_photon_weekly_w*_p305_v001.fits"),
            "data.weekly_glob",
        ),
        spacecraft_file=_resolve_path(
            _require_non_empty_str(data_raw.get("spacecraft_file"), "data.spacecraft_file")
        ),
        copy_spacecraft=_require_bool(
            data_raw.get("copy_spacecraft", False), "data.copy_spacecraft"
        ),
        output_dir=_resolve_path(
            _require_non_empty_str(data_raw.get("output_dir", "./outputs"), "data.output_dir")
        ),
        default_catalog=default_cat,
    )

    sel_raw = _section(raw, "selection", required=False)
    _check_unknown_keys(sel_raw, _SELECTION_KEYS, "[selection]")
    selection = SelectionConfig(
        tmin=parse_time_spec(sel_raw.get("tmin", "auto")),
        tmax=parse_time_spec(sel_raw.get("tmax", "auto")),
        emin_mev=_require_float(sel_raw.get("emin_mev", 100.0), "selection.emin_mev"),
        emax_mev=_require_float(sel_raw.get("emax_mev", 1000000.0), "selection.emax_mev"),
        zmax_deg=_require_float(sel_raw.get("zmax_deg", 90.0), "selection.zmax_deg"),
        evclass=_require_int(sel_raw.get("evclass", 128), "selection.evclass"),
        evtype=_require_int(sel_raw.get("evtype", 3), "selection.evtype"),
        gtmktime_filter=_require_non_empty_str(
            sel_raw.get("gtmktime_filter", "(DATA_QUAL>0)&&(LAT_CONFIG==1)"),
            "selection.gtmktime_filter",
        ),
        roicut=_require_bool(sel_raw.get("roicut", False), "selection.roicut"),
        roi_width_deg=_require_float(
            sel_raw.get("roi_width_deg", 10.0), "selection.roi_width_deg"
        ),
        extract_radius_deg=(
            _require_float(sel_raw["extract_radius_deg"], "selection.extract_radius_deg")
            if "extract_radius_deg" in sel_raw
            else None
        ),
        extract_radius_margin_deg=_require_float(
            sel_raw.get("extract_radius_margin_deg", 2.0), "selection.extract_radius_margin_deg"
        ),
    )

    lt_raw = _section(raw, "ltcube", required=False)
    _check_unknown_keys(lt_raw, _LTCUBE_KEYS, "[ltcube]")
    reuse_raw = _optional_str(lt_raw.get("reuse_file"), "ltcube.reuse_file")
    ltcube = LtcubeConfig(
        enabled=_require_bool(lt_raw.get("enabled", True), "ltcube.enabled"),
        reuse_file=_resolve_path(reuse_raw) if reuse_raw is not None else None,
        verify_reuse_header=_require_bool(
            lt_raw.get("verify_reuse_header", True), "ltcube.verify_reuse_header"
        ),
        use_time_bins=_require_bool(lt_raw.get("use_time_bins", True), "ltcube.use_time_bins"),
        time_bin_days=_require_float(lt_raw.get("time_bin_days", 182.625), "ltcube.time_bin_days"),
        time_bin_edges=_parse_time_bin_edges(lt_raw.get("time_bin_edges")),
        merge_time_bins=_require_bool(
            lt_raw.get("merge_time_bins", True), "ltcube.merge_time_bins"
        ),
        dcostheta=_require_float(lt_raw.get("dcostheta", 0.025), "ltcube.dcostheta"),
        sky_binsz_deg=_require_float(lt_raw.get("sky_binsz_deg", 1.0), "ltcube.sky_binsz_deg"),
        phibins=_require_int(lt_raw.get("phibins", 0), "ltcube.phibins"),
    )

    rt_raw = _section(raw, "runtime", required=False)
    _check_unknown_keys(rt_raw, _RUNTIME_KEYS, "[runtime]")
    runtime = RuntimeConfig(
        n_workers=_require_int(rt_raw.get("n_workers", 4), "runtime.n_workers"),
        chatter=_require_int(rt_raw.get("chatter", 2), "runtime.chatter"),
        keep_gtselect_files=_require_bool(
            rt_raw.get("keep_gtselect_files", False), "runtime.keep_gtselect_files"
        ),
    )

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise ValueError("Missing or invalid [[targets]] list in configuration.")

    targets: list[TargetSpec] = []
    for idx, item in enumerate(targets_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"targets[{idx}] must be a TOML table.")
        _check_unknown_keys(item, _TARGET_KEYS, f"targets[{idx}]")
        meta_raw = item.get("meta", {})
        if not isinstance(meta_raw, Mapping):
            raise ValueError(f"targets[{idx}].meta must be a TOML table.")

        targets.append(
            TargetSpec(
                id=_optional_str(item.get("id"), f"targets[{idx}].id"),
                ra_deg=(
                    _require_float(item["ra_deg"], f"targets[{idx}].ra_deg")
                    if "ra_deg" in item
                    else None
                ),
                dec_deg=(
                    _require_float(item["dec_deg"], f"targets[{idx}].dec_deg")
                    if "dec_deg" in item
                    else None
                ),
                glon_deg=(
                    _require_float(item["glon_deg"], f"targets[{idx}].glon_deg")
                    if "glon_deg" in item
                    else None
                ),
                glat_deg=(
                    _require_float(item["glat_deg"], f"targets[{idx}].glat_deg")
                    if "glat_deg" in item
                    else None
                ),
                catalog_source=_optional_str(
                    item.get("catalog_source"), f"targets[{idx}].catalog_source"
                ),
                catalog=_optional_str(item.get("catalog"), f"targets[{idx}].catalog"),
                enabled=_require_bool(item.get("enabled", True), f"targets[{idx}].enabled"),
                notes=_optional_str(item.get("notes"), f"targets[{idx}].notes") or "",
                meta=dict(meta_raw),
                roi_width_deg=(
                    _require_float(item["roi_width_deg"], f"targets[{idx}].roi_width_deg")
                    if "roi_width_deg" in item
                    else None
                ),
                extract_radius_deg=(
                    _require_float(
                        item["extract_radius_deg"], f"targets[{idx}].extract_radius_deg"
                    )
                    if "extract_radius_deg" in item
                    else None
                ),
                emin_mev=(
                    _require_float(item["emin_mev"], f"targets[{idx}].emin_mev")
                    if "emin_mev" in item
                    else None
                ),
                emax_mev=(
                    _require_float(item["emax_mev"], f"targets[{idx}].emax_mev")
                    if "emax_mev" in item
                    else None
                ),
                evclass=(
                    _require_int(item["evclass"], f"targets[{idx}].evclass")
                    if "evclass" in item
                    else None
                ),
                evtype=(
                    _require_int(item["evtype"], f"targets[{idx}].evtype")
                    if "evtype" in item
                    else None
                ),
            )
        )

    config = PrepConfig(
        data=data,
        selection=selection,
        ltcube=ltcube,
        runtime=runtime,
        targets=tuple(targets),
        config_path=config_path,
    )
    config.validate()
    return config


def apply_cli_overrides(
    config: PrepConfig,
    *,
    scfile: str | Path | None = None,
    copy_spacecraft: bool | None = None,
    n_workers: int | None = None,
    output_dir: str | Path | None = None,
    reuse_ltcube: str | Path | None = None,
    ltcube_enabled: bool | None = None,
    use_time_bins: bool | None = None,
) -> PrepConfig:
    """Return a validated copy of ``config`` with non-None CLI overrides applied."""
    data = config.data
    if scfile is not None:
        data = replace(data, spacecraft_file=_resolve_path(scfile))
    if copy_spacecraft is not None:
        data = replace(data, copy_spacecraft=copy_spacecraft)
    if output_dir is not None:
        data = replace(data, output_dir=_resolve_path(output_dir))

    ltcube = config.ltcube
    if reuse_ltcube is not None:
        ltcube = replace(ltcube, enabled=True, reuse_file=_resolve_path(reuse_ltcube))
    if ltcube_enabled is not None:
        ltcube = replace(ltcube, enabled=ltcube_enabled)
    if use_time_bins is not None:
        ltcube = replace(ltcube, use_time_bins=use_time_bins)

    runtime = config.runtime
    if n_workers is not None:
        runtime = replace(runtime, n_workers=n_workers)

    updated = replace(config, data=data, ltcube=ltcube, runtime=runtime)
    updated.validate()
    return updated
