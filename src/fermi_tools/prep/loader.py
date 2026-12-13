"""Public downstream loader for validated ``fermi_tools.prep`` deliverables.

Downstream analysis packages should treat :func:`load_prepared_target`,
:class:`PreparedTarget`, and :class:`PreparedSelection` as the sole stable Stage 1
integration boundary.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..time import met_to_utc
from .contracts import (
    ltcube_contract_path_for,
    read_ltcube_contract,
    read_target_contract,
    target_contract_path_for,
)
from .extract import extract_manifest_path_for
from .ltcube import ltcube_dir_for, ltcube_manifest_path_for
from .stage import prep_dir_for

DATA_DIRS_ENV_VAR = "FERMI_TOOLS_DATA_DIRS"


@dataclass(frozen=True)
class PreparedSelection:
    """Validated Stage 1 physical selection cuts applied to a prepared target."""

    ra_deg: float
    dec_deg: float
    tmin_met: float
    tmax_met: float
    tmin_utc: str
    tmax_utc: str
    emin_mev: float
    emax_mev: float
    zmax_deg: float
    evclass: int
    evtype: int
    gtmktime_filter: str
    roicut: bool
    roi_width_deg: float
    extract_radius_deg: float


@dataclass(frozen=True)
class PreparedTarget:
    """Validated Stage 1 deliverables for one target, ready for downstream analysis."""

    target_id: str
    evfile: Path
    scfile: Path
    ltcube: Path | None
    selection: PreparedSelection
    coord_source: str = "equatorial"
    catalog_source: str | None = None
    n_events: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    ltcube_mode: str | None = None
    ltcube_zmax_deg: float | None = None
    ltcube_time_bins: dict[str, Path] = field(default_factory=dict)
    target_contract_path: Path | None = None
    ltcube_contract_path: Path | None = None
    extract_manifest_path: Path | None = None
    ltcube_manifest_path: Path | None = None
    resolution_sources: dict[str, str] = field(default_factory=dict)

    @property
    def ra_deg(self) -> float:
        """Target right ascension in degrees (ICRS)."""
        return self.selection.ra_deg

    @property
    def dec_deg(self) -> float:
        """Target declination in degrees (ICRS)."""
        return self.selection.dec_deg

    @property
    def tmin_met(self) -> float:
        """Observation start time in Fermi MET seconds."""
        return self.selection.tmin_met

    @property
    def tmax_met(self) -> float:
        """Observation end time in Fermi MET seconds."""
        return self.selection.tmax_met

    def nearby_catalog_sources(
        self,
        radius_deg: float = 10.0,
        *,
        catalog: str | Path | Any = "4FGL-DR4",
        min_signif: float | None = None,
        only_extended: bool = False,
        max_sources: int | None = None,
    ) -> list[Any]:
        """Query nearby ``4FGL-DR4`` / ``FL16Y`` sources within ``radius_deg`` of this target."""
        from ..catalog import query_nearby_sources

        return query_nearby_sources(
            self.ra_deg,
            self.dec_deg,
            radius_deg,
            catalog=catalog,
            min_signif=min_signif,
            only_extended=only_extended,
            max_sources=max_sources,
        )


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _require_float(mapping: Mapping[str, Any], key: str, context: str) -> float:
    val = mapping.get(key)
    if not _is_finite_number(val):
        raise ValueError(f"Missing or invalid numeric field {key!r} in {context}: {val!r}.")
    return float(val)


def _require_int(mapping: Mapping[str, Any], key: str, context: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Missing or invalid integer field {key!r} in {context}: {val!r}.")
    return val


def _require_bool(mapping: Mapping[str, Any], key: str, context: str) -> bool:
    val = mapping.get(key)
    if not isinstance(val, bool):
        raise ValueError(f"Missing or invalid boolean field {key!r} in {context}: {val!r}.")
    return val


def _require_str(mapping: Mapping[str, Any], key: str, context: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid string field {key!r} in {context}: {val!r}.")
    return val


def _parse_env_data_dirs() -> list[Path]:
    raw = os.environ.get(DATA_DIRS_ENV_VAR, "").strip()
    if not raw:
        return []
    dirs: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            dirs.append(Path(cleaned).expanduser().resolve())
    return dirs


def _parse_file_entry(raw: Any, label: str, context: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Missing or invalid file entry {label!r} in {context}.")
    raw_path = raw.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"File entry {label!r} in {context} is missing a valid 'path'.")
    basename = raw.get("basename")
    if not isinstance(basename, str) or not basename.strip():
        basename = Path(raw_path).name
    size_bytes = raw.get("size_bytes")
    if size_bytes is not None and (
        isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0
    ):
        raise ValueError(
            f"File entry {label!r} in {context} has invalid size_bytes={size_bytes!r}."
        )
    return {"path": raw_path, "basename": basename, "size_bytes": size_bytes}


def _verify_file_size(path: Path, expected_size: int | None, *, label: str) -> None:
    if expected_size is None:
        return
    actual_size = int(path.stat().st_size)
    if actual_size != expected_size:
        raise RuntimeError(
            f"Deliverable {label!r} size mismatch for {path}: expected {expected_size} bytes, "
            f"got {actual_size} bytes (output integrity check failed)."
        )


def _resolve_file_entry(
    entry: Mapping[str, Any],
    *,
    label: str,
    base_dir: Path,
    prep_search_dirs: Sequence[Path],
    data_dirs: Sequence[Path],
    env_dirs: Sequence[Path],
    override: Path | None = None,
    fallback: Path | None = None,
    verify_size: bool = True,
) -> tuple[Path, str]:
    """Resolve one file via the 4-step deterministic chain and verify ``size_bytes``."""
    raw_path = str(entry["path"])
    basename = str(entry["basename"])
    expected_size: int | None = entry.get("size_bytes")

    # Step 1: Explicit file override
    if override is not None:
        cand = override.expanduser().resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Explicitly provided {label} file not found: {cand}")
        if verify_size:
            _verify_file_size(cand, expected_size, label=label)
        return cand, "override"

    # Step 2: Recorded contract path (relative to contract dir or absolute)
    recorded_path = Path(raw_path).expanduser()
    if not recorded_path.is_absolute():
        recorded_path = (base_dir / recorded_path).resolve()
    else:
        recorded_path = recorded_path.resolve()

    candidates: list[tuple[Path, str]] = [(recorded_path, "contract")]

    # Step 3: Conventional local prep directory locations (e.g. copy or symlink)
    for pdir in prep_search_dirs:
        candidates.append(((pdir / basename).resolve(), "prep_dir"))

    # Legacy fallback_scfile compatibility
    if fallback is not None:
        candidates.append((fallback.expanduser().resolve(), "fallback"))

    # Step 4: Explicitly declared data_dirs and FERMI_TOOLS_DATA_DIRS
    for ddir in data_dirs:
        candidates.append(((ddir / basename).resolve(), "data_dir"))
    for edir in env_dirs:
        candidates.append(((edir / basename).resolve(), "env"))

    seen: set[Path] = set()
    checked: list[Path] = []
    for cand, source in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        checked.append(cand)
        if cand.is_file():
            if verify_size:
                _verify_file_size(cand, expected_size, label=label)
            return cand, source

    size_hint = f" (expected {expected_size} bytes)" if expected_size is not None else ""
    checked_str = ", ".join(str(p) for p in checked)
    raise FileNotFoundError(
        f"Prepared {label} file {basename!r}{size_hint} not found at {recorded_path}. "
        f"Checked: {checked_str}. Place or symlink it under {prep_search_dirs[0]}, "
        f"pass data_dirs=[...], set {DATA_DIRS_ENV_VAR}, or pass an explicit file override."
    )


def _target_contract_from_legacy_manifest(
    manifest_path: Path,
    out_root: Path,
    target_id: str,
) -> dict[str, Any]:
    """Backward-compatibility adapter for pre-contract ``targets/<id>/manifest.json``."""
    from trackyou import Manifest, ManifestNotReadyError

    try:
        m = Manifest.load(manifest_path, workspace=out_root, require_ready=True)
    except ManifestNotReadyError as exc:
        raise RuntimeError(f"Prep extract manifest for {target_id!r} is not ready: {exc}") from exc

    step = m.steps.get("extract")
    if step is None:
        raise ValueError(f"Legacy extract manifest {manifest_path} is missing step 'extract'.")
    params = step.params

    ev_raw = m.products.get("evfile")
    sc_raw = m.products.get("spacecraft")
    if not isinstance(ev_raw, str) or not ev_raw.strip():
        raise ValueError(f"Prep extract manifest is missing products.evfile: {manifest_path}")
    if not isinstance(sc_raw, str) or not sc_raw.strip():
        raise ValueError(f"Prep extract manifest is missing products.spacecraft: {manifest_path}")

    ev_rec = step.outputs.get("evfile")
    sc_rec = step.inputs.get("spacecraft")

    tmin = float(m.summary.get("tstart_met", params.get("tstart_met")))
    tmax = float(m.summary.get("tend_met", params.get("tend_met")))
    ra = float(m.summary.get("ra_deg", params.get("ra_deg")))
    dec = float(m.summary.get("dec_deg", params.get("dec_deg")))
    raw_nev = m.summary.get("n_events")
    n_events = int(raw_nev) if isinstance(raw_nev, int) and not isinstance(raw_nev, bool) else None

    raw_meta = m.metadata.get("meta")
    meta_dict = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    return {
        "schema_version": 1,
        "kind": "fermi_tools.prep.target",
        "target_id": str(m.summary.get("target_id", target_id)),
        "coord_source": str(m.summary.get("coord_source", "equatorial")),
        "catalog_source": m.summary.get("catalog_source"),
        "n_events": n_events,
        "meta": meta_dict,
        "files": {
            "evfile": {
                "path": ev_raw,
                "basename": Path(ev_raw).name,
                "size_bytes": ev_rec.size_bytes if ev_rec is not None else None,
            },
            "spacecraft": {
                "path": sc_raw,
                "basename": Path(sc_raw).name,
                "size_bytes": sc_rec.size_bytes if sc_rec is not None else None,
            },
        },
        "selection": {
            "ra_deg": ra,
            "dec_deg": dec,
            "tmin_met": tmin,
            "tmax_met": tmax,
            "tmin_utc": met_to_utc(tmin),
            "tmax_utc": met_to_utc(tmax),
            "emin_mev": float(params["emin_mev"]),
            "emax_mev": float(params["emax_mev"]),
            "zmax_deg": float(params["zmax_deg"]),
            "evclass": int(params["evclass"]),
            "evtype": int(params["evtype"]),
            "gtmktime_filter": str(params["gtmktime_filter"]),
            "roicut": bool(params["roicut"]),
            "roi_width_deg": float(params["roi_width_deg"]),
            "extract_radius_deg": float(params["extract_radius_deg"]),
        },
    }


def _ltcube_contract_from_legacy_manifest(
    manifest_path: Path,
    out_root: Path,
) -> dict[str, Any]:
    """Backward-compatibility adapter for pre-contract ``ltcube/manifest.json``."""
    from trackyou import Manifest, ManifestNotReadyError

    try:
        m = Manifest.load(manifest_path, workspace=out_root, require_ready=True)
    except ManifestNotReadyError as exc:
        raise RuntimeError(f"Prep ltcube manifest is not ready: {exc}") from exc

    mode = str(m.summary.get("mode", ""))
    full_raw = m.products.get("full_ltcube")
    full_size: int | None = None
    if mode == "reuse":
        reuse_step = m.steps.get("reuse_ltcube")
        reuse_rec = reuse_step.inputs.get("reuse_file") if reuse_step is not None else None
        if reuse_rec is None:
            raise ValueError(
                f"Prep ltcube manifest {manifest_path} is missing tracked reuse_file input."
            )
        full_size = reuse_rec.size_bytes
    elif mode == "single":
        bstep = m.steps.get("build_ltcube")
        frec = bstep.outputs.get("full_ltcube") if bstep is not None else None
        full_size = frec.size_bytes if frec is not None else None
    elif mode == "time_bins":
        mstep = m.steps.get("merge_ltcube")
        frec = mstep.outputs.get("full_ltcube") if mstep is not None else None
        full_size = frec.size_bytes if frec is not None else None

    bins_entries: dict[str, dict[str, Any]] = {}
    bins_raw = m.products.get("time_bins")
    if isinstance(bins_raw, dict):
        for bid, raw_path in bins_raw.items():
            if isinstance(raw_path, str) and raw_path.strip():
                bstep = m.steps.get(f"time_bin:{bid}")
                brec = bstep.outputs.get("ltcube") if bstep is not None else None
                bins_entries[str(bid)] = {
                    "path": raw_path,
                    "basename": Path(raw_path).name,
                    "size_bytes": brec.size_bytes if brec is not None else None,
                }

    sc_raw = m.products.get("spacecraft")
    sc_entry: dict[str, Any] | None = None
    if isinstance(sc_raw, str) and sc_raw.strip():
        sc_size: int | None = None
        for step_id in ("build_ltcube",):
            st = m.steps.get(step_id)
            if st is not None and "spacecraft" in st.inputs:
                sc_size = st.inputs["spacecraft"].size_bytes
                break
        sc_entry = {
            "path": sc_raw,
            "basename": Path(sc_raw).name,
            "size_bytes": sc_size,
        }

    return {
        "schema_version": 1,
        "kind": "fermi_tools.prep.ltcube",
        "mode": mode,
        "files": {
            "full_ltcube": (
                {
                    "path": full_raw,
                    "basename": Path(full_raw).name,
                    "size_bytes": full_size,
                }
                if isinstance(full_raw, str) and full_raw.strip()
                else None
            ),
            "time_bins": bins_entries,
            "spacecraft": sc_entry,
        },
        "selection": {
            "tmin_met": m.summary.get("tstart_met"),
            "tmax_met": m.summary.get("tend_met"),
            "zmax_deg": m.summary.get("zmax_deg"),
            "gtmktime_filter": m.summary.get("gtmktime_filter"),
            "roicut": m.summary.get("roicut"),
        },
        "grid": None,
    }


def _parse_selection(raw_sel: Any, context: str) -> PreparedSelection:
    if not isinstance(raw_sel, Mapping):
        raise ValueError(f"Missing or invalid 'selection' object in {context}.")
    ra_deg = _require_float(raw_sel, "ra_deg", context)
    dec_deg = _require_float(raw_sel, "dec_deg", context)
    if not (0.0 <= ra_deg <= 360.0) or not (-90.0 <= dec_deg <= 90.0):
        raise ValueError(f"Out-of-range coordinates in {context}: ra={ra_deg!r}, dec={dec_deg!r}.")

    tmin_met = _require_float(raw_sel, "tmin_met", context)
    tmax_met = _require_float(raw_sel, "tmax_met", context)
    if tmin_met >= tmax_met:
        raise ValueError(
            f"Invalid time window in {context}: tmin_met={tmin_met!r}, tmax_met={tmax_met!r}."
        )
    emin_mev = _require_float(raw_sel, "emin_mev", context)
    emax_mev = _require_float(raw_sel, "emax_mev", context)
    if emin_mev <= 0.0 or emin_mev >= emax_mev:
        raise ValueError(
            f"Invalid energy bounds in {context}: emin_mev={emin_mev!r}, emax_mev={emax_mev!r}."
        )
    zmax_deg = _require_float(raw_sel, "zmax_deg", context)
    if not (0.0 < zmax_deg <= 180.0):
        raise ValueError(f"Invalid zmax_deg in {context}: {zmax_deg!r}.")

    evclass = _require_int(raw_sel, "evclass", context)
    evtype = _require_int(raw_sel, "evtype", context)
    gtmktime_filter = _require_str(raw_sel, "gtmktime_filter", context)
    roicut = _require_bool(raw_sel, "roicut", context)
    roi_width_deg = _require_float(raw_sel, "roi_width_deg", context)
    extract_radius_deg = _require_float(raw_sel, "extract_radius_deg", context)

    tmin_utc = raw_sel.get("tmin_utc")
    tmax_utc = raw_sel.get("tmax_utc")
    if not isinstance(tmin_utc, str) or not tmin_utc.strip():
        tmin_utc = met_to_utc(tmin_met)
    if not isinstance(tmax_utc, str) or not tmax_utc.strip():
        tmax_utc = met_to_utc(tmax_met)

    return PreparedSelection(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        tmin_met=tmin_met,
        tmax_met=tmax_met,
        tmin_utc=tmin_utc,
        tmax_utc=tmax_utc,
        emin_mev=emin_mev,
        emax_mev=emax_mev,
        zmax_deg=zmax_deg,
        evclass=evclass,
        evtype=evtype,
        gtmktime_filter=gtmktime_filter,
        roicut=roicut,
        roi_width_deg=roi_width_deg,
        extract_radius_deg=extract_radius_deg,
    )


def _verify_ltcube_compatibility(
    selection: PreparedSelection,
    lt_contract: Mapping[str, Any],
    *,
    target_id: str,
    scfile: Path,
    lt_context: str,
) -> tuple[str | None, float | None]:
    """Verify physical consistency between target selection and livetime cube contract."""
    lt_sel = lt_contract.get("selection")
    if not isinstance(lt_sel, Mapping):
        raise ValueError(f"Missing 'selection' object in {lt_context}.")

    lt_tmin = lt_sel.get("tmin_met")
    lt_tmax = lt_sel.get("tmax_met")
    if not _is_finite_number(lt_tmin) or not _is_finite_number(lt_tmax):
        raise ValueError(f"Prep ltcube contract {lt_context} is missing valid tmin_met/tmax_met.")
    if abs(float(lt_tmin) - selection.tmin_met) > 1e-6 or (
        abs(float(lt_tmax) - selection.tmax_met) > 1e-6
    ):
        raise ValueError(
            f"Incompatible ltcube time window [{lt_tmin}, {lt_tmax}] for target {target_id!r} "
            f"(extract window is [{selection.tmin_met}, {selection.tmax_met}])."
        )

    lt_zmax_raw = lt_sel.get("zmax_deg")
    lt_zmax = float(lt_zmax_raw) if _is_finite_number(lt_zmax_raw) else None
    if lt_zmax is not None and abs(lt_zmax - selection.zmax_deg) > 1e-6:
        raise ValueError(
            f"Incompatible ltcube zmax_deg ({lt_zmax}) for target {target_id!r} "
            f"(extract zmax_deg is {selection.zmax_deg})."
        )

    lt_filter = lt_sel.get("gtmktime_filter")
    if lt_filter is not None and lt_filter != selection.gtmktime_filter:
        raise ValueError(
            f"Incompatible ltcube gtmktime_filter ({lt_filter!r}) for target {target_id!r} "
            f"(extract gtmktime_filter is {selection.gtmktime_filter!r})."
        )

    mode = lt_contract.get("mode")
    mode_str = str(mode) if isinstance(mode, str) and mode.strip() else None
    if mode_str in {"single", "time_bins"}:
        if selection.roicut is not False:
            raise ValueError(
                f"Target {target_id!r} was extracted with roicut={selection.roicut!r}, "
                "which is incompatible with a shared all-sky built ltcube."
            )
        lt_files = lt_contract.get("files")
        lt_sc = lt_files.get("spacecraft") if isinstance(lt_files, Mapping) else None
        if isinstance(lt_sc, Mapping):
            lt_sc_base = lt_sc.get("basename") or Path(str(lt_sc.get("path", ""))).name
            lt_sc_size = lt_sc.get("size_bytes")
            if lt_sc_base and lt_sc_base != scfile.name:
                if lt_sc_size is None or int(scfile.stat().st_size) != int(lt_sc_size):
                    raise ValueError(
                        f"Incompatible ltcube spacecraft ({lt_sc_base!r}) for target "
                        f"{target_id!r} (extract spacecraft is {scfile})."
                    )

    return mode_str, lt_zmax


def load_prepared_target(
    output_dir: Path | str,
    target_id: str,
    *,
    require_ltcube: bool = True,
    data_dirs: Sequence[Path | str] = (),
    scfile: Path | str | None = None,
    ltcube: Path | str | None = None,
    verify_size: bool = True,
    fallback_scfile: Path | str | None = None,
) -> PreparedTarget:
    """Load and validate Stage 1 deliverables for ``target_id``.

    Reads ``targets/<target_id>/target.json`` (and ``ltcube/ltcube.json`` when
    present), automatically falling back to legacy ``manifest.json`` files for
    older prep directories.

    External files (spacecraft FT2 and reused livetime cubes) are resolved via a
    deterministic 4-step chain without any machine-specific mode flag:

    1. Explicit ``scfile`` / ``ltcube`` override
    2. Recorded path in ``target.json`` / ``ltcube.json``
    3. Local ``<output_dir>/prep/`` (and ``prep/ltcube/``)
    4. Explicit ``data_dirs`` and ``FERMI_TOOLS_DATA_DIRS`` environment variable

    When ``verify_size=True`` (the default), every resolved file's byte size is
    checked against the recorded ``size_bytes``.
    """
    out_root = Path(output_dir).expanduser().resolve()
    prep_dir = prep_dir_for(out_root)
    lt_dir = ltcube_dir_for(out_root)
    resolved_data_dirs = [Path(d).expanduser().resolve() for d in data_dirs]
    env_dirs = _parse_env_data_dirs()

    sc_override = Path(scfile).expanduser().resolve() if scfile is not None else None
    lt_override = Path(ltcube).expanduser().resolve() if ltcube is not None else None
    sc_fallback = (
        Path(fallback_scfile).expanduser().resolve() if fallback_scfile is not None else None
    )
    if sc_override is not None and sc_fallback is not None and sc_override != sc_fallback:
        raise ValueError("Pass either 'scfile' or 'fallback_scfile', not conflicting paths.")

    # 1) Load target contract (prefer target.json, fallback to legacy manifest.json)
    target_contract_file = target_contract_path_for(out_root, target_id)
    extract_manifest_file = extract_manifest_path_for(out_root, target_id)
    target_contract_used: Path | None = None
    extract_manifest_used: Path | None = (
        extract_manifest_file if extract_manifest_file.is_file() else None
    )

    if target_contract_file.is_file():
        target_data = read_target_contract(target_contract_file)
        target_base_dir = target_contract_file.parent
        target_context = str(target_contract_file)
        target_contract_used = target_contract_file
    elif extract_manifest_file.is_file():
        target_data = _target_contract_from_legacy_manifest(
            extract_manifest_file, out_root, target_id
        )
        target_base_dir = extract_manifest_file.parent
        target_context = str(extract_manifest_file)
    else:
        raise FileNotFoundError(
            f"Prepared target contract not found for {target_id!r}: expected "
            f"{target_contract_file} (or legacy {extract_manifest_file})."
        )

    files_raw = target_data.get("files")
    if not isinstance(files_raw, Mapping):
        raise ValueError(f"Missing or invalid 'files' object in {target_context}.")

    ev_entry = _parse_file_entry(files_raw.get("evfile"), "evfile", target_context)
    sc_entry = _parse_file_entry(files_raw.get("spacecraft"), "spacecraft", target_context)

    resolution_sources: dict[str, str] = {}
    evfile_path, ev_src = _resolve_file_entry(
        ev_entry,
        label="evfile",
        base_dir=target_base_dir,
        prep_search_dirs=(target_base_dir, prep_dir),
        data_dirs=resolved_data_dirs,
        env_dirs=env_dirs,
        verify_size=verify_size,
    )
    resolution_sources["evfile"] = ev_src

    scfile_path, sc_src = _resolve_file_entry(
        sc_entry,
        label="spacecraft",
        base_dir=target_base_dir,
        prep_search_dirs=(prep_dir,),
        data_dirs=resolved_data_dirs,
        env_dirs=env_dirs,
        override=sc_override,
        fallback=sc_fallback,
        verify_size=verify_size,
    )
    resolution_sources["spacecraft"] = sc_src

    selection = _parse_selection(target_data.get("selection"), target_context)

    raw_nev = target_data.get("n_events")
    n_events = int(raw_nev) if isinstance(raw_nev, int) and not isinstance(raw_nev, bool) else None
    coord_source = str(target_data.get("coord_source", "equatorial"))
    catalog_source = (
        str(target_data["catalog_source"])
        if isinstance(target_data.get("catalog_source"), str)
        and target_data["catalog_source"].strip()
        else None
    )
    meta = dict(target_data["meta"]) if isinstance(target_data.get("meta"), Mapping) else {}

    # 2) Load ltcube contract (prefer ltcube.json, fallback to legacy manifest.json)
    ltcube_contract_file = ltcube_contract_path_for(out_root)
    ltcube_manifest_file = ltcube_manifest_path_for(out_root)
    ltcube_contract_used: Path | None = None
    ltcube_manifest_used: Path | None = (
        ltcube_manifest_file if ltcube_manifest_file.is_file() else None
    )
    ltcube_file: Path | None = None
    ltcube_bins: dict[str, Path] = {}
    ltcube_mode: str | None = None
    ltcube_zmax: float | None = None

    lt_data: dict[str, Any] | None = None
    lt_base_dir = lt_dir
    lt_context = str(ltcube_contract_file)

    if ltcube_contract_file.is_file():
        lt_data = read_ltcube_contract(ltcube_contract_file)
        lt_base_dir = ltcube_contract_file.parent
        lt_context = str(ltcube_contract_file)
        ltcube_contract_used = ltcube_contract_file
    elif ltcube_manifest_file.is_file():
        try:
            lt_data = _ltcube_contract_from_legacy_manifest(ltcube_manifest_file, out_root)
            lt_base_dir = ltcube_manifest_file.parent
            lt_context = str(ltcube_manifest_file)
        except RuntimeError:
            if require_ltcube:
                raise
            lt_data = None

    if lt_data is not None:
        ltcube_mode, ltcube_zmax = _verify_ltcube_compatibility(
            selection,
            lt_data,
            target_id=target_id,
            scfile=scfile_path,
            lt_context=lt_context,
        )
        lt_files = lt_data.get("files")
        if not isinstance(lt_files, Mapping):
            raise ValueError(f"Missing or invalid 'files' object in {lt_context}.")

        full_raw = lt_files.get("full_ltcube")
        if full_raw is not None:
            full_entry = _parse_file_entry(full_raw, "full_ltcube", lt_context)
            ltcube_file, lt_src = _resolve_file_entry(
                full_entry,
                label="full_ltcube",
                base_dir=lt_base_dir,
                prep_search_dirs=(lt_dir, prep_dir),
                data_dirs=resolved_data_dirs,
                env_dirs=env_dirs,
                override=lt_override,
                verify_size=verify_size,
            )
            resolution_sources["ltcube"] = lt_src

        bins_raw = lt_files.get("time_bins")
        if isinstance(bins_raw, Mapping):
            for bid, raw_bentry in bins_raw.items():
                bentry = _parse_file_entry(raw_bentry, f"time_bins.{bid}", lt_context)
                bpath, bsrc = _resolve_file_entry(
                    bentry,
                    label=f"ltcube_time_bin:{bid}",
                    base_dir=lt_base_dir,
                    prep_search_dirs=(lt_dir, prep_dir),
                    data_dirs=resolved_data_dirs,
                    env_dirs=env_dirs,
                    verify_size=verify_size,
                )
                ltcube_bins[str(bid)] = bpath
                resolution_sources[f"ltcube_time_bin:{bid}"] = bsrc

    if require_ltcube and ltcube_file is None:
        if lt_data is None:
            raise FileNotFoundError(
                f"Prepared ltcube contract not found: expected {ltcube_contract_file} "
                f"(or legacy {ltcube_manifest_file})."
            )
        raise ValueError(
            f"Prepared ltcube contract {lt_context} does not provide 'full_ltcube' "
            "(check ltcube.merge_time_bins)."
        )

    return PreparedTarget(
        target_id=target_id,
        evfile=evfile_path,
        scfile=scfile_path,
        ltcube=ltcube_file,
        selection=selection,
        coord_source=coord_source,
        catalog_source=catalog_source,
        n_events=n_events,
        meta=meta,
        ltcube_mode=ltcube_mode,
        ltcube_zmax_deg=ltcube_zmax,
        ltcube_time_bins=ltcube_bins,
        target_contract_path=target_contract_used,
        ltcube_contract_path=ltcube_contract_used,
        extract_manifest_path=extract_manifest_used,
        ltcube_manifest_path=ltcube_manifest_used,
        resolution_sources=resolution_sources,
    )
