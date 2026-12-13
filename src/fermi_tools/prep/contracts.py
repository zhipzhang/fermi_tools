"""Minimal, stable Stage 1 deliverable contracts (``target.json`` and ``ltcube.json``).

Unlike ``trackyou``'s ``manifest.json`` (which records execution provenance, command
history, and ``mtime``-based cache fingerprints for incremental reruns), these small
JSON files define the public, machine-portable contract consumed by downstream
analysis packages.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import __version__
from ..time import met_to_utc
from .stage import prep_dir_for

CONTRACT_SCHEMA_VERSION = 1
TARGET_CONTRACT_KIND = "fermi_tools.prep.target"
LTCUBE_CONTRACT_KIND = "fermi_tools.prep.ltcube"
TARGET_CONTRACT_FILENAME = "target.json"
LTCUBE_CONTRACT_FILENAME = "ltcube.json"


def target_contract_path_for(output_dir: Path | str, target_id: str) -> Path:
    """Return the path to a target's Stage 1 deliverable contract (``target.json``)."""
    return prep_dir_for(output_dir) / "targets" / target_id / TARGET_CONTRACT_FILENAME


def ltcube_contract_path_for(output_dir: Path | str) -> Path:
    """Return the path to the shared livetime cube deliverable contract (``ltcube.json``)."""
    return prep_dir_for(output_dir) / "ltcube" / LTCUBE_CONTRACT_FILENAME


def _portable_path_str(file_path: Path, *, base_dir: Path, workspace: Path) -> str:
    resolved_file = file_path.expanduser().resolve()
    resolved_base = base_dir.expanduser().resolve()
    resolved_ws = workspace.expanduser().resolve()
    try:
        resolved_file.relative_to(resolved_ws)
    except ValueError:
        return resolved_file.as_posix()
    rel = os.path.relpath(resolved_file, resolved_base)
    return Path(rel).as_posix()


def make_file_entry(
    file_path: Path | str,
    *,
    base_dir: Path,
    workspace: Path,
) -> dict[str, Any]:
    """Build a portable file descriptor with ``path``, ``basename``, and ``size_bytes``."""
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Deliverable file not found on disk: {resolved}")
    return {
        "path": _portable_path_str(resolved, base_dir=base_dir, workspace=workspace),
        "basename": resolved.name,
        "size_bytes": int(resolved.stat().st_size),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_target_contract(
    *,
    output_dir: Path | str,
    target_id: str,
    evfile: Path | str,
    spacecraft: Path | str,
    coord_source: str,
    ra_deg: float,
    dec_deg: float,
    tmin_met: float,
    tmax_met: float,
    emin_mev: float,
    emax_mev: float,
    zmax_deg: float,
    evclass: int,
    evtype: int,
    gtmktime_filter: str,
    roicut: bool,
    roi_width_deg: float,
    extract_radius_deg: float,
    n_events: int | None = None,
    catalog_source: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``targets/<target_id>/target.json``."""
    out_root = Path(output_dir).expanduser().resolve()
    contract_path = target_contract_path_for(out_root, target_id)
    base_dir = contract_path.parent

    payload: dict[str, Any] = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "kind": TARGET_CONTRACT_KIND,
        "produced_by": __version__,
        "target_id": target_id,
        "coord_source": coord_source,
        "catalog_source": catalog_source,
        "n_events": n_events,
        "files": {
            "evfile": make_file_entry(evfile, base_dir=base_dir, workspace=out_root),
            "spacecraft": make_file_entry(spacecraft, base_dir=base_dir, workspace=out_root),
        },
        "selection": {
            "ra_deg": float(ra_deg),
            "dec_deg": float(dec_deg),
            "tmin_met": float(tmin_met),
            "tmax_met": float(tmax_met),
            "tmin_utc": met_to_utc(float(tmin_met)),
            "tmax_utc": met_to_utc(float(tmax_met)),
            "emin_mev": float(emin_mev),
            "emax_mev": float(emax_mev),
            "zmax_deg": float(zmax_deg),
            "evclass": int(evclass),
            "evtype": int(evtype),
            "gtmktime_filter": str(gtmktime_filter),
            "roicut": bool(roicut),
            "roi_width_deg": float(roi_width_deg),
            "extract_radius_deg": float(extract_radius_deg),
        },
    }
    if meta:
        payload["meta"] = dict(meta)

    return _atomic_write_json(contract_path, payload)


def write_ltcube_contract(
    *,
    output_dir: Path | str,
    mode: str,
    spacecraft: Path | str,
    tmin_met: float,
    tmax_met: float,
    zmax_deg: float,
    gtmktime_filter: str,
    roicut: bool,
    full_ltcube: Path | str | None = None,
    time_bins: Mapping[str, Path | str] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``ltcube/ltcube.json``."""
    out_root = Path(output_dir).expanduser().resolve()
    contract_path = ltcube_contract_path_for(out_root)
    base_dir = contract_path.parent

    bins_entries: dict[str, dict[str, Any]] = {}
    if time_bins:
        for bid, bpath in time_bins.items():
            bins_entries[str(bid)] = make_file_entry(bpath, base_dir=base_dir, workspace=out_root)

    payload: dict[str, Any] = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "kind": LTCUBE_CONTRACT_KIND,
        "produced_by": __version__,
        "mode": str(mode),
        "files": {
            "full_ltcube": (
                make_file_entry(full_ltcube, base_dir=base_dir, workspace=out_root)
                if full_ltcube is not None
                else None
            ),
            "time_bins": bins_entries,
            "spacecraft": make_file_entry(spacecraft, base_dir=base_dir, workspace=out_root),
        },
        "selection": {
            "tmin_met": float(tmin_met),
            "tmax_met": float(tmax_met),
            "zmax_deg": float(zmax_deg),
            "gtmktime_filter": str(gtmktime_filter),
            "roicut": bool(roicut),
        },
        "grid": dict(grid) if grid is not None else None,
    }
    return _atomic_write_json(contract_path, payload)


def _read_contract_json(path: Path, *, expected_kind: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt contract JSON at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Contract JSON at {path} must be a JSON object.")

    version = raw.get("schema_version")
    if isinstance(version, bool) or version != CONTRACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported contract schema_version={version!r} in {path} "
            f"(supported: {CONTRACT_SCHEMA_VERSION})."
        )
    kind = raw.get("kind")
    if kind != expected_kind:
        raise ValueError(
            f"Unexpected contract kind={kind!r} in {path} (expected {expected_kind!r})."
        )
    return raw


def read_target_contract(path: Path | str) -> dict[str, Any]:
    """Load and validate header fields of a ``target.json`` deliverable contract."""
    return _read_contract_json(Path(path), expected_kind=TARGET_CONTRACT_KIND)


def read_ltcube_contract(path: Path | str) -> dict[str, Any]:
    """Load and validate header fields of an ``ltcube.json`` deliverable contract."""
    return _read_contract_json(Path(path), expected_kind=LTCUBE_CONTRACT_KIND)
