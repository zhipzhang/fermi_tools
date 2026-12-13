"""Downstream loader for validated ``fermi_tools.prep`` outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trackyou import Manifest, ManifestNotReadyError

from .extract import extract_manifest_path_for
from .ltcube import ltcube_manifest_path_for
from .stage import prep_dir_for


@dataclass(frozen=True)
class PreparedTarget:
    """Validated ``prep`` deliverables for one target, ready for downstream analysis."""

    target_id: str
    evfile: Path
    scfile: Path
    ltcube: Path | None
    ra_deg: float
    dec_deg: float
    tmin_met: float
    tmax_met: float
    extract_manifest_path: Path
    ltcube_time_bins: dict[str, Path] = field(default_factory=dict)
    n_events: int | None = None
    ltcube_manifest_path: Path | None = None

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


def _resolve_spacecraft(
    extract_manifest: Manifest,
    output_dir: Path,
    fallback_scfile: Path | None,
) -> Path:
    raw_sc = extract_manifest.products.get("spacecraft")
    candidates: list[Path] = []
    if isinstance(raw_sc, str) and raw_sc.strip():
        candidates.append(extract_manifest.resolve_path(raw_sc))
        candidates.append(prep_dir_for(output_dir) / Path(raw_sc).name)
    if fallback_scfile is not None:
        candidates.append(fallback_scfile)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates) or "<none>"
    raise FileNotFoundError(f"Spacecraft FT2 file not found; checked: {searched}.")


def _verify_ltcube_compatibility(
    extract_m: Manifest,
    lt_m: Manifest,
    *,
    target_id: str,
    scfile: Path,
    tmin_met: float,
    tmax_met: float,
) -> None:
    """Ensure ltcube manifest matches target extraction window, cuts, and integrity."""
    issues = lt_m.verify_outputs()
    if issues:
        raise RuntimeError(
            f"Prep ltcube manifest {lt_m.manifest_path} has output integrity issue(s): "
            f"{'; '.join(issues)}"
        )

    mode = lt_m.summary.get("mode")
    if mode == "reuse":
        reuse_step = lt_m.steps.get("reuse_ltcube")
        reuse_rec = reuse_step.inputs.get("reuse_file") if reuse_step is not None else None
        if reuse_rec is None:
            raise ValueError(
                f"Prep ltcube manifest {lt_m.manifest_path} is missing tracked reuse_file input."
            )
        ok, reason = reuse_rec.matches_disk()
        if not ok:
            raise RuntimeError(
                f"Reused ltcube file no longer matches tracked fingerprint ({reason}): "
                f"{reuse_rec.path}"
            )

    lt_tmin = lt_m.summary.get("tstart_met")
    lt_tmax = lt_m.summary.get("tend_met")
    if not _is_finite_number(lt_tmin) or not _is_finite_number(lt_tmax):
        raise ValueError(
            f"Prep ltcube manifest {lt_m.manifest_path} is missing valid tstart_met/tend_met."
        )
    if abs(float(lt_tmin) - tmin_met) > 1e-6 or abs(float(lt_tmax) - tmax_met) > 1e-6:
        raise ValueError(
            f"Incompatible ltcube time window [{lt_tmin}, {lt_tmax}] for target {target_id!r} "
            f"(extract window is [{tmin_met}, {tmax_met}])."
        )

    ext_params = extract_m.steps["extract"].params
    ext_zmax = ext_params.get("zmax_deg")
    lt_zmax = lt_m.summary.get("zmax_deg")
    if _is_finite_number(ext_zmax) and _is_finite_number(lt_zmax):
        if abs(float(ext_zmax) - float(lt_zmax)) > 1e-6:
            raise ValueError(
                f"Incompatible ltcube zmax_deg ({lt_zmax}) for target {target_id!r} "
                f"(extract zmax_deg is {ext_zmax})."
            )

    ext_filter = ext_params.get("gtmktime_filter")
    lt_filter = lt_m.summary.get("gtmktime_filter")
    if ext_filter is not None and lt_filter is not None and ext_filter != lt_filter:
        raise ValueError(
            f"Incompatible ltcube gtmktime_filter ({lt_filter!r}) for target {target_id!r} "
            f"(extract gtmktime_filter is {ext_filter!r})."
        )

    if mode in {"single", "time_bins"}:
        if ext_params.get("roicut") is not False:
            raise ValueError(
                f"Target {target_id!r} was extracted with roicut={ext_params.get('roicut')!r}, "
                "which is incompatible with a shared all-sky built ltcube."
            )
        lt_sc_raw = lt_m.products.get("spacecraft")
        if isinstance(lt_sc_raw, str) and lt_sc_raw.strip():
            lt_sc = lt_m.resolve_path(lt_sc_raw).resolve()
            if lt_sc != scfile and lt_sc.name != scfile.name:
                raise ValueError(
                    f"Incompatible ltcube spacecraft ({lt_sc}) for target {target_id!r} "
                    f"(extract spacecraft is {scfile})."
                )


def load_prepared_target(
    output_dir: Path | str,
    target_id: str,
    *,
    require_ltcube: bool = True,
    fallback_scfile: Path | str | None = None,
) -> PreparedTarget:
    """Load and verify ``prep`` extract (and optional/required ltcube) manifests for a target."""
    out_root = Path(output_dir).expanduser().resolve()
    fallback_sc = Path(fallback_scfile).expanduser().resolve() if fallback_scfile else None

    extract_path = extract_manifest_path_for(out_root, target_id)
    if not extract_path.is_file():
        raise FileNotFoundError(
            f"Prep extract manifest not found for {target_id!r}: {extract_path}"
        )
    try:
        extract_m = Manifest.load(extract_path, workspace=out_root, require_ready=True)
    except ManifestNotReadyError as exc:
        raise RuntimeError(f"Prep extract manifest for {target_id!r} is not ready: {exc}") from exc

    ext_issues = extract_m.verify_outputs()
    if ext_issues:
        raise RuntimeError(
            f"Prep extract manifest for {target_id!r} has output integrity issue(s): "
            f"{'; '.join(ext_issues)}"
        )

    ev_raw = extract_m.products.get("evfile")
    if not isinstance(ev_raw, str) or not ev_raw.strip():
        raise ValueError(f"Prep extract manifest is missing products.evfile: {extract_path}")
    evfile = extract_m.resolve_path(ev_raw)
    if not evfile.is_file():
        raise FileNotFoundError(f"Prepared event file not found for {target_id!r}: {evfile}")

    scfile = _resolve_spacecraft(extract_m, out_root, fallback_sc)

    tmin = extract_m.summary.get("tstart_met")
    tmax = extract_m.summary.get("tend_met")
    if not _is_finite_number(tmin) or not _is_finite_number(tmax) or float(tmin) >= float(tmax):
        raise ValueError(
            f"Invalid prep time window for {target_id!r}: tstart={tmin!r}, tend={tmax!r}."
        )
    ra = extract_m.summary.get("ra_deg")
    dec = extract_m.summary.get("dec_deg")
    if not _is_finite_number(ra) or not _is_finite_number(dec):
        raise ValueError(
            f"Invalid or missing target coordinates in {extract_path}: ra={ra!r}, dec={dec!r}."
        )
    ra_deg = float(ra)
    dec_deg = float(dec)
    if not (0.0 <= ra_deg <= 360.0) or not (-90.0 <= dec_deg <= 90.0):
        raise ValueError(
            f"Out-of-range coordinates in {extract_path}: ra={ra_deg!r}, dec={dec_deg!r}."
        )

    raw_nev = extract_m.summary.get("n_events")
    n_events = int(raw_nev) if isinstance(raw_nev, int) and not isinstance(raw_nev, bool) else None

    ltcube_path = ltcube_manifest_path_for(out_root)
    ltcube_file: Path | None = None
    ltcube_bins: dict[str, Path] = {}
    lt_manifest_used: Path | None = None

    if ltcube_path.is_file():
        try:
            lt_m = Manifest.load(ltcube_path, workspace=out_root, require_ready=True)
        except ManifestNotReadyError as exc:
            if require_ltcube:
                raise RuntimeError(f"Prep ltcube manifest is not ready: {exc}") from exc
            lt_m = None

        if lt_m is not None:
            _verify_ltcube_compatibility(
                extract_m,
                lt_m,
                target_id=target_id,
                scfile=scfile,
                tmin_met=float(tmin),
                tmax_met=float(tmax),
            )
            lt_manifest_used = ltcube_path
            lt_raw = lt_m.products.get("full_ltcube")
            if isinstance(lt_raw, str) and lt_raw.strip():
                cand = lt_m.resolve_path(lt_raw)
                if not cand.is_file():
                    raise FileNotFoundError(f"Prepared full livetime cube not found: {cand}")
                ltcube_file = cand
            bins_raw = lt_m.products.get("time_bins")
            if isinstance(bins_raw, dict):
                for bid, raw_path in bins_raw.items():
                    if isinstance(raw_path, str) and raw_path.strip():
                        bpath = lt_m.resolve_path(raw_path)
                        if not bpath.is_file():
                            raise FileNotFoundError(
                                f"Prepared time-bin livetime cube {bid!r} not found: {bpath}"
                            )
                        ltcube_bins[str(bid)] = bpath

    if require_ltcube and ltcube_file is None:
        if not ltcube_path.is_file():
            raise FileNotFoundError(f"Prep ltcube manifest not found: {ltcube_path}")
        raise ValueError(
            f"Prep ltcube manifest {ltcube_path} does not provide 'full_ltcube' "
            "(check ltcube.merge_time_bins)."
        )

    return PreparedTarget(
        target_id=target_id,
        evfile=evfile,
        scfile=scfile,
        ltcube=ltcube_file,
        ltcube_time_bins=ltcube_bins,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        tmin_met=float(tmin),
        tmax_met=float(tmax),
        n_events=n_events,
        extract_manifest_path=extract_path,
        ltcube_manifest_path=lt_manifest_used,
    )
