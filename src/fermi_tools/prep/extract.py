"""Layer 2: Per-target ``gtselect`` -> ``gtmktime`` tracked in ``targets/<id>/manifest.json``."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from trackyou import FileSpec, LockContentionError, Manifest, Tracker

from .. import __version__
from ..gt import gtmktime, gtselect
from ..parallel import run_parallel
from ..time import met_to_utc
from .config import PrepConfig, ResolvedTarget
from .contracts import write_target_contract
from .stage import prep_dir_for, stage_inputs


def target_dir_for(output_dir: Path | str, target_id: str) -> Path:
    return prep_dir_for(output_dir) / "targets" / target_id


def extract_manifest_path_for(output_dir: Path | str, target_id: str) -> Path:
    return target_dir_for(output_dir, target_id) / "manifest.json"


def extract_target(
    config: PrepConfig,
    target: ResolvedTarget,
    stage_manifest: Manifest,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> Manifest:
    """Run ``gtselect`` + ``gtmktime`` for one resolved target and return its Manifest."""
    from astropy.io import fits

    output_dir = config.output_dir
    target_dir = target_dir_for(output_dir, target.id)
    ev_gti = (target_dir / f"{target.id}_ev_gti.fits").resolve()
    ev_sel = (target_dir / f"{target.id}_ev_sel.fits").resolve()
    logs_dir = target_dir / "logs"

    photon_list = stage_manifest.resolve_path(stage_manifest.products["photon_list"])
    spacecraft = stage_manifest.resolve_path(stage_manifest.products["spacecraft"])
    tstart = float(stage_manifest.summary["tstart_met"])
    tend = float(stage_manifest.summary["tend_met"])
    weekly_fp = str(stage_manifest.summary["weekly_fingerprint"])
    sel = config.selection
    keep_sel = config.runtime.keep_gtselect_files

    metadata: dict[str, object] = {
        "stage": "prep.extract",
        "target_id": target.id,
        "coord_source": target.coord_source,
        "package_version": __version__,
    }
    if target.catalog_source is not None:
        metadata["catalog_source"] = target.catalog_source
    if target.catalog_spec is not None:
        metadata["catalog_spec"] = target.catalog_spec
    if target.catalog_path is not None:
        metadata["catalog_path"] = str(target.catalog_path)
    if target.catalog_matched_column is not None:
        metadata["catalog_matched_column"] = target.catalog_matched_column
    if target.meta:
        metadata["meta"] = dict(target.meta)

    params = {
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "roi_width_deg": target.roi_width_deg,
        "extract_radius_deg": target.extract_radius_deg,
        "emin_mev": target.emin_mev,
        "emax_mev": target.emax_mev,
        "tstart_met": tstart,
        "tend_met": tend,
        "zmax_deg": sel.zmax_deg,
        "evclass": target.evclass,
        "evtype": target.evtype,
        "gtmktime_filter": sel.gtmktime_filter,
        "roicut": sel.roicut,
        "keep_gtselect_files": keep_sel,
        "weekly_fingerprint": weekly_fp,
    }
    outputs: dict[str, FileSpec] = {"evfile": FileSpec(ev_gti, check="size_mtime")}
    if keep_sel:
        outputs["evfile_gtselect"] = FileSpec(ev_sel, check="size_mtime")

    with Tracker(
        extract_manifest_path_for(output_dir, target.id),
        name=f"prep:extract:{target.id}",
        workspace=output_dir,
        metadata=metadata,
        file_check="hybrid",
        float_tol={"tstart_met": 1e-6, "tend_met": 1e-6, "ra_deg": 1e-7, "dec_deg": 1e-7},
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        with tracker.step(
            "extract",
            params=params,
            inputs={
                "photon_list": FileSpec(photon_list, check="hybrid"),
                "spacecraft": FileSpec(spacecraft, check="size_mtime"),
            },
            outputs=outputs,
            version="1",
        ) as step:
            if step.should_run:
                tmp_sel = (
                    step.temp_path(ev_sel)
                    if keep_sel
                    else target_dir / f".{target.id}_ev_sel.{os.getpid()}.tmp.fits"
                )
                tmp_gti = step.temp_path(ev_gti)
                try:
                    gtselect(
                        f"@{photon_list}",
                        tmp_sel,
                        ra=target.ra_deg,
                        dec=target.dec_deg,
                        rad=target.extract_radius_deg,
                        tmin=tstart,
                        tmax=tend,
                        emin=target.emin_mev,
                        emax=target.emax_mev,
                        zmax=sel.zmax_deg,
                        evclass=target.evclass,
                        evtype=target.evtype,
                        chatter=config.runtime.chatter,
                        log_path=logs_dir / "gtselect.log",
                        step=step,
                    )
                    gtmktime(
                        tmp_sel,
                        spacecraft,
                        tmp_gti,
                        gtmktime_filter=sel.gtmktime_filter,
                        roicut=sel.roicut,
                        chatter=config.runtime.chatter,
                        log_path=logs_dir / "gtmktime.log",
                        step=step,
                    )
                    n_events = int(fits.getval(tmp_gti, "NAXIS2", extname="EVENTS"))
                    step.set_result(
                        {
                            "n_events": n_events,
                            "ra_deg": target.ra_deg,
                            "dec_deg": target.dec_deg,
                            "tstart_met": tstart,
                            "tend_met": tend,
                            "tstart_utc": met_to_utc(tstart),
                            "tend_utc": met_to_utc(tend),
                        }
                    )
                finally:
                    if not keep_sel:
                        tmp_sel.unlink(missing_ok=True)

        res = step.result if isinstance(step.result, dict) else {}
        products: dict[str, Path] = {"evfile": ev_gti, "spacecraft": spacecraft}
        if keep_sel:
            products["evfile_gtselect"] = ev_sel

        manifest = tracker.finish(
            products=products,
            summary={
                "target_id": target.id,
                "ra_deg": target.ra_deg,
                "dec_deg": target.dec_deg,
                "coord_source": target.coord_source,
                "n_events": res.get("n_events"),
                "tstart_met": tstart,
                "tend_met": tend,
                "roicut": sel.roicut,
                **(
                    {"catalog_source": target.catalog_source}
                    if target.catalog_source is not None
                    else {}
                ),
            },
        )
        if not dry_run:
            write_target_contract(
                output_dir=output_dir,
                target_id=target.id,
                evfile=ev_gti,
                spacecraft=spacecraft,
                coord_source=target.coord_source,
                ra_deg=target.ra_deg,
                dec_deg=target.dec_deg,
                tmin_met=tstart,
                tmax_met=tend,
                emin_mev=target.emin_mev,
                emax_mev=target.emax_mev,
                zmax_deg=sel.zmax_deg,
                evclass=target.evclass,
                evtype=target.evtype,
                gtmktime_filter=sel.gtmktime_filter,
                roicut=sel.roicut,
                roi_width_deg=target.roi_width_deg,
                extract_radius_deg=target.extract_radius_deg,
                n_events=res.get("n_events"),
                catalog_source=target.catalog_source,
                meta=target.meta,
            )
        return manifest


def run_extract(
    config: PrepConfig,
    *,
    target_ids: Sequence[str] | None = None,
    stage_manifest: Manifest | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Manifest]:
    """Run ``gtselect`` + ``gtmktime`` for all selected targets."""
    resolved_targets = config.resolve_targets(target_ids)
    staged = stage_manifest or stage_inputs(config, dry_run=dry_run, force=force)

    jobs = [
        (t.id, extract_target, (config, t, staged), {"dry_run": dry_run, "force": force})
        for t in resolved_targets
    ]
    manifests, errors = run_parallel(
        jobs,
        workers=1 if dry_run else config.runtime.n_workers,
        passthrough_errors=(LockContentionError,),
    )
    if errors:
        detail = "; ".join(f"{tid} ({type(exc).__name__}: {exc})" for tid, exc in errors.items())
        raise RuntimeError(
            f"Extraction failed for target(s): {detail}. "
            "Check each target's manifest.json and logs/."
        )
    return {t.id: manifests[t.id] for t in resolved_targets}
