"""Layer 3: All-sky ``gtltcube`` (skip, reuse, single, or time-binned + ``gtltsum``)."""

from __future__ import annotations

import math
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from trackyou import CommandRecord, FileSpec, Manifest, ManifestError, Tracker, run_isolated_step

from .. import __version__
from ..gt import gtltcube, gtltsum, gtselect
from ..parallel import run_parallel
from ..time import SECONDS_PER_DAY, met_to_utc
from .config import PrepConfig
from .contracts import write_ltcube_contract
from .extract import extract_manifest_path_for
from .stage import prep_dir_for, stage_inputs

_DSS_TYPE_RE = re.compile(r"^DSTYP(\d+)$")


class TimeBin(NamedTuple):
    """Deterministic time window for one livetime cube time bin."""

    bin_id: str
    index: int
    tstart_met: float
    tend_met: float
    tstart_utc: str
    tend_utc: str
    is_full_window: bool


class _CommandCollector:
    """Lightweight worker-local recorder mirroring ``Step.record_command``."""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []

    def record_command(
        self,
        *,
        program: str,
        argv: Sequence[str],
        shell: str = "",
        returncode: int | None = None,
        log_file: Path | str | None = None,
        elapsed_seconds: float | None = None,
    ) -> None:
        self.commands.append(
            {
                "program": program,
                "argv": [str(a) for a in argv],
                "shell": shell,
                "returncode": returncode,
                "log_file": str(log_file) if log_file is not None else None,
                "elapsed_seconds": elapsed_seconds,
            }
        )


def ltcube_dir_for(output_dir: Path | str) -> Path:
    return prep_dir_for(output_dir) / "ltcube"


def ltcube_manifest_path_for(output_dir: Path | str) -> Path:
    return ltcube_dir_for(output_dir) / "manifest.json"


def plan_time_bins(
    tstart_met: float,
    tend_met: float,
    *,
    time_bin_days: float,
    time_bin_edges: Sequence[float] | None = None,
) -> list[TimeBin]:
    """Partition ``[tstart_met, tend_met]`` into deterministic time bins."""
    if tend_met <= tstart_met:
        raise ValueError(f"tend_met ({tend_met}) must be > tstart_met ({tstart_met}).")

    if time_bin_edges is not None:
        edges = [float(e) for e in time_bin_edges]
        if len(edges) < 2:
            raise ValueError("time_bin_edges must contain at least 2 timestamps.")
        for prev, curr in zip(edges, edges[1:], strict=False):
            if not math.isfinite(prev) or not math.isfinite(curr) or curr <= prev:
                raise ValueError("time_bin_edges must be finite and strictly increasing.")
        if abs(edges[0] - tstart_met) > 1e-3 or abs(edges[-1] - tend_met) > 1e-3:
            raise ValueError(
                f"ltcube.time_bin_edges [{edges[0]}, {edges[-1]}] must exactly span the "
                f"observation window [{tstart_met}, {tend_met}] (within 1 ms tolerance)."
            )
        return [
            TimeBin(
                bin_id=f"t{idx:03d}",
                index=idx,
                tstart_met=b_start,
                tend_met=b_end,
                tstart_utc=met_to_utc(b_start),
                tend_utc=met_to_utc(b_end),
                is_full_window=True,
            )
            for idx, (b_start, b_end) in enumerate(zip(edges, edges[1:], strict=False))
        ]

    if time_bin_days <= 0.0:
        raise ValueError(f"time_bin_days must be > 0, got {time_bin_days!r}.")

    bin_sec = time_bin_days * SECONDS_PER_DAY
    bins: list[TimeBin] = []
    idx = 0
    while (b_start := tstart_met + idx * bin_sec) < tend_met - 1e-6:
        raw_end = tstart_met + (idx + 1) * bin_sec
        b_end = tend_met if raw_end >= tend_met - 1e-6 else raw_end
        bins.append(
            TimeBin(
                bin_id=f"t{idx:03d}",
                index=idx,
                tstart_met=b_start,
                tend_met=b_end,
                tstart_utc=met_to_utc(b_start),
                tend_utc=met_to_utc(b_end),
                is_full_window=(b_end - b_start) >= (bin_sec - 1e-6),
            )
        )
        idx += 1
    return bins


def _parse_header_float(header: Any, key: str) -> tuple[bool, float | None, str | None]:
    """Return ``(present, value, error)`` for a numeric FITS header keyword."""
    if key not in header:
        return False, None, None
    raw = header[key]
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return True, None, f"malformed {key}={raw!r}"
    if not math.isfinite(val):
        return True, None, f"non-finite {key}={raw!r}"
    return True, val, None


def _extract_dss_zmax(header: Any) -> tuple[bool, float | None, str | None]:
    """Parse maximum zenith angle from Fermitools DSS keywords (``DSTYPn``/``DSVALn``).

    Returns ``(found_keyword, zmax_deg, error_detail)``.
    """
    for key in header.keys():
        match = _DSS_TYPE_RE.match(str(key).strip().upper())
        if not match:
            continue
        dstyp = str(header[key]).strip().upper()
        if "ZENITH_ANGLE" not in dstyp:
            continue
        dsval_key = f"DSVAL{match.group(1)}"
        if dsval_key not in header:
            return True, None, f"missing {dsval_key} for {key}={header[key]!r}"
        raw_val = str(header[dsval_key]).strip()
        if ":" not in raw_val:
            return True, None, f"malformed {dsval_key}={raw_val!r}"
        lo_str, hi_str = raw_val.split(":", 1)
        try:
            lo = float(lo_str.strip())
            hi = float(hi_str.strip())
        except ValueError:
            return True, None, f"malformed {dsval_key}={raw_val!r}"
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            return True, None, f"invalid {dsval_key}={raw_val!r}"
        return True, hi, None
    return False, None, None


def inspect_ltcube_header(ltcube_path: Path) -> dict[str, Any]:
    """Read standard FITS headers (``EXPOSURE`` / primary) from an existing livetime cube."""
    from astropy.io import fits

    if not ltcube_path.is_file():
        raise FileNotFoundError(f"Reused ltcube file not found: {ltcube_path}")

    with fits.open(ltcube_path) as hdul:
        has_exposure = "EXPOSURE" in hdul
        headers = []
        if has_exposure:
            headers.append(hdul["EXPOSURE"].header)
        headers.append(hdul[0].header)

        tstart: float | None = None
        tstart_err: str | None = None
        tend: float | None = None
        tend_err: str | None = None
        zmax_deg: float | None = None
        zmax_err: str | None = None

        for hdr in headers:
            if tstart is None and tstart_err is None:
                present, val, err = _parse_header_float(hdr, "TSTART")
                if present:
                    tstart, tstart_err = val, err
            if tend is None and tend_err is None:
                present, val, err = _parse_header_float(hdr, "TSTOP")
                if present:
                    tend, tend_err = val, err
            if zmax_deg is None and zmax_err is None:
                found, val, err = _extract_dss_zmax(hdr)
                if found:
                    zmax_deg, zmax_err = val, err

    return {
        "has_exposure_hdu": has_exposure,
        "tstart_met": tstart,
        "tstart_error": tstart_err,
        "tend_met": tend,
        "tend_error": tend_err,
        "zmax_deg": zmax_deg,
        "zmax_error": zmax_err,
    }


def verify_reused_ltcube(
    ltcube_path: Path,
    *,
    tstart_met: float,
    tend_met: float,
    zmax_deg: float,
    time_tol_sec: float = 1.0,
    zmax_tol_deg: float = 1e-3,
) -> dict[str, Any]:
    """Strictly verify an existing livetime cube's FITS structure, time bounds, and zenith cut."""
    info = inspect_ltcube_header(ltcube_path)
    if not info["has_exposure_hdu"]:
        raise ValueError(
            f"Reused ltcube file {ltcube_path} does not contain an 'EXPOSURE' FITS extension."
        )
    if info["tstart_error"] is not None:
        raise ValueError(f"Reused ltcube {ltcube_path} has {info['tstart_error']}.")
    if info["tend_error"] is not None:
        raise ValueError(f"Reused ltcube {ltcube_path} has {info['tend_error']}.")
    if info["tstart_met"] is None or info["tend_met"] is None:
        raise ValueError(
            f"Reused ltcube {ltcube_path} is missing required TSTART/TSTOP FITS keywords "
            "(set ltcube.verify_reuse_header = false to bypass header checks)."
        )
    if abs(info["tstart_met"] - tstart_met) > time_tol_sec:
        raise ValueError(
            f"Reused ltcube {ltcube_path} TSTART ({info['tstart_met']}) does not match "
            f"configured tstart_met ({tstart_met})."
        )
    if abs(info["tend_met"] - tend_met) > time_tol_sec:
        raise ValueError(
            f"Reused ltcube {ltcube_path} TSTOP ({info['tend_met']}) does not match "
            f"configured tend_met ({tend_met})."
        )
    if info["zmax_error"] is not None:
        raise ValueError(
            f"Reused ltcube {ltcube_path} has invalid zenith DSS keyword: {info['zmax_error']}."
        )
    if info["zmax_deg"] is None:
        raise ValueError(
            f"Reused ltcube {ltcube_path} is missing ZENITH_ANGLE DSS keywords "
            "(set ltcube.verify_reuse_header = false to bypass header checks)."
        )
    if abs(info["zmax_deg"] - zmax_deg) > zmax_tol_deg:
        raise ValueError(
            f"Reused ltcube {ltcube_path} zenith cut ({info['zmax_deg']} deg) does not match "
            f"configured selection.zmax_deg ({zmax_deg} deg)."
        )
    return {
        "has_exposure_hdu": True,
        "tstart_met": info["tstart_met"],
        "tend_met": info["tend_met"],
        "zmax_deg": info["zmax_deg"],
        "header_verified": True,
    }


def resolve_gti_evfile(
    config: PrepConfig,
    stage_manifest: Manifest,
    *,
    gti_target_id: str | None = None,
) -> tuple[str, Path]:
    """Find a ready ``roicut=false`` target event file matching ``stage_manifest``."""
    output_dir = config.output_dir
    spacecraft = stage_manifest.resolve_path(stage_manifest.products["spacecraft"]).resolve()
    tstart = float(stage_manifest.summary["tstart_met"])
    tend = float(stage_manifest.summary["tend_met"])
    weekly_fp = str(stage_manifest.summary["weekly_fingerprint"])

    candidates = (
        [config.get_target_spec(gti_target_id)]
        if gti_target_id is not None
        else [t for t in config.targets if t.enabled]
    )
    reasons: list[str] = []

    for target in candidates:
        tid = target.effective_id
        mpath = extract_manifest_path_for(output_dir, tid)
        if not mpath.is_file():
            if gti_target_id is not None:
                reasons.append(f"{tid}: manifest not found")
            continue
        try:
            m = Manifest.load(mpath, workspace=output_dir, require_ready=True)
            step = m.steps["extract"]
            p = step.params
            if (
                abs(float(p["tstart_met"]) - tstart) > 1e-6
                or abs(float(p["tend_met"]) - tend) > 1e-6
            ):
                raise ValueError("time window mismatch")
            if p.get("weekly_fingerprint") != weekly_fp:
                raise ValueError("weekly_fingerprint mismatch")
            if p.get("gtmktime_filter") != config.selection.gtmktime_filter:
                raise ValueError("gtmktime_filter mismatch")
            if p.get("roicut") is not False:
                raise ValueError("roicut is not False")
            sc_rec = step.inputs["spacecraft"]
            if sc_rec.path.resolve() != spacecraft or not sc_rec.matches_disk()[0]:
                raise ValueError("spacecraft mismatch")
            ev_rec = step.outputs.get("evfile")
            if ev_rec is None:
                raise ValueError("missing tracked evfile output record")
            ev_ok, ev_reason = ev_rec.matches_disk()
            if not ev_ok:
                raise ValueError(f"event file fingerprint mismatch ({ev_reason})")
            ev_path = m.resolve_path(m.products["evfile"])
            if not ev_path.is_file():
                raise ValueError("event file missing on disk")
            return tid, ev_path
        except (ManifestError, KeyError, TypeError, ValueError) as exc:
            reasons.append(f"{tid}: {exc}")

    detail = f" ({'; '.join(reasons)})" if reasons else ""
    raise RuntimeError(
        f"No compatible completed target extraction found for global GTIs{detail}. "
        "Run 'fermi-tools prep extract' first."
    )


def _run_time_bin(
    time_bin: TimeBin,
    gti_evfile: Path,
    spacecraft: Path,
    ltcube_dir: Path,
    *,
    zmax_deg: float,
    dcostheta: float,
    sky_binsz_deg: float,
    phibins: int,
    chatter: int,
) -> dict[str, Any]:
    """Clip GTIs to one time bin with ``gtselect`` and compute its all-sky ``gtltcube``."""
    logs_dir = ltcube_dir / "logs"
    final_lt = (ltcube_dir / f"ltcube_{time_bin.bin_id}.fits").resolve()
    tmp_ev = (ltcube_dir / f".ev_{time_bin.bin_id}.{os.getpid()}.tmp.fits").resolve()
    tmp_lt = (ltcube_dir / f".ltcube_{time_bin.bin_id}.{os.getpid()}.tmp.fits").resolve()
    final_lt.parent.mkdir(parents=True, exist_ok=True)
    gtselect_log = logs_dir / f"gtselect_{time_bin.bin_id}.log"
    gtltcube_log = logs_dir / f"gtltcube_{time_bin.bin_id}.log"
    collector = _CommandCollector()

    try:
        gtselect(
            gti_evfile,
            tmp_ev,
            tmin=time_bin.tstart_met,
            tmax=time_bin.tend_met,
            chatter=chatter,
            log_path=gtselect_log,
            step=collector,
        )
        gtltcube(
            tmp_ev,
            spacecraft,
            tmp_lt,
            dcostheta=dcostheta,
            sky_binsz_deg=sky_binsz_deg,
            phibins=phibins,
            zmax=zmax_deg,
            chatter=chatter,
            log_path=gtltcube_log,
            step=collector,
        )
        os.replace(tmp_lt, final_lt)
        return {
            "bin_id": time_bin.bin_id,
            "index": time_bin.index,
            "tstart_met": time_bin.tstart_met,
            "tend_met": time_bin.tend_met,
            "tstart_utc": time_bin.tstart_utc,
            "tend_utc": time_bin.tend_utc,
            "is_full_window": time_bin.is_full_window,
            "logs": {"gtselect": str(gtselect_log), "gtltcube": str(gtltcube_log)},
            "_commands": collector.commands,
        }
    finally:
        tmp_ev.unlink(missing_ok=True)
        tmp_lt.unlink(missing_ok=True)


def _run_ltcube_time_bins(
    tracker: Tracker,
    config: PrepConfig,
    time_bins: list[TimeBin],
    bin_paths: dict[str, Path],
    gti_evfile: Path,
    spacecraft: Path,
    ltcube_dir: Path,
    *,
    dry_run: bool,
) -> None:
    lt_cfg = config.ltcube
    bin_inputs = {
        "gti_evfile": FileSpec(gti_evfile, check="size_mtime"),
        "spacecraft": FileSpec(spacecraft, check="size_mtime"),
    }
    worker_kwargs = {
        "zmax_deg": config.selection.zmax_deg,
        "dcostheta": lt_cfg.dcostheta,
        "sky_binsz_deg": lt_cfg.sky_binsz_deg,
        "phibins": lt_cfg.phibins,
        "chatter": config.runtime.chatter,
    }

    pending_jobs: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []
    for tb in time_bins:
        step_id = f"time_bin:{tb.bin_id}"
        bparams = {
            "bin_id": tb.bin_id,
            "tstart_met": tb.tstart_met,
            "tend_met": tb.tend_met,
            "zmax_deg": config.selection.zmax_deg,
            "dcostheta": lt_cfg.dcostheta,
            "sky_binsz_deg": lt_cfg.sky_binsz_deg,
            "phibins": lt_cfg.phibins,
            "gtmktime_filter": config.selection.gtmktime_filter,
            "roicut": False,
        }
        boutputs = {"ltcube": FileSpec(bin_paths[tb.bin_id], check="size_mtime")}
        dec = tracker.check_step(
            step_id,
            fn=_run_time_bin,
            params=bparams,
            inputs=bin_inputs,
            outputs=boutputs,
            version="1",
            float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        )
        if dec.reusable:
            tracker.reuse_step(dec)
            continue

        tracker.start_step(step_id, clean_before_rerun=True)
        if not dry_run:
            pending_jobs.append(
                (
                    tb.bin_id,
                    run_isolated_step,
                    (step_id, _run_time_bin),
                    {
                        "call_args": (tb, gti_evfile, spacecraft, ltcube_dir),
                        "call_kwargs": worker_kwargs,
                        "params": bparams,
                        "inputs": bin_inputs,
                        "outputs": boutputs,
                        "base_dir": tracker.base_dir,
                        "workspace": tracker.workspace,
                        "version": "1",
                        "reason": dec.reason,
                    },
                )
            )

    if not pending_jobs:
        return

    records, crash_errors = run_parallel(pending_jobs, workers=config.runtime.n_workers)
    failed: list[str] = []
    for bid, rec in records.items():
        if isinstance(rec.result, dict) and "_commands" in rec.result:
            raw_cmds = rec.result.pop("_commands")
            if isinstance(raw_cmds, list):
                rec.commands = [CommandRecord(**cmd) for cmd in raw_cmds]
        if tracker.record_step(rec).status != "completed":
            failed.append(bid)
    for bid, exc in crash_errors.items():
        tracker.record_step_failure(f"time_bin:{bid}", f"{type(exc).__name__}: {exc}")
        failed.append(bid)

    if failed:
        raise RuntimeError(
            f"Livetime cube generation failed for time bin(s): {', '.join(sorted(failed))}. "
            f"See {tracker.manifest_path} and {ltcube_dir / 'logs'}."
        )


def _merge_ltcube_time_bins(
    tracker: Tracker,
    config: PrepConfig,
    time_bins: list[TimeBin],
    bin_paths: dict[str, Path],
    ltcube_dir: Path,
) -> Path:
    full_ltcube = (ltcube_dir / "ltcube_full.fits").resolve()
    bin_list_file = (ltcube_dir / "time_bin_list.txt").resolve()
    merge_outputs = {
        "full_ltcube": FileSpec(full_ltcube, check="size_mtime"),
        **(
            {"time_bin_list": FileSpec(bin_list_file, check="hybrid")}
            if len(time_bins) > 1
            else {}
        ),
    }
    merge_params: dict[str, Any] = {"bin_ids": [tb.bin_id for tb in time_bins]}
    if config.ltcube.time_bin_edges is not None:
        merge_params["time_bin_edges"] = list(config.ltcube.time_bin_edges)
    else:
        merge_params["time_bin_days"] = config.ltcube.time_bin_days

    with tracker.step(
        "merge_ltcube",
        params=merge_params,
        inputs={
            f"time_bin:{tb.bin_id}": FileSpec(bin_paths[tb.bin_id], check="size_mtime")
            for tb in time_bins
        },
        outputs=merge_outputs,
        depends_on=[f"time_bin:{tb.bin_id}" for tb in time_bins],
        version="1",
    ) as step:
        if step.should_run:
            tmp_full = step.temp_path(full_ltcube)
            if len(time_bins) == 1:
                shutil.copy2(bin_paths[time_bins[0].bin_id], tmp_full)
            else:
                tmp_list = step.temp_path(bin_list_file)
                tmp_list.write_text(
                    "\n".join(str(bin_paths[tb.bin_id]) for tb in time_bins) + "\n",
                    encoding="utf-8",
                )
                gtltsum(
                    f"@{tmp_list}",
                    tmp_full,
                    chatter=config.runtime.chatter,
                    log_path=ltcube_dir / "logs" / "gtltsum.log",
                    step=step,
                )
            step.set_result({"n_time_bins": len(time_bins)})

    return full_ltcube


def run_ltcube(
    config: PrepConfig,
    *,
    gti_target_id: str | None = None,
    stage_manifest: Manifest | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> Manifest | None:
    """Run, reuse, or skip all-sky livetime cube generation according to ``config.ltcube``."""
    if not config.ltcube.enabled:
        return None

    staged = stage_manifest or stage_inputs(config, dry_run=dry_run, force=force)
    output_dir = config.output_dir
    ltcube_dir = ltcube_dir_for(output_dir)
    spacecraft = staged.resolve_path(staged.products["spacecraft"])
    tstart = float(staged.summary["tstart_met"])
    tend = float(staged.summary["tend_met"])
    sel = config.selection
    lt_cfg = config.ltcube

    # Mode 1: Reuse an existing external ltcube file
    if lt_cfg.reuse_file is not None:
        reuse_path = lt_cfg.reuse_file.resolve()
        if not reuse_path.is_file():
            raise FileNotFoundError(f"Configured ltcube.reuse_file not found: {reuse_path}")
        if lt_cfg.verify_reuse_header:
            header_info = verify_reused_ltcube(
                reuse_path,
                tstart_met=tstart,
                tend_met=tend,
                zmax_deg=sel.zmax_deg,
            )
        else:
            header_info = {"header_verified": False}

        with Tracker(
            ltcube_manifest_path_for(output_dir),
            name="prep:ltcube",
            workspace=output_dir,
            metadata={"stage": "prep.ltcube", "mode": "reuse", "package_version": __version__},
            file_check="hybrid",
            float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
            lock=not dry_run,
            dry_run=dry_run,
            force=force,
        ) as tracker:
            with tracker.step(
                "reuse_ltcube",
                params={
                    "reuse_file": str(reuse_path),
                    "verify_reuse_header": lt_cfg.verify_reuse_header,
                    "tstart_met": tstart,
                    "tend_met": tend,
                    "zmax_deg": sel.zmax_deg,
                    "gtmktime_filter": sel.gtmktime_filter,
                    "roicut": sel.roicut,
                },
                inputs={"reuse_file": FileSpec(reuse_path, check="size_mtime")},
                outputs={},
                require_outputs=False,
                version="1",
            ) as step:
                if step.should_run:
                    step.set_result(header_info)

            manifest = tracker.finish(
                products={"full_ltcube": reuse_path, "time_bins": {}, "spacecraft": spacecraft},
                summary={
                    "mode": "reuse",
                    "reuse_file": str(reuse_path),
                    "header_info": header_info,
                    "n_time_bins": 0,
                    "tstart_met": tstart,
                    "tend_met": tend,
                    "zmax_deg": sel.zmax_deg,
                    "gtmktime_filter": sel.gtmktime_filter,
                    "roicut": sel.roicut,
                },
                prune_unseen_steps=True,
            )
            if not dry_run:
                write_ltcube_contract(
                    output_dir=output_dir,
                    mode="reuse",
                    spacecraft=spacecraft,
                    tmin_met=tstart,
                    tmax_met=tend,
                    zmax_deg=sel.zmax_deg,
                    gtmktime_filter=sel.gtmktime_filter,
                    roicut=sel.roicut,
                    full_ltcube=reuse_path,
                    time_bins={},
                    grid=None,
                )
            return manifest

    # Mode 2 & 3: Build ltcube from global GTI event file
    gti_id, gti_evfile = resolve_gti_evfile(config, staged, gti_target_id=gti_target_id)

    if not lt_cfg.use_time_bins:
        full_ltcube = (ltcube_dir / "ltcube_full.fits").resolve()
        with Tracker(
            ltcube_manifest_path_for(output_dir),
            name="prep:ltcube",
            workspace=output_dir,
            metadata={
                "stage": "prep.ltcube",
                "mode": "single",
                "gti_target_id": gti_id,
                "package_version": __version__,
            },
            file_check="hybrid",
            float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
            lock=not dry_run,
            dry_run=dry_run,
            force=force,
        ) as tracker:
            with tracker.step(
                "build_ltcube",
                params={
                    "tstart_met": tstart,
                    "tend_met": tend,
                    "zmax_deg": sel.zmax_deg,
                    "dcostheta": lt_cfg.dcostheta,
                    "sky_binsz_deg": lt_cfg.sky_binsz_deg,
                    "phibins": lt_cfg.phibins,
                    "gtmktime_filter": sel.gtmktime_filter,
                    "roicut": False,
                },
                inputs={
                    "gti_evfile": FileSpec(gti_evfile, check="size_mtime"),
                    "spacecraft": FileSpec(spacecraft, check="size_mtime"),
                },
                outputs={"full_ltcube": FileSpec(full_ltcube, check="size_mtime")},
                version="1",
            ) as step:
                if step.should_run:
                    tmp_full = step.temp_path(full_ltcube)
                    gtltcube(
                        gti_evfile,
                        spacecraft,
                        tmp_full,
                        dcostheta=lt_cfg.dcostheta,
                        sky_binsz_deg=lt_cfg.sky_binsz_deg,
                        phibins=lt_cfg.phibins,
                        zmax=sel.zmax_deg,
                        chatter=config.runtime.chatter,
                        log_path=ltcube_dir / "logs" / "gtltcube.log",
                        step=step,
                    )
                    step.set_result({"tstart_met": tstart, "tend_met": tend})

            manifest = tracker.finish(
                products={"full_ltcube": full_ltcube, "time_bins": {}, "spacecraft": spacecraft},
                summary={
                    "mode": "single",
                    "n_time_bins": 1,
                    "gti_target_id": gti_id,
                    "tstart_met": tstart,
                    "tend_met": tend,
                    "zmax_deg": sel.zmax_deg,
                    "gtmktime_filter": sel.gtmktime_filter,
                    "roicut": False,
                },
                prune_unseen_steps=True,
            )
            if not dry_run:
                write_ltcube_contract(
                    output_dir=output_dir,
                    mode="single",
                    spacecraft=spacecraft,
                    tmin_met=tstart,
                    tmax_met=tend,
                    zmax_deg=sel.zmax_deg,
                    gtmktime_filter=sel.gtmktime_filter,
                    roicut=False,
                    full_ltcube=full_ltcube,
                    time_bins={},
                    grid={
                        "dcostheta": lt_cfg.dcostheta,
                        "sky_binsz_deg": lt_cfg.sky_binsz_deg,
                        "phibins": lt_cfg.phibins,
                    },
                )
            return manifest

    # Mode 3: Split by time bins (+ optional gtltsum merge)
    time_bins = plan_time_bins(
        tstart,
        tend,
        time_bin_days=lt_cfg.time_bin_days,
        time_bin_edges=lt_cfg.time_bin_edges,
    )
    bin_paths = {
        tb.bin_id: (ltcube_dir / f"ltcube_{tb.bin_id}.fits").resolve() for tb in time_bins
    }

    with Tracker(
        ltcube_manifest_path_for(output_dir),
        name="prep:ltcube",
        workspace=output_dir,
        metadata={
            "stage": "prep.ltcube",
            "mode": "time_bins",
            "gti_target_id": gti_id,
            "package_version": __version__,
        },
        file_check="hybrid",
        float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        _run_ltcube_time_bins(
            tracker,
            config,
            time_bins,
            bin_paths,
            gti_evfile,
            spacecraft,
            ltcube_dir,
            dry_run=dry_run,
        )
        products: dict[str, Any] = {"time_bins": bin_paths, "spacecraft": spacecraft}
        full_ltcube_out: Path | None = None
        if lt_cfg.merge_time_bins:
            full_ltcube_out = _merge_ltcube_time_bins(
                tracker, config, time_bins, bin_paths, ltcube_dir
            )
            products["full_ltcube"] = full_ltcube_out

        manifest = tracker.finish(
            products=products,
            summary={
                "mode": "time_bins",
                "n_time_bins": len(time_bins),
                "merged": lt_cfg.merge_time_bins,
                "gti_target_id": gti_id,
                "tstart_met": tstart,
                "tend_met": tend,
                "zmax_deg": sel.zmax_deg,
                "gtmktime_filter": sel.gtmktime_filter,
                "roicut": False,
            },
            prune_unseen_steps=True,
        )
        if not dry_run:
            write_ltcube_contract(
                output_dir=output_dir,
                mode="time_bins",
                spacecraft=spacecraft,
                tmin_met=tstart,
                tmax_met=tend,
                zmax_deg=sel.zmax_deg,
                gtmktime_filter=sel.gtmktime_filter,
                roicut=False,
                full_ltcube=full_ltcube_out,
                time_bins=bin_paths,
                grid={
                    "dcostheta": lt_cfg.dcostheta,
                    "sky_binsz_deg": lt_cfg.sky_binsz_deg,
                    "phibins": lt_cfg.phibins,
                },
            )
        return manifest
