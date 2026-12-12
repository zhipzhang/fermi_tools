"""Layer 1: Weekly FT1 scanning, time-window resolution, and ``prep/manifest.json``."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from trackyou import FileSpec, Manifest, Tracker

from .. import __version__
from ..time import met_to_utc
from .config import PrepConfig, SelectionConfig


class WeeklyFile(NamedTuple):
    """Header time bounds and stat metadata for one weekly Fermi-LAT photon FITS file."""

    path: Path
    tstart_met: float
    tstop_met: float
    size: int
    mtime_ns: int


def prep_dir_for(output_dir: Path | str) -> Path:
    return Path(output_dir) / "prep"


def stage_manifest_path_for(output_dir: Path | str) -> Path:
    return prep_dir_for(output_dir) / "manifest.json"


def scan_weekly_files(weekly_dir: Path, weekly_glob: str) -> list[WeeklyFile]:
    """Discover weekly FITS files, sort chronologically by MET, and reject overlaps."""
    from astropy.io import fits

    if not weekly_dir.is_dir():
        raise FileNotFoundError(f"Weekly photon directory not found: {weekly_dir}")

    candidates = list(
        dict.fromkeys(p.resolve() for p in sorted(weekly_dir.glob(weekly_glob)) if p.is_file())
    )
    if not candidates:
        raise FileNotFoundError(
            f"No weekly photon files matching {weekly_glob!r} found in {weekly_dir}."
        )

    files: list[WeeklyFile] = []
    for path in candidates:
        header = fits.getheader(path, 0)
        if "TSTART" not in header or "TSTOP" not in header:
            header = fits.getheader(path, "EVENTS")
        if "TSTART" not in header or "TSTOP" not in header:
            raise ValueError(f"Weekly photon file {path} is missing TSTART/TSTOP headers.")
        tstart, tstop = float(header["TSTART"]), float(header["TSTOP"])
        if tstop <= tstart:
            raise ValueError(f"Weekly photon file {path} has invalid bounds [{tstart}, {tstop}].")
        st = path.stat()
        files.append(WeeklyFile(path, tstart, tstop, int(st.st_size), int(st.st_mtime_ns)))

    files.sort(key=lambda f: (f.tstart_met, f.tstop_met, str(f.path)))
    for prev, curr in zip(files, files[1:], strict=False):
        if curr.tstart_met < prev.tstop_met - 1.0:
            raise ValueError(
                f"Overlapping weekly photon files: {prev.path} "
                f"[{prev.tstart_met:.3f}, {prev.tstop_met:.3f}] "
                f"and {curr.path} [{curr.tstart_met:.3f}, {curr.tstop_met:.3f}]."
            )
    return files


def find_weekly_gaps(
    weekly_files: Sequence[WeeklyFile],
    min_gap_sec: float = 86400.0,
) -> list[dict[str, object]]:
    """Return interior gaps wider than ``min_gap_sec`` between adjacent weekly files."""
    ordered = sorted(weekly_files, key=lambda f: (f.tstart_met, f.tstop_met, str(f.path)))
    return [
        {
            "start_met": prev.tstop_met,
            "end_met": curr.tstart_met,
            "prev_file": prev.path.name,
            "next_file": curr.path.name,
        }
        for prev, curr in zip(ordered, ordered[1:], strict=False)
        if (curr.tstart_met - prev.tstop_met) >= min_gap_sec
    ]


def resolve_time_window(
    selection: SelectionConfig,
    weekly_files: Sequence[WeeklyFile],
) -> tuple[float, float]:
    """Resolve global ``(tstart_met, tend_met)`` and verify it lies inside weekly coverage."""
    if not weekly_files:
        raise ValueError("Cannot resolve time window without weekly photon files.")
    weekly_start = min(f.tstart_met for f in weekly_files)
    weekly_stop = max(f.tstop_met for f in weekly_files)
    tstart = weekly_start if selection.tmin is None else selection.tmin
    tend = weekly_stop if selection.tmax is None else selection.tmax

    if tstart >= tend:
        raise ValueError(f"Resolved tstart_met ({tstart}) must be < tend_met ({tend}).")
    if tstart < weekly_start - 1e-3 or tend > weekly_stop + 1e-3:
        raise ValueError(
            f"Configured time window [{tstart}, {tend}] falls outside weekly coverage "
            f"[{weekly_start}, {weekly_stop}]."
        )
    return tstart, tend


def stage_inputs(
    config: PrepConfig,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> Manifest:
    """Scan weekly FT1 files, write ``photon_list.txt``, stage FT2, and return its Manifest."""
    if not config.data.spacecraft_file.is_file():
        raise FileNotFoundError(f"Spacecraft FT2 file not found: {config.data.spacecraft_file}")

    output_dir = config.output_dir
    prep_dir = prep_dir_for(output_dir)
    manifest_path = stage_manifest_path_for(output_dir)

    weekly_files = scan_weekly_files(config.data.weekly_dir, config.data.weekly_glob)
    weekly_gaps = find_weekly_gaps(weekly_files)
    tstart_met, tend_met = resolve_time_window(config.selection, weekly_files)
    fp_rows = [[str(f.path), f.size, f.mtime_ns, f.tstart_met, f.tstop_met] for f in weekly_files]
    weekly_fp = hashlib.sha256(json.dumps(fp_rows, separators=(",", ":")).encode()).hexdigest()

    photon_list = (prep_dir / "photon_list.txt").resolve()
    sc_source = config.data.spacecraft_file.resolve()
    sc_target = (prep_dir / sc_source.name).resolve()
    copy_sc = config.data.copy_spacecraft and (sc_source != sc_target)
    sc_staged = sc_target if copy_sc else sc_source

    outputs: dict[str, FileSpec] = {"photon_list": FileSpec(photon_list, check="hybrid")}
    if copy_sc:
        outputs["spacecraft"] = FileSpec(sc_staged, check="size_mtime")

    summary = {
        "n_weekly_files": len(weekly_files),
        "weekly_fingerprint": weekly_fp,
        "tstart_met": tstart_met,
        "tend_met": tend_met,
        "tstart_utc": met_to_utc(tstart_met),
        "tend_utc": met_to_utc(tend_met),
        "spacecraft_copied": copy_sc,
        "weekly_gaps": weekly_gaps,
    }

    with Tracker(
        manifest_path,
        name="prep:stage_inputs",
        workspace=output_dir,
        metadata={"stage": "prep.stage_inputs", "package_version": __version__},
        file_check="hybrid",
        float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        with tracker.step(
            "stage_inputs",
            params={
                "weekly_dir": str(config.data.weekly_dir),
                "weekly_glob": config.data.weekly_glob,
                "weekly_fingerprint": weekly_fp,
                "n_weekly_files": len(weekly_files),
                "tstart_met": tstart_met,
                "tend_met": tend_met,
                "copy_spacecraft": copy_sc,
            },
            inputs={"spacecraft_source": FileSpec(sc_source, check="size_mtime")},
            outputs=outputs,
            version="1",
        ) as step:
            if step.should_run:
                content = "\n".join(str(f.path) for f in weekly_files) + "\n"
                step.temp_path(photon_list).write_text(content, encoding="utf-8")
                if copy_sc:
                    shutil.copy2(sc_source, step.temp_path(sc_staged))
                step.set_result(summary)

        return tracker.finish(
            products={"photon_list": photon_list, "spacecraft": sc_staged},
            summary=summary,
        )
