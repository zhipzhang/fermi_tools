"""CLI handlers and subcommand registration for ``fermi-tools prep``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from trackyou import Manifest, ManifestError

from ..time import SECONDS_PER_DAY, met_to_utc
from .config import PrepConfig, apply_cli_overrides, load_config
from .extract import extract_manifest_path_for, run_extract
from .loader import load_prepared_target
from .ltcube import (
    ltcube_manifest_path_for,
    plan_time_bins,
    run_ltcube,
    verify_reused_ltcube,
)
from .stage import (
    find_weekly_gaps,
    resolve_time_window,
    scan_weekly_files,
    stage_inputs,
    stage_manifest_path_for,
)

DEFAULT_CONFIG_PATH = "configs/prep.toml"


def _load_effective_config(args: argparse.Namespace) -> PrepConfig:
    return apply_cli_overrides(
        load_config(args.config),
        scfile=args.scfile,
        copy_spacecraft=args.copy_spacecraft,
        n_workers=args.workers,
        output_dir=args.output_dir,
        reuse_ltcube=args.reuse_ltcube,
        ltcube_enabled=args.ltcube_enabled,
        use_time_bins=args.use_time_bins,
    )


def _print_gaps(gaps: Sequence[dict[str, object]]) -> None:
    for g in gaps:
        start, end = float(g["start_met"]), float(g["end_met"])  # type: ignore[arg-type]
        print(
            f"[WARNING] Weekly gap of {(end - start) / SECONDS_PER_DAY:.2f} days "
            f"(MET {start:.1f} .. {end:.1f}) between {g['prev_file']} and {g['next_file']}."
        )


def _print_stage_summary(manifest: Manifest, *, dry_run: bool) -> None:
    prefix = "[DRY-RUN] " if dry_run else ""
    step = manifest.steps["stage_inputs"]
    s = manifest.summary
    plist = manifest.resolve_path(manifest.products["photon_list"])
    sc = manifest.resolve_path(manifest.products["spacecraft"])
    print(f"{prefix}[stage] status={step.status} ({s['n_weekly_files']} files -> {plist})")
    print(f"Spacecraft: {sc} (copied={s['spacecraft_copied']})")
    _print_gaps(s.get("weekly_gaps", []))


def _print_ltcube_summary(manifest: Manifest | None, *, dry_run: bool) -> None:
    prefix = "[DRY-RUN] " if dry_run else ""
    if manifest is None:
        print(f"{prefix}[ltcube] skipped (ltcube.enabled = false)")
        return
    mode = manifest.summary.get("mode")
    if mode == "reuse":
        step = manifest.steps["reuse_ltcube"]
        full = manifest.resolve_path(manifest.products["full_ltcube"])
        print(f"{prefix}[ltcube] mode=reuse, status={step.status}, file={full}")
        return
    if mode == "single":
        step = manifest.steps["build_ltcube"]
        full = manifest.resolve_path(manifest.products["full_ltcube"])
        print(f"{prefix}[ltcube] mode=single, status={step.status}, full={full}")
        return

    bsteps = [rec for sid, rec in manifest.steps.items() if sid.startswith("time_bin:")]
    reused = sum(1 for rec in bsteps if rec.status == "reused")
    merge = manifest.steps.get("merge_ltcube")
    if merge is not None and "full_ltcube" in manifest.products:
        full = manifest.resolve_path(manifest.products["full_ltcube"])
        print(
            f"{prefix}[ltcube] mode=time_bins, merge={merge.status}, "
            f"bins={len(bsteps)} (reused={reused}), full={full}"
        )
    else:
        print(
            f"{prefix}[ltcube] mode=time_bins (unmerged), bins={len(bsteps)} (reused={reused})"
        )


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    out = cfg.output_dir
    sel = cfg.selection
    lt = cfg.ltcube

    print(f"Config: {cfg.config_path}")
    print(f"Output dir: {out}")
    print(f"Weekly dir: {cfg.data.weekly_dir} (glob={cfg.data.weekly_glob!r})")
    print(f"Spacecraft: {cfg.data.spacecraft_file} (copy={cfg.data.copy_spacecraft})")
    print(
        f"Selection: E=[{sel.emin_mev:.1f}, {sel.emax_mev:.1f}] MeV, "
        f"evclass={sel.evclass}, evtype={sel.evtype}, zmax={sel.zmax_deg} deg, "
        f"roicut={sel.roicut}, filter={sel.gtmktime_filter!r}"
    )

    has_error = False
    if not cfg.data.spacecraft_file.is_file():
        print(f"[MISSING] Spacecraft file not found: {cfg.data.spacecraft_file}")
        has_error = True

    tstart: float | None = None
    tend: float | None = None
    try:
        weekly = scan_weekly_files(cfg.data.weekly_dir, cfg.data.weekly_glob)
        tstart, tend = resolve_time_window(sel, weekly)
        print(
            f"Weekly files: {len(weekly)}, MET [{tstart:.1f}, {tend:.1f}] "
            f"({met_to_utc(tstart)} .. {met_to_utc(tend)})"
        )
        _print_gaps(find_weekly_gaps(weekly))
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        has_error = True

    if not lt.enabled:
        print("Ltcube: disabled (ltcube.enabled = false)")
    elif lt.reuse_file is not None:
        if not lt.reuse_file.is_file():
            print(f"[MISSING] Reused ltcube file not found: {lt.reuse_file}")
            has_error = True
        elif lt.verify_reuse_header and tstart is not None and tend is not None:
            try:
                info = verify_reused_ltcube(
                    lt.reuse_file, tstart_met=tstart, tend_met=tend, zmax_deg=sel.zmax_deg
                )
                print(
                    f"Ltcube: reuse {lt.reuse_file} (verified: TSTART={info['tstart_met']}, "
                    f"TSTOP={info['tend_met']}, zmax={info['zmax_deg']})"
                )
            except (OSError, ValueError) as exc:
                print(f"[ERROR] Reused ltcube header check failed: {exc}")
                has_error = True
        else:
            print(f"Ltcube: reuse {lt.reuse_file} (header check skipped)")
    elif not lt.use_time_bins:
        print("Ltcube: build single full-window ltcube")
    elif tstart is not None and tend is not None:
        try:
            bins = plan_time_bins(
                tstart,
                tend,
                time_bin_days=lt.time_bin_days,
                time_bin_edges=lt.time_bin_edges,
            )
            print(
                f"Ltcube: build {len(bins)} time bin(s) "
                f"(merge={lt.merge_time_bins}, dcostheta={lt.dcostheta}, binsz={lt.sky_binsz_deg})"
            )
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            has_error = True

    def _inspect(path: Path, label: str) -> Manifest | None:
        nonlocal has_error
        if not path.is_file():
            print(f"{label}: missing")
            return None
        try:
            m = Manifest.load(path, workspace=out)
            issues = m.verify_outputs()
            note = f" ({len(issues)} output issue(s))" if issues else ""
            print(f"{label}: {m.status}{note}")
            if issues or m.status in {"failed", "running"}:
                has_error = True
            return m
        except ManifestError:
            print(f"{label}: corrupt ({path})")
            has_error = True
            return None

    _inspect(stage_manifest_path_for(out), "Stage manifest")

    print("Targets:")
    for spec in cfg.targets:
        state = "enabled" if spec.enabled else "disabled"
        try:
            r = cfg.resolve_target(spec)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  - {spec.effective_id} [{state}]: [ERROR] {exc}")
            has_error = True
            continue
        mpath = extract_manifest_path_for(out, r.id)
        if not mpath.is_file():
            status = "missing"
        else:
            try:
                m = Manifest.load(mpath, workspace=out)
                issues = m.verify_outputs()
                note = f", {len(issues)} output issue(s)" if issues else ""
                status = f"{m.status} (n_events={m.summary.get('n_events')}{note})"
                if spec.enabled and (issues or m.status in {"failed", "running"}):
                    has_error = True
            except ManifestError:
                status = "corrupt"
                if spec.enabled:
                    has_error = True
        origin = (
            f"catalog:{r.catalog_spec}->{r.catalog_source}"
            if r.coord_source == "catalog"
            else r.coord_source
        )
        print(
            f"  - {r.id} [{state}, {origin}]: ra={r.ra_deg:.4f}, dec={r.dec_deg:.4f}, "
            f"roi={r.roi_width_deg:.2f} deg, rad={r.extract_radius_deg:.4f} deg, "
            f"E=[{r.emin_mev:.1f}, {r.emax_mev:.1f}] MeV, extract={status}"
        )

    lt_m = _inspect(ltcube_manifest_path_for(out), "Ltcube manifest")
    if lt_m is not None:
        bsteps = [rec for sid, rec in lt_m.steps.items() if sid.startswith("time_bin:")]
        if bsteps:
            done = sum(1 for rec in bsteps if rec.is_ready)
            merge = lt_m.steps.get("merge_ltcube")
            merge_st = merge.status if merge else "skipped"
            print(f"  mode={lt_m.summary.get('mode')}, merge={merge_st}, bins={done}/{len(bsteps)}")

    return 1 if has_error else 0


def _cmd_stage(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    manifest = stage_inputs(cfg, dry_run=args.dry_run, force=args.force)
    _print_stage_summary(manifest, dry_run=args.dry_run)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    prefix = "[DRY-RUN] " if args.dry_run else ""
    manifests = run_extract(cfg, target_ids=args.targets, dry_run=args.dry_run, force=args.force)
    for tid, m in manifests.items():
        step = m.steps["extract"]
        reason = f" ({step.reason})" if step.reason else ""
        print(
            f"{prefix}[extract] {tid}: status={step.status}{reason}, "
            f"n_events={m.summary.get('n_events')}"
        )
    return 0


def _cmd_ltcube(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    manifest = run_ltcube(
        cfg, gti_target_id=args.gti_target, dry_run=args.dry_run, force=args.force
    )
    _print_ltcube_summary(manifest, dry_run=args.dry_run)
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    prefix = "[DRY-RUN] " if args.dry_run else ""
    staged = stage_inputs(cfg, dry_run=args.dry_run, force=args.force)
    _print_stage_summary(staged, dry_run=args.dry_run)

    extract_manifests = run_extract(
        cfg, target_ids=args.targets, stage_manifest=staged, dry_run=args.dry_run, force=args.force
    )
    for tid, m in extract_manifests.items():
        step = m.steps["extract"]
        print(
            f"{prefix}[extract] {tid}: status={step.status}, n_events={m.summary.get('n_events')}"
        )

    if args.dry_run:
        try:
            lt_manifest = run_ltcube(
                cfg,
                gti_target_id=args.gti_target,
                stage_manifest=staged,
                dry_run=True,
                force=args.force,
            )
            _print_ltcube_summary(lt_manifest, dry_run=True)
        except RuntimeError:
            print(
                f"{prefix}[ltcube] pending (requires a completed extract manifest for GTI source)"
            )
        return 0

    lt_manifest = run_ltcube(
        cfg,
        gti_target_id=args.gti_target,
        stage_manifest=staged,
        dry_run=False,
        force=args.force,
    )
    _print_ltcube_summary(lt_manifest, dry_run=False)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = load_prepared_target(
        args.output_dir,
        args.target,
        require_ltcube=not args.no_ltcube,
        data_dirs=args.data_dirs or (),
        scfile=args.scfile,
        ltcube=args.ltcube,
        verify_size=not args.skip_size_check,
    )
    sel = target.selection
    size_tag = "size OK" if not args.skip_size_check else "size unchecked"
    contract_origin = (
        str(target.target_contract_path)
        if target.target_contract_path is not None
        else f"{target.extract_manifest_path} (legacy manifest fallback)"
    )

    print(
        f"Target:     {target.target_id} "
        f"(ra={sel.ra_deg:.4f}, dec={sel.dec_deg:.4f}, n_events={target.n_events})"
    )
    print(f"Contract:   {contract_origin}")
    print(
        f"evfile:     {target.evfile}  [{target.resolution_sources.get('evfile', '?')}]  "
        f"{size_tag} ({target.evfile.stat().st_size} B)"
    )
    print(
        f"scfile:     {target.scfile}  [{target.resolution_sources.get('spacecraft', '?')}]  "
        f"{size_tag} ({target.scfile.stat().st_size} B)"
    )
    if target.ltcube is not None:
        print(
            f"ltcube:     {target.ltcube}  [{target.resolution_sources.get('ltcube', '?')}]  "
            f"{size_tag} ({target.ltcube.stat().st_size} B, mode={target.ltcube_mode})"
        )
    else:
        print("ltcube:     <none>")
    if target.ltcube_time_bins:
        print(f"time_bins:  {len(target.ltcube_time_bins)} bin(s)")
    print(
        f"Selection:  E=[{sel.emin_mev:.1f}, {sel.emax_mev:.1f}] MeV, "
        f"zmax={sel.zmax_deg:g} deg, evclass={sel.evclass}, evtype={sel.evtype}, "
        f"roicut={sel.roicut}, roi={sel.roi_width_deg:g} deg (r={sel.extract_radius_deg:.2f} deg)"
    )
    print(
        f"Time:       MET [{sel.tmin_met:.1f}, {sel.tmax_met:.1f}] "
        f"({sel.tmin_utc} .. {sel.tmax_utc})"
    )
    print(f"Filter:     {sel.gtmktime_filter}")
    print("Checks:     deliverable contract OK")
    return 0


def register_prep_subcommands(prep_parser: argparse.ArgumentParser) -> None:
    """Register ``fermi-tools prep`` subcommands (check, stage, extract, ltcube, all)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(DEFAULT_CONFIG_PATH),
        help=f"Config TOML (default: {DEFAULT_CONFIG_PATH}).",
    )
    common.add_argument(
        "--scfile", type=Path, default=None, help="Override [data].spacecraft_file."
    )
    copy_grp = common.add_mutually_exclusive_group()
    copy_grp.add_argument(
        "--copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=True,
        default=None,
        help="Copy FT2 into <output_dir>/prep/.",
    )
    copy_grp.add_argument(
        "--no-copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=False,
        help="Reference FT2 directly without copying.",
    )
    common.add_argument(
        "-j", "--workers", type=int, default=None, help="Override [runtime].n_workers."
    )
    common.add_argument("--output-dir", type=Path, default=None, help="Override [data].output_dir.")

    lt_grp = common.add_mutually_exclusive_group()
    lt_grp.add_argument(
        "--reuse-ltcube",
        type=Path,
        default=None,
        help="Reuse an existing ltcube FITS file instead of running gtltcube.",
    )
    lt_grp.add_argument(
        "--no-ltcube",
        dest="ltcube_enabled",
        action="store_const",
        const=False,
        default=None,
        help="Skip ltcube generation (sets [ltcube].enabled = false).",
    )

    tb_grp = common.add_mutually_exclusive_group()
    tb_grp.add_argument(
        "--time-bins",
        dest="use_time_bins",
        action="store_const",
        const=True,
        default=None,
        help="Split gtltcube into time bins (sets [ltcube].use_time_bins = true).",
    )
    tb_grp.add_argument(
        "--single-ltcube",
        dest="use_time_bins",
        action="store_const",
        const=False,
        help="Run one full-window gtltcube without time bins.",
    )

    common.add_argument("--force", action="store_true", default=False, help="Force recomputation.")
    common.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview run/reuse plan without writing files or running Fermitools.",
    )

    def _flatten_targets(args: argparse.Namespace) -> argparse.Namespace:
        if args.targets is not None:
            args.targets = [item for grp in args.targets for item in grp]
        return args

    sub = prep_parser.add_subparsers(dest="prep_command", metavar="<prep-step>")
    prep_parser.set_defaults(handler=lambda _a: (prep_parser.print_help(), 0)[1])

    sub.add_parser(
        "check", parents=[common], help="Validate config, catalog lookup, and manifest status."
    ).set_defaults(handler=_cmd_check)
    sub.add_parser(
        "stage", parents=[common], help="Scan weekly FT1 files, write photon_list.txt, stage FT2."
    ).set_defaults(handler=_cmd_stage)

    ext_p = sub.add_parser("extract", parents=[common], help="Run gtselect + gtmktime per target.")
    ext_p.add_argument(
        "--target", dest="targets", action="append", nargs="+", default=None, metavar="ID"
    )
    ext_p.set_defaults(handler=lambda a: _cmd_extract(_flatten_targets(a)))

    lt_p = sub.add_parser(
        "ltcube", parents=[common], help="Build (single or time-binned) or reuse ltcube."
    )
    lt_p.add_argument("--gti-target", default=None, metavar="ID")
    lt_p.set_defaults(handler=_cmd_ltcube)

    all_p = sub.add_parser("all", parents=[common], help="Run stage, extract, and ltcube.")
    all_p.add_argument(
        "--target", dest="targets", action="append", nargs="+", default=None, metavar="ID"
    )
    all_p.add_argument("--gti-target", default=None, metavar="ID")
    all_p.set_defaults(handler=lambda a: _cmd_all(_flatten_targets(a)))

    insp_p = sub.add_parser(
        "inspect",
        help="Validate and display Stage 1 deliverables (works locally without prep.toml).",
    )
    insp_p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Prepared output root directory containing prep/.",
    )
    insp_p.add_argument("--target", required=True, metavar="ID", help="Target ID to inspect.")
    insp_p.add_argument(
        "--data-dir",
        dest="data_dirs",
        action="append",
        type=Path,
        default=None,
        metavar="DIR",
        help="Explicit directory to search for external FT2/ltcube files (repeatable).",
    )
    insp_p.add_argument(
        "--scfile",
        type=Path,
        default=None,
        help="Explicit spacecraft FT2 file override (still size-checked by default).",
    )
    insp_p.add_argument(
        "--ltcube",
        type=Path,
        default=None,
        help="Explicit livetime cube file override (still size-checked by default).",
    )
    insp_p.add_argument(
        "--no-ltcube",
        action="store_true",
        default=False,
        help="Do not require a livetime cube when inspecting deliverables.",
    )
    insp_p.add_argument(
        "--skip-size-check",
        action="store_true",
        default=False,
        help="Skip size_bytes verification against recorded deliverable contract.",
    )
    insp_p.set_defaults(handler=_cmd_inspect)
