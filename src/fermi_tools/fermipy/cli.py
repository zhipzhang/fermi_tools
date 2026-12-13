"""CLI handlers and subcommand registration for ``fermi-tools fermipy``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_fermipy_config
from .schema import describe_option


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_fermipy_config(
        args.config,
        data_dirs=args.data_dirs or (),
        scfile=args.scfile,
        ltcube=args.ltcube,
        verify_size=False if args.skip_size_check else None,
    )
    warnings = cfg.validate(strict_expscale=args.strict_expscale)
    comps = cfg.resolved_components()
    data_sec = cfg.section("data")
    print(f"Config:     {args.config}")
    if cfg.outdir is not None:
        print(f"Outdir:     {cfg.outdir} (link_inputs={cfg.link_inputs})")
    if data_sec.get("evfile"):
        print(f"evfile:     {data_sec['evfile']}")
    if data_sec.get("scfile"):
        print(f"scfile:     {data_sec['scfile']}")
    if data_sec.get("ltcube"):
        print(f"ltcube:     {data_sec['ltcube']}")
    print(f"Components: {len(comps)}")
    for idx, (lbl, eff) in enumerate(comps):
        sel = eff.get("selection") or {}
        gt = eff.get("gtlike") or {}
        parts = [f"evtype={sel.get('evtype')}"]
        if sel.get("emin") is not None or sel.get("emax") is not None:
            parts.append(f"E=[{sel.get('emin')}, {sel.get('emax')}]")
        if sel.get("zmax") is not None:
            parts.append(f"zmax={sel.get('zmax')}")
        if sel.get("phasemin") is not None and sel.get("phasemax") is not None:
            parts.append(f"phase=[{sel['phasemin']:g}, {sel['phasemax']:g}]")
        if gt.get("expscale") is not None:
            parts.append(f"expscale={gt['expscale']:g}")
        if gt.get("src_expscale"):
            parts.append(f"src_expscale={gt['src_expscale']}")
        print(f"  [{idx:02d}] {lbl}: {', '.join(parts)}")
    for warn in warnings:
        print(f"[WARNING] {warn}")
    print("Checks:     fermipy config OK")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    cfg = load_fermipy_config(
        args.config,
        data_dirs=args.data_dirs or (),
        scfile=args.scfile,
        ltcube=args.ltcube,
        verify_size=False if args.skip_size_check else None,
    )
    warnings = cfg.validate(strict_expscale=args.strict_expscale)
    for warn in warnings:
        print(f"[WARNING] {warn}")

    if args.output is not None:
        out_path = args.output
    elif cfg.outdir is not None:
        out_path = cfg.outdir / "config.yaml"
    else:
        raise ValueError("Specify -o/--output or set [fileio].outdir in the config.")

    link_flag = False if args.no_link_inputs else None
    written = cfg.to_yaml(
        out_path,
        include_comments=not args.no_comments,
        link_inputs=link_flag,
    )
    print(f"Rendered:   {written} ({len(cfg.resolved_components())} component(s))")
    if (cfg.link_inputs if link_flag is None else link_flag) and cfg.outdir is not None:
        inputs_dir = cfg.outdir / "inputs"
        if inputs_dir.is_dir():
            print(f"Input links:{inputs_dir}")
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    print(describe_option(args.key or ""))
    return 0


def register_fermipy_subcommands(fermipy_parser: argparse.ArgumentParser) -> None:
    """Register ``fermi-tools fermipy`` subcommands (check, render, describe)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        dest="data_dirs",
        action="append",
        type=Path,
        default=None,
        metavar="DIR",
        help="Additional directory to locate external FT2/ltcube files (repeatable).",
    )
    common.add_argument("--scfile", type=Path, default=None, help="Explicit FT2 file override.")
    common.add_argument("--ltcube", type=Path, default=None, help="Explicit ltcube file override.")
    common.add_argument(
        "--skip-size-check",
        action="store_true",
        default=False,
        help="Skip Stage 1 size_bytes check when loading [prep] deliverables.",
    )
    common.add_argument(
        "--strict-expscale",
        action="store_true",
        default=False,
        help="Treat missing/mismatched phase expscale warnings as errors.",
    )

    sub = fermipy_parser.add_subparsers(dest="fermipy_command", metavar="<fermipy-cmd>")
    fermipy_parser.set_defaults(handler=lambda _a: (fermipy_parser.print_help(), 0)[1])

    chk = sub.add_parser(
        "check",
        parents=[common],
        help="Validate a TOML/YAML FermiPy config without writing files or symlinks.",
    )
    chk.add_argument("config", type=Path, help="Input TOML or YAML config path.")
    chk.set_defaults(handler=_cmd_check)

    rnd = sub.add_parser(
        "render",
        parents=[common],
        help="Compile a TOML/YAML config into a native FermiPy config.yaml (and stage symlinks).",
    )
    rnd.add_argument("config", type=Path, help="Input TOML or YAML config path.")
    rnd.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output YAML path (defaults to <fileio.outdir>/config.yaml).",
    )
    rnd.add_argument(
        "--no-link-inputs",
        action="store_true",
        default=False,
        help="Do not create <outdir>/inputs/ symlinks; point directly to source files.",
    )
    rnd.add_argument(
        "--no-comments",
        action="store_true",
        default=False,
        help="Omit '# component NN: label' comments in the rendered YAML.",
    )
    rnd.set_defaults(handler=_cmd_render)

    dsc = sub.add_parser(
        "describe",
        help="Inspect FermiPy's native defaults and docstrings for a section or section.key.",
    )
    dsc.add_argument(
        "key",
        nargs="?",
        default="",
        help="Section name (e.g. 'gtlike') or dotted key (e.g. 'gtlike.edisp_bins').",
    )
    dsc.set_defaults(handler=_cmd_describe)
