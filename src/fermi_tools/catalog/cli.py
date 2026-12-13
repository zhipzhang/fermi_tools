"""CLI subcommands for ``fermi-tools catalog`` (``info``, ``nearby``, and ``plot``)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..prep.config import load_config
from .models import CatalogSource
from .plotting import plot_field_overview
from .query import FermiCatalog, load_catalog


@dataclass(frozen=True)
class _ConeQueryResult:
    label: str
    ra_deg: float
    dec_deg: float
    radius_deg: float
    sources: list[CatalogSource]


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    return "-" if val is None else format(val, fmt)


def _print_source_detail(src: CatalogSource) -> None:
    ext = f"extended ({src.extended_name}, {src.spatial_type})" if src.is_extended else "point"
    print(f"Source: {src.name} [{src.catalog}]")
    print(
        f"Position: RA={src.ra_deg:.4f}, Dec={src.dec_deg:.4f} deg "
        f"(l={src.glon_deg:.4f}, b={src.glat_deg:.4f} deg), "
        f"r95={_fmt_opt(src.pos_err_95_deg, '.4f')} deg, {ext}"
    )
    print(
        f"Detection: Signif_Avg={src.signif_avg:.2f} sigma, "
        f"sum(TS_band)={src.ts_band_sum:.1f}, "
        f"VarIdx={_fmt_opt(src.variability_index, '.1f')}, "
        f"class={src.class1 or '-'}, assoc={src.assoc1 or '-'}"
    )

    spec = src.spectral
    print(
        f"Spectral (preferred={spec.preferred_type}, E0={spec.pivot_energy_mev:.1f} MeV, "
        f"Flux1000={spec.flux1000:.2e}, EFlux100={spec.energy_flux100:.2e} erg/cm2/s):"
    )
    for fit in (spec.power_law, spec.log_parabola, spec.plec):
        if fit is None:
            continue
        mark = "*" if fit.is_preferred else " "
        pars = ", ".join(
            f"{p.name}={p.value:.3g}"
            for p in fit.model.parameters
            if p.name != "reference"
        )
        curv = (
            f", sig_curv={fit.sig_curv:.2f} (TS~{fit.ts_curv:.1f})"
            if fit.sig_curv is not None and fit.ts_curv is not None
            else ""
        )
        epeak = f", Epeak={fit.epeak_mev:.0f} MeV" if fit.epeak_mev is not None else ""
        print(f"  {mark} {fit.model_type:18s}: {pars}{curv}{epeak}")

    print("Flux Points (e2dnde [erg/cm2/s]):")
    print(f"  {'Band [MeV]':>16s}  {'TS':>7s}  {'e2dnde':>11s}  {'Err-/+ or UL95':>24s}")
    for row in src.flux_points_rows():
        band = f"{row['emin_mev']:.0f}-{row['emax_mev']:.0f}"
        ts_str = _fmt_opt(row["ts"], ".1f")
        if row["is_ul"]:
            val_str = f"<{row['e2dnde_ul_erg']:.2e}" if row["e2dnde_ul_erg"] is not None else "-"
            err_str = "(95% UL)"
        else:
            val_str = f"{row['e2dnde_erg']:.2e}" if row["e2dnde_erg"] is not None else "-"
            lo = _fmt_opt(row["e2dnde_errn_erg"], ".2e")
            hi = _fmt_opt(row["e2dnde_errp_erg"], ".2e")
            err_str = f"-{lo} / +{hi}"
        print(f"  {band:>16s}  {ts_str:>7s}  {val_str:>11s}  {err_str:>24s}")


def _print_nearby_table(
    header: str, sources: Sequence[CatalogSource], *, show_sed: bool = False
) -> None:
    print(f"{header}: {len(sources)} source(s)")
    if not sources:
        return
    print(
        f"  {'Source_Name':20s} {'Sep':>6s} {'Signif':>7s} {'SpecType':18s} "
        f"{'LP_Curv':>7s} {'Class':6s} {'Ext':3s} {'Assoc1'}"
    )
    for s in sources:
        lp_curv = s.spectral.log_parabola.sig_curv if s.spectral.log_parabola else None
        sep = _fmt_opt(s.separation_deg, ".2f")
        print(
            f"  {s.name:20s} {sep:>6s} {s.signif_avg:7.1f} {s.spectral.preferred_type:18s} "
            f"{_fmt_opt(lp_curv, '.1f'):>7s} {s.class1 or '-':6s} "
            f"{'yes' if s.is_extended else 'no':3s} {s.assoc1 or '-'}"
        )
        if show_sed:
            _print_source_detail(s)


def _resolve_cone_queries(
    args: argparse.Namespace,
    cat: FermiCatalog,
    *,
    default_radius: float,
) -> list[_ConeQueryResult]:
    if args.targets is not None:
        args.targets = [item for grp in args.targets for item in grp]

    if args.config is not None:
        cfg = load_config(args.config)
        results: list[_ConeQueryResult] = []
        for t in cfg.resolve_targets(args.targets):
            rad = t.extract_radius_deg if args.radius is None else args.radius
            found = t.nearby_catalog_sources(
                radius_deg=rad,
                catalog=cat,
                min_signif=args.min_signif,
                only_extended=args.only_extended,
                max_sources=args.max_sources,
            )
            results.append(_ConeQueryResult(t.id, t.ra_deg, t.dec_deg, rad, found))
        return results

    if args.ra is None or args.dec is None:
        raise ValueError("Provide either -c/--config or both --ra and --dec.")
    rad = default_radius if args.radius is None else args.radius
    found = cat.query_cone(
        args.ra,
        args.dec,
        rad,
        min_signif=args.min_signif,
        only_extended=args.only_extended,
        max_sources=args.max_sources,
    )
    return [_ConeQueryResult("Target", args.ra, args.dec, rad, found)]


def _cmd_info(args: argparse.Namespace) -> int:
    cat = load_catalog(args.catalog)
    src = cat.get_source(args.source)
    if args.json:
        print(json.dumps(src.to_dict(include_flux_points=True), indent=2))
    else:
        _print_source_detail(src)
    return 0


def _cmd_nearby(args: argparse.Namespace) -> int:
    cat = load_catalog(args.catalog)
    queries = _resolve_cone_queries(args, cat, default_radius=10.0)

    if args.json:
        if args.config is not None:
            payload = {
                q.label: {
                    "ra_deg": q.ra_deg,
                    "dec_deg": q.dec_deg,
                    "radius_deg": q.radius_deg,
                    "sources": [s.to_dict(include_flux_points=args.show_sed) for s in q.sources],
                }
                for q in queries
            }
            print(json.dumps(payload, indent=2))
        else:
            q = queries[0]
            print(
                json.dumps(
                    [s.to_dict(include_flux_points=args.show_sed) for s in q.sources],
                    indent=2,
                )
            )
        return 0

    for q in queries:
        prefix = f"Target {q.label}" if args.config is not None else "Cone"
        header = (
            f"{prefix} (ra={q.ra_deg:.4f}, dec={q.dec_deg:.4f}, "
            f"r={q.radius_deg:.2f} deg, {cat.name})"
        )
        _print_nearby_table(header, q.sources, show_sed=args.show_sed)
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    import matplotlib.pyplot as plt

    cat = load_catalog(args.catalog)
    queries = _resolve_cone_queries(args, cat, default_radius=3.0)
    multi = args.config is not None

    for q in queries:
        prefix = f"{args.prefix}_{q.label}" if multi else args.prefix
        res = plot_field_overview(
            q.sources,
            center_ra_deg=q.ra_deg,
            center_dec_deg=q.dec_deg,
            radius_deg=q.radius_deg,
            center_label=q.label,
            sed_layout=args.sed_layout,
            font_scale=args.font_scale,
            out_dir=args.out_dir,
            prefix=prefix,
            fmt=args.fmt,
        )
        plt.close(res["positions_fig"])
        if res["seds_fig"] is not None:
            plt.close(res["seds_fig"])
        tag = f"[{q.label}] " if multi else ""
        print(f"{tag}positions -> {res['positions_path']}")
        if res["seds_path"] is not None:
            print(f"{tag}seds      -> {res['seds_path']}")
        else:
            print(f"{tag}seds      -> skipped (0 sources in cone)")
    return 0


def _add_cone_args(parser: argparse.ArgumentParser, *, default_radius: float) -> None:
    parser.add_argument(
        "-c", "--config", type=Path, default=None, help="Read target(s) from a prep.toml file."
    )
    parser.add_argument(
        "--target", dest="targets", action="append", nargs="+", default=None, metavar="ID"
    )
    parser.add_argument("--ra", type=float, default=None, help="Center RA (deg, ICRS).")
    parser.add_argument("--dec", type=float, default=None, help="Center Dec (deg, ICRS).")
    parser.add_argument(
        "--radius",
        type=float,
        default=None,
        help=(
            f"Search radius in deg "
            f"(default: target extract_radius_deg with -c, else {default_radius:g})."
        ),
    )
    parser.add_argument(
        "--catalog", default="4FGL-DR4", help="Catalog alias ('4FGL-DR4', 'FL16Y') or FITS path."
    )
    parser.add_argument("--min-signif", type=float, default=None, help="Minimum Signif_Avg filter.")
    parser.add_argument(
        "--only-extended", action="store_true", help="Include only extended sources."
    )
    parser.add_argument("--max-sources", type=int, default=None, help="Limit to closest N sources.")


def register_catalog_subcommands(catalog_parser: argparse.ArgumentParser) -> None:
    """Register ``fermi-tools catalog`` subcommands (``info``, ``nearby``, ``plot``)."""
    sub = catalog_parser.add_subparsers(dest="catalog_command", metavar="<catalog-cmd>")
    catalog_parser.set_defaults(handler=lambda _a: (catalog_parser.print_help(), 0)[1])

    info_p = sub.add_parser("info", help="Show spectral fits, curvature, and SED for one source.")
    info_p.add_argument("source", help="Catalog Source_Name or unambiguous association name.")
    info_p.add_argument(
        "--catalog", default="4FGL-DR4", help="Catalog alias ('4FGL-DR4', 'FL16Y') or FITS path."
    )
    info_p.add_argument("--json", action="store_true", help="Output JSON instead of text.")
    info_p.set_defaults(handler=_cmd_info)

    near_p = sub.add_parser("nearby", help="Query catalog sources within radius of a sky position.")
    _add_cone_args(near_p, default_radius=10.0)
    near_p.add_argument(
        "--show-sed", action="store_true", help="Include per-band SED points in output."
    )
    near_p.add_argument("--json", action="store_true", help="Output JSON instead of text.")
    near_p.set_defaults(handler=_cmd_nearby)

    plot_p = sub.add_parser(
        "plot", help="Generate publication-quality sky-position and SED figures."
    )
    _add_cone_args(plot_p, default_radius=3.0)
    plot_p.add_argument(
        "--sed-layout",
        choices=("grid", "overlay"),
        default="grid",
        help="SED figure layout: 'grid' (per-source panels) or 'overlay' (combined).",
    )
    plot_p.add_argument(
        "--out-dir", type=Path, default=Path("./plots"), help="Output directory for figures."
    )
    plot_p.add_argument("--prefix", default="catalog_field", help="Filename prefix.")
    plot_p.add_argument("--fmt", default="png", help="Output image format (png, pdf, svg).")
    plot_p.add_argument("--font-scale", type=float, default=1.0, help="Font size multiplier.")
    plot_p.set_defaults(handler=_cmd_plot)
