"""Publication-quality sky-position and SED plotting utilities for Fermi-LAT catalog sources."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import CatalogSource, _finite_float

# Colorblind-safe, high-contrast academic palette (Okabe-Ito / Tol inspired).
ACADEMIC_COLORS: tuple[str, ...] = (
    "#0072B2",  # deep blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # amber
    "#56B4E9",  # sky blue
    "#332288",  # indigo
    "#882255",  # wine
)

_ALT_MODEL_STYLES: dict[str, tuple[str, str]] = {
    "PowerLaw": ("PL", "--"),
    "LogParabola": ("LP", ":"),
    "PLSuperExpCutoff4": ("PLEC4", "-."),
}


@contextmanager
def publication_style(*, font_scale: float = 1.0) -> Iterator[None]:
    """Apply clean astrophysics publication matplotlib styling without mutating global state."""
    import matplotlib as mpl

    base = 15.0 * font_scale
    rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base,
        "axes.titlesize": base + 1.5,
        "axes.labelsize": base + 1.5,
        "xtick.labelsize": base - 0.5,
        "ytick.labelsize": base - 0.5,
        "legend.fontsize": base - 2.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 1.3,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 6.5,
        "ytick.major.size": 6.5,
        "xtick.minor.size": 3.5,
        "ytick.minor.size": 3.5,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.minor.width": 0.9,
        "ytick.minor.width": 0.9,
        "lines.linewidth": 2.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
    with mpl.rc_context(rc):
        yield


def _sky_circle_radec(
    ra0_deg: float, dec0_deg: float, radius_deg: float, n_pts: int = 240
) -> tuple[Any, Any]:
    """Compute exact spherical circle ``(ra_deg, dec_deg)`` around ``(ra0_deg, dec0_deg)``."""
    import numpy as np

    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    r = math.radians(radius_deg)
    d0 = math.radians(dec0_deg)
    sin_d = math.sin(d0) * math.cos(r) + math.cos(d0) * math.sin(r) * np.cos(theta)
    dec = np.arcsin(np.clip(sin_d, -1.0, 1.0))
    dra = np.arctan2(
        np.sin(r) * np.sin(theta),
        math.cos(d0) * math.cos(r) - math.sin(d0) * math.sin(r) * np.cos(theta),
    )
    ra = ra0_deg + np.rad2deg(dra)
    return ra, np.rad2deg(dec)


def _sky_ellipse_radec(
    ra0_deg: float,
    dec0_deg: float,
    semi_major_deg: float,
    semi_minor_deg: float,
    pos_ang_deg: float,
    n_pts: int = 120,
) -> tuple[Any, Any]:
    """Compute rotated error ellipse ``(ra_deg, dec_deg)`` (PA measured East of North)."""
    import numpy as np

    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    pa = math.radians(pos_ang_deg)
    # Local tangent plane: north (+Dec), east (+RA * cos(Dec))
    u_major = semi_major_deg * np.cos(t)
    u_minor = semi_minor_deg * np.sin(t)
    dnorth = u_major * math.cos(pa) - u_minor * math.sin(pa)
    deast = u_major * math.sin(pa) + u_minor * math.cos(pa)

    cos_dec = max(math.cos(math.radians(dec0_deg)), 1e-4)
    return ra0_deg + deast / cos_dec, dec0_deg + dnorth


def _source_colors(sources: Sequence[CatalogSource]) -> list[str]:
    return [ACADEMIC_COLORS[i % len(ACADEMIC_COLORS)] for i in range(len(sources))]


def _label_offsets(
    sources: Sequence[CatalogSource],
    *,
    center_ra_deg: float,
    center_dec_deg: float,
    cos_dec0: float,
    pad_deg: float,
) -> list[tuple[float, float]]:
    """Choose clean annotation offsets (points) avoiding edges, markers, and prior labels."""
    candidates = [
        (0.0, 14.0),
        (0.0, -18.0),
        (10.0, 10.0),
        (-10.0, 10.0),
        (10.0, -14.0),
        (-10.0, -14.0),
    ]
    placed_boxes: list[tuple[float, float]] = []
    offsets: list[tuple[float, float]] = []
    scale = max(pad_deg, 0.5)

    for i, src in enumerate(sources):
        src_sx = -(src.ra_deg - center_ra_deg) * cos_dec0
        src_sy = src.dec_deg - center_dec_deg
        best = candidates[0]
        best_score = -1e9

        for dx, dy in candidates:
            # Approximate label horizontal span in tangent-plane degrees
            half_w = 0.36 * scale
            if dx > 0:
                x_left, x_right = src_sx + 0.04 * scale, src_sx + 2.0 * half_w + 0.04 * scale
            elif dx < 0:
                x_left, x_right = src_sx - 2.0 * half_w - 0.04 * scale, src_sx - 0.04 * scale
            else:
                x_left, x_right = src_sx - half_w, src_sx + half_w
            lx = 0.5 * (x_left + x_right)
            ly = src_sy + (0.11 if dy > 0 else -0.11) * scale

            edge_penalty = 0.0
            if x_left < -0.92 * scale:
                edge_penalty -= 5.0
            if x_right > 0.92 * scale:
                edge_penalty -= 5.0
            if ly > 0.85 * scale or ly < -0.85 * scale:
                edge_penalty -= 2.5

            # Penalize proximity to other source markers
            min_marker = 3.0
            for j, other in enumerate(sources):
                if i == j:
                    continue
                ox = -(other.ra_deg - center_ra_deg) * cos_dec0
                oy = other.dec_deg - center_dec_deg
                dist = math.hypot((lx - ox) / scale, (ly - oy) / scale)
                min_marker = min(min_marker, dist)

            # Strongly penalize overlap with already placed label boxes
            label_penalty = 0.0
            for px, py in placed_boxes:
                if abs(lx - px) < 0.55 * scale and abs(ly - py) < 0.16 * scale:
                    label_penalty -= 3.5

            score = min_marker + edge_penalty + label_penalty
            if score > best_score:
                best_score = score
                best = (dx, dy)

        dx, dy = best
        lx = src_sx + (0.18 if dx > 0 else (-0.18 if dx < 0 else 0.0)) * scale
        ly = src_sy + (0.11 if dy > 0 else -0.11) * scale
        placed_boxes.append((lx, ly))
        offsets.append(best)
    return offsets


def plot_positions(
    sources: Sequence[CatalogSource],
    *,
    center_ra_deg: float,
    center_dec_deg: float,
    radius_deg: float | None = None,
    center_label: str = "Target",
    title: str | None = None,
    show_68: bool = True,
    show_labels: bool = True,
    figsize: tuple[float, float] = (8.2, 7.6),
    font_scale: float = 1.0,
    ax: Any = None,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot sky positions and 95% (and optional 68%) positional error ellipses.

    Uses standard astronomical sky orientation (RA increasing to the left / East-left,
    North-up) with aspect corrected by ``1 / cos(center_dec_deg)``.
    """
    import matplotlib.pyplot as plt

    with publication_style(font_scale=font_scale):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        cos_dec0 = max(math.cos(math.radians(center_dec_deg)), 1e-4)

        # Search radius boundary circle
        if radius_deg is not None and radius_deg > 0.0:
            cra, cdec = _sky_circle_radec(center_ra_deg, center_dec_deg, radius_deg)
            ax.plot(
                cra,
                cdec,
                color="#555555",
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
                label=rf"$R = {radius_deg:g}^\circ$ search region",
                zorder=1,
            )

        # Center crosshair / marker
        ax.scatter(
            [center_ra_deg],
            [center_dec_deg],
            marker="*",
            s=220,
            color="#111111",
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
            label=f"{center_label} ({center_ra_deg:.2f}°, {center_dec_deg:+.2f}°)",
        )

        if radius_deg is not None and radius_deg > 0.0:
            pad_deg = radius_deg * 1.15
        elif sources:
            max_sep = max(
                (s.separation_deg if s.separation_deg is not None else 1.0) for s in sources
            )
            pad_deg = max(max_sep * 1.25, 0.5)
        else:
            pad_deg = 1.0

        colors = _source_colors(sources)
        offsets = _label_offsets(
            sources,
            center_ra_deg=center_ra_deg,
            center_dec_deg=center_dec_deg,
            cos_dec0=cos_dec0,
            pad_deg=pad_deg,
        )

        for idx, (src, color, (ox, oy)) in enumerate(
            zip(sources, colors, offsets, strict=False), start=1
        ):
            r95 = src.pos_err_95_deg
            r95_min = src.pos_err_95_minor_deg or r95
            pa95 = src.pos_err_95_pa_deg or 0.0
            if r95 is not None and r95 > 0.0 and r95_min is not None:
                era, edec = _sky_ellipse_radec(src.ra_deg, src.dec_deg, r95, r95_min, pa95)
                ax.fill(era, edec, color=color, alpha=0.22, zorder=3)
                ax.plot(era, edec, color=color, linewidth=1.8, zorder=4)

            if show_68:
                r68 = src.pos_err_68_deg
                r68_min = src.pos_err_68_minor_deg or r68
                pa68 = src.pos_err_68_pa_deg or 0.0
                if r68 is not None and r68 > 0.0 and r68_min is not None:
                    e68_ra, e68_dec = _sky_ellipse_radec(
                        src.ra_deg, src.dec_deg, r68, r68_min, pa68
                    )
                    ax.plot(
                        e68_ra,
                        e68_dec,
                        color=color,
                        linestyle=":",
                        linewidth=1.2,
                        alpha=0.9,
                        zorder=4,
                    )

            # Extended source extent contour if available
            if src.is_extended and getattr(src._raw, "data_extended", None) is not None:
                de = src._raw.data_extended
                ext_maj = _finite_float(de.get("Model_SemiMajor"), unit="deg")
                ext_min = _finite_float(de.get("Model_SemiMinor"), unit="deg")
                ext_pa = _finite_float(de.get("Model_PosAng"), unit="deg") or 0.0
                if ext_maj is not None and ext_maj > 0.0:
                    xra, xdec = _sky_ellipse_radec(
                        src.ra_deg, src.dec_deg, ext_maj, ext_min or ext_maj, ext_pa
                    )
                    ax.plot(
                        xra,
                        xdec,
                        color=color,
                        linestyle="-.",
                        linewidth=1.5,
                        alpha=0.85,
                        zorder=3,
                    )

            err_txt = f", $r_{{95}}={r95:.3f}^\\circ$" if r95 is not None else ""
            assoc_txt = f" [{src.assoc1}]" if src.assoc1 else ""
            ax.scatter(
                [src.ra_deg],
                [src.dec_deg],
                marker="o",
                s=65,
                color=color,
                edgecolors="white",
                linewidths=0.9,
                zorder=5,
                label=f"{idx}. {src.name}{assoc_txt} ({src.signif_avg:.1f}$\\sigma${err_txt})",
            )

            if show_labels:
                ha = "center" if ox == 0 else ("left" if ox > 0 else "right")
                va = "bottom" if oy >= 0 else "top"
                ax.annotate(
                    f"{idx}: {src.name}",
                    xy=(src.ra_deg, src.dec_deg),
                    xytext=(ox, oy),
                    textcoords="offset points",
                    fontsize=12.5 * font_scale,
                    fontweight="bold",
                    color=color,
                    ha=ha,
                    va=va,
                    bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
                    zorder=7,
                )

        dra_lim = pad_deg / cos_dec0
        ax.set_xlim(center_ra_deg + dra_lim, center_ra_deg - dra_lim)
        ax.set_ylim(center_dec_deg - pad_deg, center_dec_deg + pad_deg)
        ax.set_aspect(1.0 / cos_dec0, adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.35, color="#888888")
        ax.set_xlabel("R.A. (ICRS) [deg]")
        ax.set_ylabel("Decl. (ICRS) [deg]")

        if title is None:
            cat_label = sources[0].catalog if sources else "Fermi-LAT"
            title = (
                f"{cat_label} Positions & 95% Error Ellipses "
                f"($N={len(sources)}$)"
            )
        ax.set_title(title, pad=12)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=1 if len(sources) <= 4 else 2,
            borderaxespad=0.0,
            handletextpad=0.5,
            columnspacing=1.2,
        )

        if save_path is not None:
            out = Path(save_path).expanduser().resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig, ax


def _eval_model_e2dnde(
    model: Any,
    energies_mev: Any,
    *,
    with_error: bool = False,
) -> tuple[Any, Any | None, Any | None]:
    """Evaluate Gammapy ``SpectralModel`` as ``E^2 dN/dE`` in ``erg cm^-2 s^-1``."""
    import astropy.units as u

    energies_q = energies_mev * u.MeV
    mev_to_erg = 1.602176634e-6
    scale = (energies_mev**2) * mev_to_erg

    if with_error and hasattr(model, "evaluate_error"):
        try:
            res = model.evaluate_error(energies_q)
            val = res[0].to_value("cm-2 s-1 MeV-1") * scale
            errn = res[1].to_value("cm-2 s-1 MeV-1") * scale
            errp = res[2].to_value("cm-2 s-1 MeV-1") * scale
            return val, errn, errp
        except (NotImplementedError, ValueError):
            pass

    dnde = model(energies_q).to_value("cm-2 s-1 MeV-1")
    return dnde * scale, None, None


def _draw_source_flux_points(
    ax: Any,
    src: CatalogSource,
    color: str,
    *,
    marker_size: float = 6.5,
    elinewidth: float = 1.6,
) -> tuple[float | None, float | None]:
    """Draw 8-band FluxPoints (detections + 95% UL arrows) and return balanced y-bounds."""
    det_vals: list[float] = []
    ul_vals: list[float] = []
    for row in src.flux_points_rows():
        eref = row["eref_mev"] / 1000.0
        emin = row["emin_mev"] / 1000.0
        emax = row["emax_mev"] / 1000.0
        xerr = [[eref - emin], [emax - eref]]

        if row["is_ul"]:
            ul = row["e2dnde_ul_erg"]
            if ul is None or ul <= 0.0:
                continue
            ul_vals.append(ul)
            ax.errorbar(
                [eref],
                [ul],
                xerr=xerr,
                yerr=[[ul * 0.32], [0.0]],
                uplims=[True],
                fmt="none",
                color=color,
                elinewidth=elinewidth * 0.85,
                alpha=0.72,
                capsize=0,
                zorder=4,
            )
        else:
            val = row["e2dnde_erg"]
            if val is None or val <= 0.0:
                continue
            errn = row["e2dnde_errn_erg"] or 0.0
            errp = row["e2dnde_errp_erg"] or 0.0
            det_vals.extend([max(val - errn, val * 0.25), val + errp])
            ax.errorbar(
                [eref],
                [val],
                xerr=xerr,
                yerr=[[min(errn, val * 0.95)], [errp]],
                fmt="o",
                color=color,
                markersize=marker_size,
                markeredgecolor="white",
                markeredgewidth=0.7,
                elinewidth=elinewidth,
                capsize=2.5,
                zorder=5,
            )

    if det_vals:
        y_hi = max(max(det_vals), *(v for v in ul_vals if v <= max(det_vals) * 20.0))
        y_floor = max(det_vals) * 2e-4
        y_lo = max(min(det_vals), y_floor)
        return y_lo, y_hi
    if ul_vals:
        return min(ul_vals), max(ul_vals)
    return None, None


def plot_seds(
    sources: Sequence[CatalogSource],
    *,
    layout: str = "grid",
    energy_range_gev: tuple[float, float] = (0.05, 1000.0),
    show_all_models: bool = True,
    show_error_band: bool = True,
    ncols: int = 2,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    font_scale: float = 1.0,
    save_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Plot publication-quality SEDs (``E^2 dN/dE``) for a sequence of catalog sources.

    Parameters
    ----------
    layout:
        ``"grid"`` creates one dedicated panel per source (showing preferred model + 1σ error
        band + optional PL/LP/PLEC4 alternatives and curvature significance);
        ``"overlay"`` plots all sources together on a single axes for direct brightness comparison.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if layout not in {"grid", "overlay"}:
        raise ValueError(f"layout must be 'grid' or 'overlay', got {layout!r}.")
    if not sources:
        raise ValueError("Cannot plot SEDs for an empty source list.")

    emin_gev, emax_gev = energy_range_gev
    energies_mev = np.geomspace(emin_gev * 1000.0, emax_gev * 1000.0, 120)
    energies_gev = energies_mev / 1000.0
    colors = _source_colors(sources)

    with publication_style(font_scale=font_scale):
        if layout == "overlay":
            fig, ax = plt.subplots(figsize=figsize or (9.5, 6.8))
            y_lo_all: list[float] = []
            y_hi_all: list[float] = []

            for idx, (src, color) in enumerate(zip(sources, colors, strict=False), start=1):
                pref = src.spectral.preferred
                val, errn, errp = _eval_model_e2dnde(
                    pref.model, energies_mev, with_error=show_error_band
                )
                lbl = (
                    f"{idx}. {src.name} "
                    f"({src.spectral.preferred_type}, {src.signif_avg:.1f}$\\sigma$)"
                )
                ax.plot(
                    energies_gev,
                    val,
                    color=color,
                    linewidth=2.3,
                    label=lbl,
                    zorder=4,
                )
                if show_error_band and errn is not None and errp is not None:
                    lo = np.maximum(val - errn, 1e-30)
                    hi = val + errp
                    ax.fill_between(energies_gev, lo, hi, color=color, alpha=0.16, zorder=2)

                ylo, yhi = _draw_source_flux_points(ax, src, color, marker_size=6.0)
                if ylo is not None and yhi is not None:
                    y_lo_all.append(ylo)
                    y_hi_all.append(yhi)

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(emin_gev * 0.85, emax_gev * 1.15)
            if y_lo_all and y_hi_all:
                ax.set_ylim(min(y_lo_all) * 0.25, max(y_hi_all) * 3.5)
            ax.grid(True, which="major", linestyle=":", alpha=0.35, color="#888888")
            ax.set_xlabel("Energy [GeV]")
            ax.set_ylabel(r"$E^2\,dN/dE\ [\mathrm{erg\ cm^{-2}\ s^{-1}}]$")
            ax.set_title(
                title or f"{sources[0].catalog} Spectral Energy Distributions ($N={len(sources)}$)",
                pad=12,
            )
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=1 if len(sources) <= 3 else 2,
                borderaxespad=0.0,
            )
            axes_out: Any = ax
        else:
            n = len(sources)
            eff_cols = min(max(1, ncols), n)
            nrows = math.ceil(n / eff_cols)
            default_size = (6.6 * eff_cols, 4.9 * nrows)
            fig, axes = plt.subplots(
                nrows,
                eff_cols,
                figsize=figsize or default_size,
                squeeze=False,
                constrained_layout=True,
            )
            flat_axes = list(axes.flat)

            for idx, (ax, src, color) in enumerate(
                zip(flat_axes, sources, colors, strict=False), start=1
            ):
                # Draw alternative fits first (subtle dashed/dotted), then preferred solid
                for mtype, fit in src.spectral.models.items():
                    if not show_all_models and not fit.is_preferred:
                        continue
                    if fit.is_preferred:
                        continue
                    short, ls = _ALT_MODEL_STYLES.get(mtype, (mtype, "--"))
                    val_alt, _, _ = _eval_model_e2dnde(fit.model, energies_mev, with_error=False)
                    ax.plot(
                        energies_gev,
                        val_alt,
                        color="#666666",
                        linestyle=ls,
                        linewidth=1.5,
                        alpha=0.78,
                        label=short,
                        zorder=2,
                    )

                pref = src.spectral.preferred
                val, errn, errp = _eval_model_e2dnde(
                    pref.model, energies_mev, with_error=show_error_band
                )
                pref_short = _ALT_MODEL_STYLES.get(pref.model_type, (pref.model_type, "-"))[0]
                ax.plot(
                    energies_gev,
                    val,
                    color=color,
                    linewidth=2.4,
                    label=f"{pref_short} (preferred)",
                    zorder=4,
                )
                if show_error_band and errn is not None and errp is not None:
                    lo = np.maximum(val - errn, 1e-30)
                    hi = val + errp
                    ax.fill_between(energies_gev, lo, hi, color=color, alpha=0.18, zorder=3)

                ylo, yhi = _draw_source_flux_points(ax, src, color, marker_size=6.5)

                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlim(emin_gev * 0.85, emax_gev * 1.15)
                if ylo is not None and yhi is not None:
                    ax.set_ylim(ylo * 0.25, yhi * 4.0)
                ax.grid(True, which="major", linestyle=":", alpha=0.35, color="#888888")

                sep_str = (
                    ""
                    if src.separation_deg is None
                    else f", $d={src.separation_deg:.2f}^\\circ$"
                )
                assoc = f" — {src.assoc1}" if src.assoc1 else ""
                ax.set_title(
                    f"{idx}. {src.name}{assoc}\n"
                    f"({src.signif_avg:.1f}$\\sigma${sep_str})",
                    pad=8,
                )

                # Curvature / TS info box in lower-left corner
                info_parts: list[str] = []
                lp = src.spectral.log_parabola
                plec = src.spectral.plec
                if lp is not None and lp.sig_curv is not None:
                    info_parts.append(rf"$\sigma_{{\mathrm{{LP}}}}={lp.sig_curv:.1f}$")
                if plec is not None and plec.sig_curv is not None:
                    info_parts.append(rf"$\sigma_{{\mathrm{{PLEC}}}}={plec.sig_curv:.1f}$")
                info_parts.append(rf"$\Sigma\mathrm{{TS}}={src.ts_band_sum:.0f}$")
                ax.text(
                    0.03,
                    0.05,
                    "  ".join(info_parts),
                    transform=ax.transAxes,
                    fontsize=11.5 * font_scale,
                    color="#333333",
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "fc": "white",
                        "ec": "#CCCCCC",
                        "alpha": 0.9,
                    },
                    zorder=6,
                )
                ax.legend(loc="upper right", fontsize=11.5 * font_scale, handlelength=2.2)

                row_idx = (idx - 1) // eff_cols
                col_idx = (idx - 1) % eff_cols
                if row_idx == nrows - 1 or idx + eff_cols > n:
                    ax.set_xlabel("Energy [GeV]")
                if col_idx == 0:
                    ax.set_ylabel(r"$E^2\,dN/dE\ [\mathrm{erg\ cm^{-2}\ s^{-1}}]$")

            for unused in flat_axes[n:]:
                unused.set_visible(False)

            if title:
                fig.suptitle(title, fontsize=17.5 * font_scale, y=1.02)
            axes_out = axes

        if save_path is not None:
            out = Path(save_path).expanduser().resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig, axes_out


def plot_field_overview(
    sources: Sequence[CatalogSource],
    *,
    center_ra_deg: float,
    center_dec_deg: float,
    radius_deg: float | None = None,
    center_label: str = "Target",
    sed_layout: str = "grid",
    show_all_models: bool = True,
    show_error_band: bool = True,
    font_scale: float = 1.0,
    out_dir: str | Path | None = None,
    prefix: str = "catalog_field",
    fmt: str = "png",
) -> dict[str, Any]:
    """Generate both publication figures (positions + SEDs) with synchronized colors.

    If ``out_dir`` is provided, saves ``<prefix>_positions.<fmt>`` and ``<prefix>_seds.<fmt>``
    and includes their resolved paths in the returned dictionary.
    """
    pos_path: Path | None = None
    sed_path: Path | None = None
    if out_dir is not None:
        root = Path(out_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        ext = fmt.lstrip(".")
        pos_path = root / f"{prefix}_positions.{ext}"
        sed_path = root / f"{prefix}_seds.{ext}"

    fig_pos, ax_pos = plot_positions(
        sources,
        center_ra_deg=center_ra_deg,
        center_dec_deg=center_dec_deg,
        radius_deg=radius_deg,
        center_label=center_label,
        font_scale=font_scale,
        save_path=pos_path,
    )
    if not sources:
        return {
            "positions_fig": fig_pos,
            "positions_ax": ax_pos,
            "positions_path": pos_path,
            "seds_fig": None,
            "seds_ax": None,
            "seds_path": None,
        }

    fig_sed, ax_sed = plot_seds(
        sources,
        layout=sed_layout,
        show_all_models=show_all_models,
        show_error_band=show_error_band,
        font_scale=font_scale,
        save_path=sed_path,
    )
    return {
        "positions_fig": fig_pos,
        "positions_ax": ax_pos,
        "positions_path": pos_path,
        "seds_fig": fig_sed,
        "seds_ax": ax_sed,
        "seds_path": sed_path,
    }
