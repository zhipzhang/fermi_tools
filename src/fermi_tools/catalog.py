"""Fermi-LAT catalog source lookup and coordinate conversion helpers."""

from __future__ import annotations

import importlib.util
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Canonical Fermi-LAT catalog aliases shipped with fermipy's data/catalogs directory.
BUILTIN_CATALOG_FILES: dict[str, str] = {
    "3FGL": "gll_psc_v16.fit",
    "2FHL": "gll_psch_v08.fit",
    "4FGL": "gll_psc_v20.fit",
    "4FGL-DR2": "gll_psc_v27.fit",
    "4FGL-DR3": "gll_psc_v29.fit",
    "4FGL-DR4": "gll_psc_v35.fit",
    "FL16Y": "gll_psc_v41.fit",
}

_BUILTIN_LOOKUP: dict[str, str] = {k.upper(): v for k, v in BUILTIN_CATALOG_FILES.items()}
_PRIMARY_NAME_COLS: tuple[str, ...] = ("Source_Name", "NickName", "NAME")
_ASSOC_NAME_COLS: tuple[str, ...] = (
    "ASSOC1",
    "ASSOC2",
    "ASSOC_4FGL",
    "ASSOC_FGL",
    "ASSOC_FHL",
    "ASSOC",
)
_RA_COLS: tuple[str, ...] = ("RAJ2000", "RA")
_DEC_COLS: tuple[str, ...] = ("DEJ2000", "DEC")


@dataclass(frozen=True)
class CatalogSourceMatch:
    """Resolved catalog entry for a Fermi-LAT source lookup."""

    query_name: str
    source_name: str
    matched_column: str
    ra_deg: float
    dec_deg: float
    catalog_spec: str
    catalog_path: Path


def _fermipy_catalog_dir() -> Path | None:
    spec = importlib.util.find_spec("fermipy")
    if spec is None or not spec.submodule_search_locations:
        return None
    cand = Path(next(iter(spec.submodule_search_locations))) / "data" / "catalogs"
    return cand if cand.is_dir() else None


def resolve_catalog_path(catalog_spec: str | Path) -> Path:
    """Resolve a Fermi catalog alias (e.g. ``"4FGL-DR4"``, ``"FL16Y"``) or FITS file path."""
    raw = str(catalog_spec).strip()
    if not raw:
        raise ValueError("Catalog specification must be a non-empty alias or FITS file path.")

    alias_filename = _BUILTIN_LOOKUP.get(raw.upper())
    if alias_filename is not None:
        cat_dir = _fermipy_catalog_dir()
        if cat_dir is None:
            raise FileNotFoundError(
                f"Cannot resolve built-in catalog {raw!r}: 'fermipy' data/catalogs directory "
                "was not found. Pass an explicit FITS file path instead."
            )
        cat_path = (cat_dir / alias_filename).resolve()
        if not cat_path.is_file():
            raise FileNotFoundError(
                f"Built-in catalog {raw!r} expected at {cat_path}, but the file does not exist."
            )
        return cat_path

    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct.resolve()

    cat_dir = _fermipy_catalog_dir()
    if cat_dir is not None and not direct.is_absolute():
        bundled = cat_dir / raw
        if bundled.is_file():
            return bundled.resolve()

    known = ", ".join(sorted(BUILTIN_CATALOG_FILES))
    raise FileNotFoundError(
        f"Catalog file not found for {raw!r}. Pass a valid FITS path or one of the built-in "
        f"aliases: {known}."
    )


def _normalize_source_key(value: Any) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    return " ".join(text.strip().split()).casefold()


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _pick_column(available: set[str], candidates: tuple[str, ...]) -> str | None:
    by_upper = {col.upper(): col for col in available}
    for cand in candidates:
        if cand in available:
            return cand
        if cand.upper() in by_upper:
            return by_upper[cand.upper()]
    return None


def lookup_catalog_source(
    source_name: str,
    catalog_spec: str | Path,
) -> CatalogSourceMatch:
    """Look up a source's ICRS ``(ra_deg, dec_deg)`` in a Fermi-LAT FITS catalog.

    Matches primary catalog names (``Source_Name``) first; if not found, checks standard
    association columns (``ASSOC1``, ``ASSOC2``, ``ASSOC_4FGL``, ``ASSOC_FGL``, ``ASSOC_FHL``)
    and rejects ambiguous matches.
    """
    from astropy.io import fits

    query = source_name.strip()
    if not query:
        raise ValueError("Catalog source name must be non-empty.")

    catalog_path = resolve_catalog_path(catalog_spec)
    query_key = _normalize_source_key(query)

    with fits.open(catalog_path) as hdul:
        if "LAT_Point_Source_Catalog" in hdul:
            table_hdu = hdul["LAT_Point_Source_Catalog"]
        elif len(hdul) > 1 and hdul[1].data is not None:
            table_hdu = hdul[1]
        else:
            raise ValueError(f"Catalog FITS file {catalog_path} has no readable source table HDU.")

        data = table_hdu.data
        col_names = set(data.columns.names)
        ra_col = _pick_column(col_names, _RA_COLS)
        dec_col = _pick_column(col_names, _DEC_COLS)
        primary_col = _pick_column(col_names, _PRIMARY_NAME_COLS)
        if ra_col is None or dec_col is None or primary_col is None:
            raise ValueError(
                f"Catalog {catalog_path} is missing required columns "
                f"(found primary={primary_col!r}, ra={ra_col!r}, dec={dec_col!r})."
            )

        primary_values = data[primary_col]
        matched_indices: list[int] = []
        matched_col = primary_col
        for idx, raw_val in enumerate(primary_values):
            if _normalize_source_key(raw_val) == query_key:
                matched_indices.append(idx)

        if not matched_indices:
            assoc_hits: dict[int, list[str]] = {}
            for assoc_cand in _ASSOC_NAME_COLS:
                col = _pick_column(col_names, (assoc_cand,))
                if col is None:
                    continue
                for idx, raw_val in enumerate(data[col]):
                    if _normalize_source_key(raw_val) == query_key:
                        assoc_hits.setdefault(idx, []).append(col)
            if assoc_hits:
                matched_indices = sorted(assoc_hits)
                if len(matched_indices) == 1:
                    matched_col = assoc_hits[matched_indices[0]][0]
                else:
                    cols_used = sorted({c for cols in assoc_hits.values() for c in cols})
                    matched_col = "/".join(cols_used)

        if not matched_indices:
            raise ValueError(
                f"Source {query!r} was not found in catalog {str(catalog_spec)!r} ({catalog_path})."
            )
        if len(matched_indices) > 1:
            names = ", ".join(_decode_str(primary_values[i]) for i in matched_indices[:5])
            raise ValueError(
                f"Source {query!r} matched {len(matched_indices)} entries via column "
                f"{matched_col!r} in {catalog_path}: {names}. Specify the exact Source_Name."
            )

        row_idx = matched_indices[0]
        ra_deg = float(data[ra_col][row_idx])
        dec_deg = float(data[dec_col][row_idx])
        canonical_name = _decode_str(primary_values[row_idx])

    if not math.isfinite(ra_deg) or not math.isfinite(dec_deg):
        raise ValueError(
            f"Catalog entry {canonical_name!r} in {catalog_path} has non-finite coordinates "
            f"(ra={ra_deg!r}, dec={dec_deg!r})."
        )
    ra_deg = ra_deg % 360.0
    if not (-90.0 <= dec_deg <= 90.0):
        raise ValueError(
            f"Catalog entry {canonical_name!r} in {catalog_path} has invalid dec={dec_deg!r}."
        )

    return CatalogSourceMatch(
        query_name=query,
        source_name=canonical_name,
        matched_column=matched_col,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        catalog_spec=str(catalog_spec),
        catalog_path=catalog_path,
    )


def galactic_to_icrs(glon_deg: float, glat_deg: float) -> tuple[float, float]:
    """Convert Galactic coordinates ``(glon_deg, glat_deg)`` to ICRS ``(ra_deg, dec_deg)``."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    coord = SkyCoord(l=float(glon_deg) * u.deg, b=float(glat_deg) * u.deg, frame="galactic").icrs
    return float(coord.ra.deg % 360.0), float(coord.dec.deg)


def sanitize_target_id(raw_name: str) -> str:
    """Derive a filesystem-safe target identifier from a catalog source name."""
    cleaned = re.sub(r"\s+", "_", raw_name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._+-]", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    if not cleaned or not cleaned[0].isalnum():
        raise ValueError(
            f"Cannot derive a valid target id from {raw_name!r}; please set 'id' explicitly."
        )
    return cleaned
