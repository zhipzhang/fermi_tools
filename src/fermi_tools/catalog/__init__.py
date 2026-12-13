"""Fermi-LAT 4FGL-DR4 / FL16Y catalog lookup, cone query, and Gammapy-backed source models."""

from __future__ import annotations

from .lookup import (
    BUILTIN_CATALOG_FILES,
    EXTENDED_TEMPLATE_SUBDIRS,
    CatalogSourceMatch,
    galactic_to_icrs,
    lookup_catalog_source,
    resolve_catalog_path,
    sanitize_target_id,
)
from .models import CatalogSource, CatalogSpectral, SpectralFit, normalize_spectral_type
from .plotting import (
    ACADEMIC_COLORS,
    plot_field_overview,
    plot_positions,
    plot_seds,
    publication_style,
)
from .query import FermiCatalog, load_catalog, query_nearby_sources

__all__ = [
    "ACADEMIC_COLORS",
    "BUILTIN_CATALOG_FILES",
    "EXTENDED_TEMPLATE_SUBDIRS",
    "CatalogSource",
    "CatalogSourceMatch",
    "CatalogSpectral",
    "FermiCatalog",
    "SpectralFit",
    "galactic_to_icrs",
    "load_catalog",
    "lookup_catalog_source",
    "normalize_spectral_type",
    "plot_field_overview",
    "plot_positions",
    "plot_seds",
    "publication_style",
    "query_nearby_sources",
    "resolve_catalog_path",
    "sanitize_target_id",
]
