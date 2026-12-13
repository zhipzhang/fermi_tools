"""Fermi-LAT 4FGL-DR4 / FL16Y catalog loader and cone-search query engine."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .lookup import (
    ASSOC_NAME_COLS,
    canonical_catalog_name,
    decode_str,
    normalize_source_key,
    resolve_catalog_path,
    resolve_extended_template_dirs,
)
from .models import CatalogSource


def _angular_separation_deg(
    ra1_deg: float, dec1_deg: float, ra2_arr: Any, dec2_arr: Any
) -> Any:
    """Vectorized spherical great-circle angular separation (deg) using atan2."""
    import numpy as np

    r1 = math.radians(ra1_deg)
    d1 = math.radians(dec1_deg)
    r2 = np.deg2rad(ra2_arr)
    d2 = np.deg2rad(dec2_arr)
    dra = r2 - r1
    sin_d1, cos_d1 = math.sin(d1), math.cos(d1)
    sin_d2, cos_d2 = np.sin(d2), np.cos(d2)
    num = np.hypot(cos_d2 * np.sin(dra), cos_d1 * sin_d2 - sin_d1 * cos_d2 * np.cos(dra))
    den = sin_d1 * sin_d2 + cos_d1 * cos_d2 * np.cos(dra)
    return np.rad2deg(np.arctan2(num, den))


class FermiCatalog:
    """In-memory ``4FGL-DR4`` / ``FL16Y`` catalog backed by Gammapy ``SourceCatalog4FGL``."""

    def __init__(
        self,
        *,
        name: str,
        path: Path,
        gammapy_catalog: Any,
        extended_template_dirs: tuple[Path, ...],
    ) -> None:
        import numpy as np

        self.name = name
        self.path = path
        self._gcat = gammapy_catalog
        self._extended_template_dirs = extended_template_dirs

        tab = gammapy_catalog.table
        self.n_sources = len(tab)
        self._ra_deg = np.asarray(tab["RAJ2000"], dtype=float)
        self._dec_deg = np.asarray(tab["DEJ2000"], dtype=float)
        self._signif = np.nan_to_num(np.asarray(tab["Signif_Avg"], dtype=float), nan=0.0)
        self._names = [decode_str(v) for v in tab["Source_Name"]]
        self._ext_names = (
            [decode_str(v) for v in tab["Extended_Source_Name"]]
            if "Extended_Source_Name" in tab.colnames
            else [""] * self.n_sources
        )
        self._primary_index: dict[str, int] = {
            normalize_source_key(n): idx for idx, n in enumerate(self._names) if n
        }

        assoc_map: dict[str, set[int]] = {}
        for col in ASSOC_NAME_COLS:
            if col not in tab.colnames:
                continue
            for idx, raw_val in enumerate(tab[col]):
                text = decode_str(raw_val)
                if text:
                    assoc_map.setdefault(normalize_source_key(text), set()).add(idx)
        self._assoc_index: dict[str, tuple[int, ...]] = {
            k: tuple(sorted(v)) for k, v in assoc_map.items()
        }

    @classmethod
    def _load_resolved(
        cls,
        *,
        catalog_spec: str | Path,
        cat_path: Path,
        cat_name: str,
        extended_templates_dir: str | Path | None = None,
    ) -> FermiCatalog:
        from gammapy.catalog import SourceCatalog4FGL

        ext_dirs = resolve_extended_template_dirs(
            catalog_spec, cat_path, explicit_dir=extended_templates_dir
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gcat = SourceCatalog4FGL(str(cat_path))
        return cls(
            name=cat_name,
            path=cat_path,
            gammapy_catalog=gcat,
            extended_template_dirs=ext_dirs,
        )

    @classmethod
    def load(
        cls,
        catalog: str | Path = "4FGL-DR4",
        *,
        extended_templates_dir: str | Path | None = None,
    ) -> FermiCatalog:
        """Load ``"4FGL-DR4"``, ``"FL16Y"``, or a compatible local 4FGL-schema FITS file."""
        cat_path = resolve_catalog_path(catalog)
        cat_name = canonical_catalog_name(catalog)
        return cls._load_resolved(
            catalog_spec=catalog,
            cat_path=cat_path,
            cat_name=cat_name,
            extended_templates_dir=extended_templates_dir,
        )

    def _wrap_index(self, index: int, *, separation_deg: float | None = None) -> CatalogSource:
        return CatalogSource(
            self._gcat[int(index)],
            catalog=self.name,
            extended_template_dirs=self._extended_template_dirs,
            separation_deg=separation_deg,
        )

    def get_source(self, name: str) -> CatalogSource:
        """Look up one source by ``Source_Name`` or unambiguous association name."""
        key = normalize_source_key(name)
        if not key:
            raise ValueError("Source name must be non-empty.")

        idx = self._primary_index.get(key)
        if idx is not None:
            return self._wrap_index(idx)

        hits = self._assoc_index.get(key, ())
        if len(hits) == 1:
            return self._wrap_index(hits[0])
        if len(hits) > 1:
            names = ", ".join(self._names[i] for i in hits[:5])
            raise ValueError(
                f"Source {name!r} matched {len(hits)} entries in {self.name}: {names}. "
                "Specify the exact Source_Name."
            )
        raise KeyError(f"Source {name!r} not found in catalog {self.name} ({self.path}).")

    def __getitem__(self, name: str) -> CatalogSource:
        return self.get_source(name)

    def __len__(self) -> int:
        return self.n_sources

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        min_signif: float | None = None,
        only_extended: bool = False,
        max_sources: int | None = None,
    ) -> list[CatalogSource]:
        """Return catalog sources within ``radius_deg`` of ``(ra_deg, dec_deg)``, sorted by sep."""
        import numpy as np

        if not math.isfinite(ra_deg) or not math.isfinite(dec_deg):
            raise ValueError(f"Coordinates must be finite, got ra={ra_deg!r}, dec={dec_deg!r}.")
        if not (-90.0 <= dec_deg <= 90.0):
            raise ValueError(f"dec_deg must be in [-90, 90], got {dec_deg!r}.")
        if not math.isfinite(radius_deg) or not (0.0 <= radius_deg <= 180.0):
            raise ValueError(f"radius_deg must be in [0, 180], got {radius_deg!r}.")
        if min_signif is not None and not math.isfinite(min_signif):
            raise ValueError(f"min_signif must be finite, got {min_signif!r}.")
        if max_sources is not None and max_sources < 1:
            raise ValueError(f"max_sources must be >= 1, got {max_sources!r}.")

        seps = _angular_separation_deg(ra_deg % 360.0, dec_deg, self._ra_deg, self._dec_deg)
        mask = seps <= radius_deg
        if min_signif is not None:
            mask = mask & (self._signif >= min_signif)
        if only_extended:
            ext_mask = np.fromiter((bool(e) for e in self._ext_names), dtype=bool, count=len(seps))
            mask = mask & ext_mask

        indices = np.flatnonzero(mask)
        if len(indices) == 0:
            return []

        order = np.argsort(seps[indices], kind="stable")
        ordered_indices = indices[order]
        if max_sources is not None:
            ordered_indices = ordered_indices[:max_sources]

        return [
            self._wrap_index(int(i), separation_deg=float(seps[i]))
            for i in ordered_indices
        ]

    @staticmethod
    def to_gammapy_models(
        sources: Sequence[CatalogSource],
        *,
        model_type: str | None = None,
    ) -> Any:
        """Convert a sequence of ``CatalogSource`` objects into a Gammapy ``Models`` container."""
        from gammapy.modeling.models import Models

        return Models([src.build_sky_model(model_type) for src in sources])


@lru_cache(maxsize=4)
def _load_cached(
    resolved_path: Path,
    catalog_spec_str: str,
    name: str,
    explicit_ext_dir: Path | None,
) -> FermiCatalog:
    return FermiCatalog._load_resolved(
        catalog_spec=catalog_spec_str,
        cat_path=resolved_path,
        cat_name=name,
        extended_templates_dir=explicit_ext_dir,
    )


def load_catalog(
    catalog: str | Path | FermiCatalog = "4FGL-DR4",
    *,
    extended_templates_dir: str | Path | None = None,
) -> FermiCatalog:
    """Return a ``FermiCatalog`` instance (passing an existing instance returns it as-is)."""
    if isinstance(catalog, FermiCatalog):
        return catalog
    path = resolve_catalog_path(catalog)
    name = canonical_catalog_name(catalog)
    ext_dir = (
        Path(extended_templates_dir).expanduser().resolve() if extended_templates_dir else None
    )
    return _load_cached(path, str(catalog), name, ext_dir)


def query_nearby_sources(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    catalog: str | Path | FermiCatalog = "4FGL-DR4",
    min_signif: float | None = None,
    only_extended: bool = False,
    max_sources: int | None = None,
) -> list[CatalogSource]:
    """Convenience wrapper: query ``4FGL-DR4`` / ``FL16Y`` sources within ``radius_deg``."""
    cat = load_catalog(catalog)
    return cat.query_cone(
        ra_deg,
        dec_deg,
        radius_deg,
        min_signif=min_signif,
        only_extended=only_extended,
        max_sources=max_sources,
    )
