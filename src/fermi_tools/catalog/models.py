"""Structured Fermi-LAT catalog source models backed by Gammapy."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from .lookup import decode_str

_MODEL_TYPE_ALIASES: dict[str, str] = {
    "pl": "PowerLaw",
    "powerlaw": "PowerLaw",
    "power_law": "PowerLaw",
    "lp": "LogParabola",
    "logparabola": "LogParabola",
    "log_parabola": "LogParabola",
    "plec": "PLSuperExpCutoff4",
    "plec4": "PLSuperExpCutoff4",
    "plsuperexpcutoff": "PLSuperExpCutoff4",
    "plsuperexpcutoff4": "PLSuperExpCutoff4",
    "superexpcutoff": "PLSuperExpCutoff4",
}

_TEMPLATE_MORPH_TYPES = frozenset({"Map", "Ring", "2D Gaussian x2"})


def normalize_spectral_type(raw: str) -> str:
    """Normalize catalog or user spectral model name to a canonical identifier."""
    key = raw.strip().lower().replace("-", "").replace(" ", "")
    canonical = _MODEL_TYPE_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported spectral model type {raw!r}. "
            "Use 'PowerLaw' ('pl'), 'LogParabola' ('lp'), or 'PLSuperExpCutoff4' ('plec')."
        )
    return canonical


def _is_masked(value: Any) -> bool:
    import numpy as np

    return bool(np.ma.is_masked(value))


def _finite_float(value: Any, *, unit: str | None = None) -> float | None:
    from astropy.units import UnitConversionError

    if value is None or _is_masked(value):
        return None
    if hasattr(value, "to_value"):
        try:
            raw = float(value.to_value(unit) if unit else value.value)
        except (TypeError, ValueError, UnitConversionError):
            return None
    else:
        try:
            raw = float(value)
        except (TypeError, ValueError):
            return None
    return raw if math.isfinite(raw) else None


def _float_or_nan(value: Any, *, unit: str | None = None) -> float:
    val = _finite_float(value, unit=unit)
    return math.nan if val is None else val


def _safe_error(value: Any) -> float:
    val = _finite_float(value)
    return 0.0 if val is None else abs(val)


def _build_power_law_fit(data: Mapping[str, Any], *, is_preferred: bool) -> SpectralFit | None:
    from gammapy.modeling.models import Model

    e0 = _finite_float(data.get("Pivot_Energy"), unit="MeV")
    amp = _finite_float(data.get("PL_Flux_Density"))
    idx = _finite_float(data.get("PL_Index"))
    if e0 is None or e0 <= 0.0 or amp is None or idx is None:
        return None

    model = Model.create(
        "PowerLawSpectralModel",
        "spectral",
        reference=data["Pivot_Energy"],
        amplitude=data["PL_Flux_Density"],
        index=idx,
    )
    model.parameters["amplitude"].error = _safe_error(data.get("Unc_PL_Flux_Density"))
    model.parameters["index"].error = _safe_error(data.get("Unc_PL_Index"))
    return SpectralFit(model_type="PowerLaw", is_preferred=is_preferred, model=model)


def _build_log_parabola_fit(data: Mapping[str, Any], *, is_preferred: bool) -> SpectralFit | None:
    from gammapy.modeling.models import Model

    e0 = _finite_float(data.get("Pivot_Energy"), unit="MeV")
    amp = _finite_float(data.get("LP_Flux_Density"))
    alpha = _finite_float(data.get("LP_Index"))
    beta = _finite_float(data.get("LP_beta"))
    if e0 is None or e0 <= 0.0 or amp is None or alpha is None or beta is None:
        return None

    model = Model.create(
        "LogParabolaSpectralModel",
        "spectral",
        reference=data["Pivot_Energy"],
        amplitude=data["LP_Flux_Density"],
        alpha=alpha,
        beta=beta,
    )
    model.parameters["amplitude"].error = _safe_error(data.get("Unc_LP_Flux_Density"))
    model.parameters["alpha"].error = _safe_error(data.get("Unc_LP_Index"))
    model.parameters["beta"].error = _safe_error(data.get("Unc_LP_beta"))
    return SpectralFit(
        model_type="LogParabola",
        is_preferred=is_preferred,
        model=model,
        sig_curv=_finite_float(data.get("LP_SigCurv")),
        epeak_mev=_finite_float(data.get("LP_EPeak"), unit="MeV"),
        epeak_err_mev=_finite_float(data.get("Unc_LP_EPeak"), unit="MeV"),
    )


def _build_plec_fit(data: Mapping[str, Any], *, is_preferred: bool) -> SpectralFit | None:
    from gammapy.modeling.models import Model

    e0 = _finite_float(data.get("Pivot_Energy"), unit="MeV")
    amp = _finite_float(data.get("PLEC_Flux_Density"))
    index_1 = _finite_float(data.get("PLEC_IndexS"))
    expfactor = _finite_float(data.get("PLEC_ExpfactorS"))
    index_2 = _finite_float(data.get("PLEC_Exp_Index"))
    if (
        e0 is None
        or e0 <= 0.0
        or amp is None
        or index_1 is None
        or expfactor is None
        or index_2 is None
    ):
        return None

    model = Model.create(
        "SuperExpCutoffPowerLaw4FGLDR3SpectralModel",
        "spectral",
        reference=data["Pivot_Energy"],
        amplitude=data["PLEC_Flux_Density"],
        index_1=index_1,
        index_2=index_2,
        expfactor=expfactor,
    )
    model.parameters["amplitude"].error = _safe_error(data.get("Unc_PLEC_Flux_Density"))
    model.parameters["index_1"].error = _safe_error(data.get("Unc_PLEC_IndexS"))
    model.parameters["index_2"].error = _safe_error(data.get("Unc_PLEC_Exp_Index"))
    model.parameters["expfactor"].error = _safe_error(data.get("Unc_PLEC_ExpfactorS"))
    return SpectralFit(
        model_type="PLSuperExpCutoff4",
        is_preferred=is_preferred,
        model=model,
        sig_curv=_finite_float(data.get("PLEC_SigCurv")),
        epeak_mev=_finite_float(data.get("PLEC_EPeak"), unit="MeV"),
        epeak_err_mev=_finite_float(data.get("Unc_PLEC_EPeak"), unit="MeV"),
    )


@dataclass(frozen=True)
class SpectralFit:
    """One spectral fit stored in 4FGL-DR4 / FL16Y, backed by a Gammapy ``SpectralModel``."""

    model_type: str
    is_preferred: bool
    model: Any
    sig_curv: float | None = None
    epeak_mev: float | None = None
    epeak_err_mev: float | None = None

    @property
    def ts_curv(self) -> float | None:
        """Curvature test statistic ``sig_curv ** 2`` (``None`` for ``PowerLaw``)."""
        return None if self.sig_curv is None else self.sig_curv**2

    def to_dict(self) -> dict[str, Any]:
        params: dict[str, dict[str, Any]] = {}
        for par in self.model.parameters:
            val = _finite_float(par.value)
            err = _finite_float(par.error)
            params[par.name] = {
                "value": val,
                "error": err,
                "unit": str(par.unit),
            }
        return {
            "model_type": self.model_type,
            "is_preferred": self.is_preferred,
            "sig_curv": self.sig_curv,
            "ts_curv": self.ts_curv,
            "epeak_mev": self.epeak_mev,
            "epeak_err_mev": self.epeak_err_mev,
            "parameters": params,
        }


class CatalogSpectral:
    """All spectral fits (``power_law``, ``log_parabola``, ``plec``) for one catalog source."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = data
        self.preferred_type = normalize_spectral_type(decode_str(data.get("SpectrumType")))
        self.pivot_energy_mev = _float_or_nan(data.get("Pivot_Energy"), unit="MeV")
        self.flux1000 = _float_or_nan(data.get("Flux1000"))
        self.flux1000_err = _finite_float(data.get("Unc_Flux1000"))
        self.energy_flux100 = _float_or_nan(data.get("Energy_Flux100"))
        self.energy_flux100_err = _finite_float(data.get("Unc_Energy_Flux100"))

    @cached_property
    def power_law(self) -> SpectralFit | None:
        return _build_power_law_fit(self._data, is_preferred=self.preferred_type == "PowerLaw")

    @cached_property
    def log_parabola(self) -> SpectralFit | None:
        return _build_log_parabola_fit(
            self._data, is_preferred=self.preferred_type == "LogParabola"
        )

    @cached_property
    def plec(self) -> SpectralFit | None:
        return _build_plec_fit(
            self._data, is_preferred=self.preferred_type == "PLSuperExpCutoff4"
        )

    @property
    def models(self) -> dict[str, SpectralFit]:
        """Dictionary of all available converged spectral fits for this source."""
        out: dict[str, SpectralFit] = {}
        for fit in (self.power_law, self.log_parabola, self.plec):
            if fit is not None:
                out[fit.model_type] = fit
        return out

    @property
    def preferred(self) -> SpectralFit:
        """Primary spectral fit selected by the catalog's ``SpectrumType``."""
        fit = self.get(self.preferred_type)
        return fit

    @property
    def preferred_model(self) -> Any:
        """Primary Gammapy ``SpectralModel``."""
        return self.preferred.model

    def get(self, model_type: str) -> SpectralFit:
        """Retrieve a spectral fit by name or alias (``'pl'``, ``'lp'``, ``'plec'``)."""
        canonical = normalize_spectral_type(model_type)
        mapping = {
            "PowerLaw": self.power_law,
            "LogParabola": self.log_parabola,
            "PLSuperExpCutoff4": self.plec,
        }
        fit = mapping[canonical]
        if fit is None:
            raise ValueError(
                f"Spectral fit {canonical!r} is not available (non-finite parameters in catalog)."
            )
        return fit

    def to_dict(self) -> dict[str, Any]:
        return {
            "preferred_type": self.preferred_type,
            "pivot_energy_mev": _finite_float(self.pivot_energy_mev),
            "flux1000": _finite_float(self.flux1000),
            "flux1000_err": self.flux1000_err,
            "energy_flux100": _finite_float(self.energy_flux100),
            "energy_flux100_err": self.energy_flux100_err,
            "models": {k: v.to_dict() for k, v in self.models.items()},
        }


class CatalogSource:
    """Rich Fermi-LAT catalog source backed by Gammapy spectral/spatial/SED models."""

    def __init__(
        self,
        raw_obj: Any,
        *,
        catalog: str,
        extended_template_dirs: tuple[Path, ...] = (),
        separation_deg: float | None = None,
    ) -> None:
        self._raw = raw_obj
        self._extended_template_dirs = extended_template_dirs
        d = raw_obj.data

        self.name = decode_str(d.get("Source_Name"))
        self.catalog = catalog
        self.ra_deg = _float_or_nan(d.get("RAJ2000"), unit="deg")
        self.dec_deg = _float_or_nan(d.get("DEJ2000"), unit="deg")
        self.glon_deg = _float_or_nan(d.get("GLON"), unit="deg")
        self.glat_deg = _float_or_nan(d.get("GLAT"), unit="deg")
        self.separation_deg = separation_deg

        self.pos_err_68_deg = _finite_float(d.get("Conf_68_SemiMajor"), unit="deg")
        self.pos_err_68_minor_deg = _finite_float(d.get("Conf_68_SemiMinor"), unit="deg")
        self.pos_err_68_pa_deg = _finite_float(d.get("Conf_68_PosAng"), unit="deg")
        self.pos_err_95_deg = _finite_float(d.get("Conf_95_SemiMajor"), unit="deg")
        self.pos_err_95_minor_deg = _finite_float(d.get("Conf_95_SemiMinor"), unit="deg")
        self.pos_err_95_pa_deg = _finite_float(d.get("Conf_95_PosAng"), unit="deg")
        self.extended_name = decode_str(d.get("Extended_Source_Name"))
        self.is_extended = bool(self.extended_name)
        self.class1 = decode_str(d.get("CLASS1"))
        self.class2 = decode_str(d.get("CLASS2"))
        self.assoc1 = decode_str(d.get("ASSOC1"))
        self.assoc2 = decode_str(d.get("ASSOC2"))
        self.assoc_tev = decode_str(d.get("ASSOC_TEV"))

        self.signif_avg = float(_finite_float(d.get("Signif_Avg")) or 0.0)
        self.variability_index = _finite_float(d.get("Variability_Index"))
        self.frac_variability = _finite_float(d.get("Frac_Variability"))
        self.signif_peak = _finite_float(d.get("Signif_Peak"))

        raw_sqrt_ts = d.get("Sqrt_TS_Band")
        if raw_sqrt_ts is not None:
            ts_vals: list[float] = []
            for x in raw_sqrt_ts:
                v = _finite_float(x)
                ts_vals.append(0.0 if v is None else v * v)
            self.ts_band: tuple[float, ...] = tuple(ts_vals)
        else:
            self.ts_band = ()
        self.ts_band_sum = float(sum(self.ts_band))

        if self.is_extended and getattr(raw_obj, "data_extended", None) is not None:
            self.spatial_type = decode_str(raw_obj.data_extended.get("Spatial_Function")) or "Point"
        else:
            self.spatial_type = "Point"

    @property
    def raw_data(self) -> Mapping[str, Any]:
        """Underlying catalog row dictionary for reading arbitrary extra FITS columns."""
        return self._raw.data

    @cached_property
    def spectral(self) -> CatalogSpectral:
        """All catalog spectral fits (``power_law``, ``log_parabola``, ``plec``) and curvature."""
        return CatalogSpectral(self._raw.data)

    @property
    def spectral_model(self) -> Any:
        """Primary Gammapy ``SpectralModel`` (shortcut for ``self.spectral.preferred_model``)."""
        return self.spectral.preferred_model

    def _find_extended_template(self, filename: str) -> Path:
        base = filename.strip()
        names = [base, f"{base}.gz"] if not base.endswith(".gz") else [base, base[:-3]]
        checked: list[Path] = []
        for tdir in self._extended_template_dirs:
            for cand_name in names:
                cand = tdir / cand_name
                checked.append(cand)
                if cand.is_file():
                    return cand.resolve()
        searched = ", ".join(str(p) for p in checked) or "<none>"
        raise FileNotFoundError(
            f"Extended template {base!r} for {self.name!r} ({self.extended_name!r}) "
            f"not found; checked: {searched}."
        )

    @cached_property
    def spatial_model(self) -> Any:
        """Gammapy ``SpatialModel`` with automatic local extended template resolution."""
        from astropy.units import UnitsWarning
        from astropy.wcs import FITSFixedWarning
        from gammapy.modeling.models import TemplateSpatialModel

        if self.is_extended and getattr(self._raw, "data_extended", None) is not None:
            de = self._raw.data_extended
            morph = decode_str(de.get("Model_Form"))
            if morph in _TEMPLATE_MORPH_TYPES:
                fname = decode_str(de.get("Spatial_Filename"))
                tpath = self._find_extended_template(fname)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FITSFixedWarning)
                    warnings.simplefilter("ignore", UnitsWarning)
                    return TemplateSpatialModel.read(tpath)

        return self._raw.spatial_model()

    def build_sky_model(self, model_type: str | None = None) -> Any:
        """Build a Gammapy ``SkyModel`` using the preferred or specified spectral fit."""
        from gammapy.modeling.models import SkyModel

        spec = (
            self.spectral.preferred_model
            if model_type is None
            else self.spectral.get(model_type).model
        )
        return SkyModel(
            spectral_model=spec.copy(),
            spatial_model=self.spatial_model.copy(),
            name=self.name,
        )

    @cached_property
    def sky_model(self) -> Any:
        """Gammapy ``SkyModel`` using the catalog's preferred spectral model."""
        return self.build_sky_model()

    @cached_property
    def flux_points(self) -> Any:
        """8-band Gammapy ``FluxPoints`` SED object."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return self._raw.flux_points

    @cached_property
    def lightcurve(self) -> Any:
        """Catalog historical light curve as Gammapy ``FluxPoints`` (or ``None`` if absent)."""
        if "Flux_History" not in self._raw.data:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return self._raw.lightcurve()

    def flux_points_rows(self) -> list[dict[str, Any]]:
        """Return 8-band SED points as clean JSON-safe dicts (e2dnde in erg/cm^2/s + TS)."""
        tab = self.flux_points.to_table(sed_type="e2dnde")
        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(tab):
            sqrt_ts = _finite_float(row["sqrt_ts"])
            rows.append(
                {
                    "band_index": idx,
                    "emin_mev": _finite_float(row["e_min"], unit="MeV"),
                    "emax_mev": _finite_float(row["e_max"], unit="MeV"),
                    "eref_mev": _finite_float(row["e_ref"], unit="MeV"),
                    "e2dnde_erg": _finite_float(row["e2dnde"], unit="erg cm-2 s-1"),
                    "e2dnde_errn_erg": _finite_float(row["e2dnde_errn"], unit="erg cm-2 s-1"),
                    "e2dnde_errp_erg": _finite_float(row["e2dnde_errp"], unit="erg cm-2 s-1"),
                    "e2dnde_ul_erg": _finite_float(row["e2dnde_ul"], unit="erg cm-2 s-1"),
                    "sqrt_ts": sqrt_ts,
                    "ts": None if sqrt_ts is None else sqrt_ts * sqrt_ts,
                    "is_ul": bool(row["is_ul"]),
                }
            )
        return rows

    def to_dict(self, *, include_flux_points: bool = True) -> dict[str, Any]:
        """Serialize source metadata, all spectral fits, and optional SED points to JSON dict."""
        payload: dict[str, Any] = {
            "name": self.name,
            "catalog": self.catalog,
            "ra_deg": _finite_float(self.ra_deg),
            "dec_deg": _finite_float(self.dec_deg),
            "glon_deg": _finite_float(self.glon_deg),
            "glat_deg": _finite_float(self.glat_deg),
            "separation_deg": self.separation_deg,
            "pos_err_68_deg": self.pos_err_68_deg,
            "pos_err_95_deg": self.pos_err_95_deg,
            "is_extended": self.is_extended,
            "extended_name": self.extended_name,
            "spatial_type": self.spatial_type,
            "class1": self.class1,
            "class2": self.class2,
            "assoc1": self.assoc1,
            "assoc2": self.assoc2,
            "assoc_tev": self.assoc_tev,
            "signif_avg": _finite_float(self.signif_avg),
            "ts_band": list(self.ts_band),
            "ts_band_sum": _finite_float(self.ts_band_sum),
            "variability_index": self.variability_index,
            "frac_variability": self.frac_variability,
            "signif_peak": self.signif_peak,
            "spectral": self.spectral.to_dict(),
        }
        if include_flux_points:
            payload["flux_points"] = self.flux_points_rows()
        return payload

    def __repr__(self) -> str:
        sep = "" if self.separation_deg is None else f", sep={self.separation_deg:.2f}deg"
        return (
            f"CatalogSource({self.name!r}, catalog={self.catalog!r}, "
            f"signif={self.signif_avg:.1f}{sep})"
        )
