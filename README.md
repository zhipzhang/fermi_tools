# fermi_tools

Reusable *Fermi*-LAT analysis utilities built for the `fermi` conda environment, using [`trackyou`](https://github.com/zhipz/Trackyou) for manifest provenance and incremental reuse.

## Installation (`fermi` conda env)

Install in editable mode without touching conda-managed scientific dependencies:

```bash
conda run -n fermi pip install --no-build-isolation --no-deps -e .
```

## Stage 1: Data Preparation (`fermi-tools prep`)

`fermi_tools.prep` automates the common first step of *Fermi*-LAT analyses from weekly Pass 8 photon files and a merged FT2 spacecraft file:

1. **`stage`** (`<output_dir>/prep/manifest.json`): scan weekly FT1 files, validate chronological coverage and gaps, resolve global `[tmin, tmax]`, write `photon_list.txt`, and stage FT2.
2. **`extract`** (`<output_dir>/prep/targets/<id>/manifest.json`): resolve target coordinates (manual RA/Dec, Galactic `l`/`b`, or Fermi catalog lookup such as `4FGL-DR4` / `FL16Y`) and run `gtselect` + `gtmktime` in parallel with isolated `PFILES`.
3. **`ltcube`** (`<output_dir>/prep/ltcube/manifest.json`): skip (`enabled = false`), verify and reuse an existing FITS file (`reuse_file`), compute a single full-window `gtltcube` (`use_time_bins = false`), or split into time bins (`time_bin_days` / `time_bin_edges`) and merge via `gtltsum`.

### CLI Usage

```bash
fermi-tools prep check   -c configs/prep.example.toml
fermi-tools prep all     -c configs/prep.example.toml -j 4
fermi-tools prep all     -c configs/prep.example.toml --dry-run
fermi-tools prep extract -c configs/prep.example.toml --target Custom_ROI
fermi-tools prep ltcube  -c configs/prep.example.toml --reuse-ltcube /path/to/ltcube.fits
```

### Python API

```python
from fermi_tools.prep import load_config, run_prep, load_prepared_target

cfg = load_config("configs/prep.toml")
result = run_prep(cfg)

target = load_prepared_target("./outputs", "4FGL_J2219.4+3229")
# target.evfile, target.scfile, target.ltcube, target.ltcube_time_bins, target.tmin_met, target.tmax_met
```

## Stage 2: Catalog Source Query (`fermi-tools catalog`)

`fermi_tools.catalog` wraps `4FGL-DR4` and `FL16Y` on top of Gammapy's `SpectralModel` / `SpatialModel` / `SkyModel` / `FluxPoints`, exposing all three catalog spectral fits (`power_law`, `log_parabola`, `plec`), curvature statistics (`sig_curv`, `ts_curv`, `epeak_mev`), per-band `ts_band`, and local extended-source template resolution.

### Python API

```python
from fermi_tools.catalog import FermiCatalog

cat = FermiCatalog.load("4FGL-DR4")  # or "FL16Y"
src = cat.get_source("4FGL J2219.4+3229")
src.spectral.log_parabola.sig_curv   # LP curvature significance
src.spectral.plec.model              # Gammapy SuperExpCutoffPowerLaw4FGLDR3SpectralModel
src.flux_points                      # 8-band Gammapy FluxPoints
sky = src.build_sky_model("plec")    # Gammapy SkyModel with chosen spectral fit

# Directly from a ResolvedTarget or PreparedTarget:
nearby = target.nearby_catalog_sources(radius_deg=10.0, catalog=cat, min_signif=5.0)
```

### CLI Usage

```bash
fermi-tools catalog info "4FGL J2219.4+3229" --catalog 4FGL-DR4
fermi-tools catalog nearby --ra 334.8363 --dec 32.4651 --radius 10.0 --catalog FL16Y
fermi-tools catalog nearby -c configs/prep.example.toml --radius 10.0 --show-sed
fermi-tools catalog plot --ra 298.04 --dec 29.43 --radius 3.0 --catalog 4FGL-DR4 --out-dir ./plots
```
