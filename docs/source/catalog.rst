Stage 2: Catalog Query & Plotting (``fermi-tools catalog``)
===========================================================

:mod:`fermi_tools.catalog` provides Gammapy-backed access to **4FGL-DR4** (``gll_psc_v35.fit``) and **FL16Y** (``gll_psc_v41.fit``), exposing all three catalog spectral fits, curvature statistics, 8-band ``FluxPoints``, local extended-source templates, Target integration, and publication-quality plotting.

Data Model
----------

- :class:`~fermi_tools.catalog.FermiCatalog`:
  Loads ``"4FGL-DR4"``, ``"FL16Y"``, or a compatible local FITS catalog. Supports ``get_source(name)`` / ``cat[name]``, exact spherical ``query_cone(ra_deg, dec_deg, radius_deg, ...)``, and ``to_gammapy_models(sources)``.
- :class:`~fermi_tools.catalog.CatalogSource`:
  Wraps a catalog entry with:

  - **Gammapy models** (lazily constructed and cached): ``spectral_model``, ``spatial_model`` (resolving local ``Extended_14years`` / ``Extended_16years`` templates automatically), ``sky_model``, ``build_sky_model(model_type)``, ``flux_points``, and ``lightcurve``.
  - **Multi-model spectral info** (``source.spectral`` → :class:`~fermi_tools.catalog.CatalogSpectral`):
    Holds all three converged fits (``power_law``, ``log_parabola``, ``plec``) as :class:`~fermi_tools.catalog.SpectralFit` objects with ``model``, ``is_preferred``, ``sig_curv``, ``ts_curv``, ``epeak_mev``, and ``epeak_err_mev``.
  - **Fermi-LAT catalog metadata**:
    ``separation_deg``, ``signif_avg``, ``ts_band``, ``ts_band_sum``, ``pos_err_68_deg`` / ``pos_err_95_deg`` (semi-major, semi-minor, PA), ``variability_index``, ``class1``, ``assoc1``, ``is_extended``, ``raw_data``, and JSON-safe ``to_dict()``.

Python Examples
---------------

Querying nearby sources directly from a catalog or from a :class:`~fermi_tools.prep.ResolvedTarget` / :class:`~fermi_tools.prep.PreparedTarget`:

.. code-block:: python

   from fermi_tools.catalog import FermiCatalog, plot_field_overview

   cat = FermiCatalog.load("4FGL-DR4")  # or "FL16Y"
   sources = cat.query_cone(298.04, 29.43, radius_deg=3.0)

   for src in sources:
       lp = src.spectral.log_parabola
       plec = src.spectral.plec
       print(src.name, f"{src.separation_deg:.2f} deg", src.signif_avg,
             lp.sig_curv if lp else None, plec.sig_curv if plec else None)

   # Switch spectral model cleanly when building a Gammapy SkyModel
   sky_plec = sources[0].build_sky_model("plec")

   # Or call directly from a Target object
   # nearby = target.nearby_catalog_sources(radius_deg=5.0, catalog=cat)

Publication-Quality Plotting
----------------------------

:mod:`fermi_tools.catalog.plotting` provides large-font, astrophysics journal-style figures using a non-invasive :func:`~fermi_tools.catalog.publication_style` context manager:

- :func:`~fermi_tools.catalog.plot_positions`: Sky positions in astronomical orientation (East-left, North-up, aspect corrected by :math:`1/\cos\delta_0`) with 95% and 68% rotated error ellipses, extended-source contours, and the search circle.
- :func:`~fermi_tools.catalog.plot_seds`: Per-source grid (``layout="grid"``) or combined overlay (``layout="overlay"``) showing 8-band ``FluxPoints`` (with 95% upper limits), preferred Gammapy model with :math:`1\sigma` error band, and optional ``PL`` / ``LP`` / ``PLEC4`` comparison curves.
- :func:`~fermi_tools.catalog.plot_field_overview`: Generates both synchronized-color figures in one call.

.. code-block:: python

   plot_field_overview(
       sources,
       center_ra_deg=298.04,
       center_dec_deg=29.43,
       radius_deg=3.0,
       out_dir="./plots",
       prefix="snr_field",
       fmt="pdf",
   )

CLI Usage
---------

.. code-block:: bash

   fermi-tools catalog info "4FGL J2219.4+3229" --catalog 4FGL-DR4
   fermi-tools catalog nearby --ra 298.04 --dec 29.43 --radius 3.0 --catalog FL16Y
   fermi-tools catalog nearby -c configs/prep.toml --radius 5.0 --show-sed --json
   fermi-tools catalog plot --ra 298.04 --dec 29.43 --radius 3.0 --catalog 4FGL-DR4 --out-dir ./plots
