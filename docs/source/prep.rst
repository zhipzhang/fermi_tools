Stage 1: Data Preparation (``fermi-tools prep``)
================================================

:mod:`fermi_tools.prep` automates the common first stage of *Fermi*-LAT analyses from weekly Pass 8 photon files (FT1) and a merged spacecraft file (FT2).

Workflow & ``trackyou`` Provenance
----------------------------------

Execution is split into three independent ``trackyou``-tracked layers under ``<output_dir>/prep/``:

1. **``stage``** (``<output_dir>/prep/manifest.json``):
   Scans weekly FT1 files, validates chronological order and rejects overlapping files, warns on gaps :math:`\ge 1\,\mathrm{day}`, resolves the global ``[tmin, tmax]`` window, atomically writes ``photon_list.txt``, and stages FT2.
2. **``extract``** (``<output_dir>/prep/targets/<id>/manifest.json``):
   Resolves each target's coordinates (manual ICRS, Galactic :math:`(l, b)`, or ``4FGL-DR4`` / ``FL16Y`` catalog lookup) and runs ``gtselect`` followed by ``gtmktime`` in parallel via ``ProcessPoolExecutor`` with isolated temporary ``PFILES`` directories.
3. **``ltcube``** (``<output_dir>/prep/ltcube/manifest.json``):
   Controlled by ``[ltcube]``:

   - ``enabled = false``: skip livetime cube generation.
   - ``reuse_file = "/path/to/ltcube.fits"``: verify the FITS ``EXPOSURE`` extension, ``TSTART``/``TSTOP``, and ``ZENITH_ANGLE`` DSS cut (when ``verify_reuse_header = true``) and record the file fingerprint without running ``gtltcube``.
   - ``use_time_bins = false``: run a single full-window ``gtltcube`` producing ``ltcube_full.fits``.
   - ``use_time_bins = true``: split ``[tstart_met, tend_met]`` by ``time_bin_days`` or explicit ``time_bin_edges``, run each bin in parallel via ``trackyou.run_isolated_step`` (recording per-bin ``gtselect`` and ``gtltcube`` commands), and merge into ``ltcube_full.fits`` via ``gtltsum`` when ``merge_time_bins = true``.

Configuration Reference
-----------------------

A complete annotated template lives at ``configs/prep.example.toml``:

.. literalinclude:: ../../configs/prep.example.toml
   :language: toml

Key rules:

- ``tmin`` and ``tmax`` live strictly in top-level ``[selection]`` so all extracted targets and the all-sky livetime cube share one observation window.
- Each ``[[targets]]`` entry specifies **exactly one** coordinate source: ``(ra_deg, dec_deg)``, ``(glon_deg, glat_deg)``, or ``catalog_source``.
- Building an all-sky ``gtltcube`` enforces ``selection.roicut = false``.

CLI Usage
---------

.. code-block:: bash

   fermi-tools prep check   -c configs/prep.toml
   fermi-tools prep stage   -c configs/prep.toml
   fermi-tools prep extract -c configs/prep.toml --target Custom_ROI
   fermi-tools prep ltcube  -c configs/prep.toml --reuse-ltcube /path/to/ltcube.fits
   fermi-tools prep all     -c configs/prep.toml -j 4 --dry-run
   fermi-tools prep all     -c configs/prep.toml -j 4

   # Verify deliverables locally after copying outputs from a cluster (no prep.toml needed):
   fermi-tools prep inspect --output-dir ./data/outputs --target DA495 --data-dir ./data

Deliverable Contracts & Downstream Loader
-----------------------------------------

Each completed ``extract`` and ``ltcube`` layer atomically writes a minimal public contract file alongside its internal ``trackyou`` ``manifest.json``:

- ``<output_dir>/prep/targets/<id>/target.json`` (``evfile``/``spacecraft`` descriptors with ``size_bytes`` + complete physical selection)
- ``<output_dir>/prep/ltcube/ltcube.json`` (livetime cube descriptors with ``size_bytes`` + time/zenith/GTI selection)

Downstream analysis code should load Stage 1 outputs exclusively through :func:`fermi_tools.prep.load_prepared_target` (see :doc:`public_api` for the full stability contract, JSON schemas, and cross-machine path resolution rules):

.. code-block:: python

   from fermi_tools.prep import load_prepared_target

   # On cluster or locally (resolves relocated FT2/ltcube from ./data and checks size_bytes):
   target = load_prepared_target("./data/outputs", "DA495", data_dirs=["./data"])
   print(target.evfile, target.scfile, target.ltcube)
   print(target.selection.emin_mev, target.selection.zmax_deg, target.n_events)
