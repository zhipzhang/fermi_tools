Stage 1 Public API & Downstream Contract
========================================

``fermi-tools`` is designed as a foundational utility package that multiple independent *Fermi*-LAT science projects depend on. To keep downstream projects insulated from internal refactors or ``trackyou`` execution-engine changes, Stage 1 (:mod:`fermi_tools.prep`) exposes a **narrow, stable public integration boundary**.

.. important::

   **Rule for downstream packages**: Any package or analysis pipeline built on top of ``fermi-tools`` **should only import and rely on the Public API and on-disk JSON contracts documented on this page**. Do **not** parse ``manifest.json`` (especially ``steps.*``) or import private helpers directly.

Public vs. Internal Boundary
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Layer
     - Public Stable Contract (Use This)
     - Internal Implementation (Do Not Depend On)
   * - **Python API**
     - :func:`fermi_tools.prep.load_prepared_target`, :class:`fermi_tools.prep.PreparedTarget`, :class:`fermi_tools.prep.PreparedSelection`, :data:`fermi_tools.prep.DATA_DIRS_ENV_VAR`
     - Private helpers (``_resolve_*``, ``_parse_*``), internal ``stage`` / ``extract`` / ``ltcube`` orchestration details
   * - **On-disk files**
     - ``<output_dir>/prep/targets/<id>/target.json`` and ``<output_dir>/prep/ltcube/ltcube.json`` (``schema_version = 1``)
     - ``manifest.json`` (``trackyou`` execution & cache ledger: ``steps``, ``commands``, ``mtime_ns``, lock files, ``photon_list.txt``)
   * - **CLI**
     - ``fermi-tools prep inspect`` (local deliverable verification without ``prep.toml``)
     - Internal log layout under ``logs/``

Stability & Compatibility Policy
--------------------------------

- **Additive-only evolution**: Existing fields on :class:`~fermi_tools.prep.PreparedTarget`, :class:`~fermi_tools.prep.PreparedSelection`, and ``schema_version = 1`` JSON contracts will not be removed or silently change meaning. New capabilities are added only as optional fields or keyword arguments with safe defaults.
- **Backward-compatible properties**: ``target.ra_deg``, ``target.dec_deg``, ``target.tmin_met``, and ``target.tmax_met`` remain permanently available as read-only properties forwarding to ``target.selection``.
- **Legacy directory support**: Directories produced before ``target.json`` / ``ltcube.json`` existed (containing only ``manifest.json``) remain loadable through :func:`~fermi_tools.prep.load_prepared_target` via an internal fallback adapter covered by golden-fixture regression tests.

Stable Python Entry Point
-------------------------

.. code-block:: python

   from fermi_tools.prep import (
       DATA_DIRS_ENV_VAR,
       PreparedSelection,
       PreparedTarget,
       load_prepared_target,
   )

:func:`~fermi_tools.prep.load_prepared_target` signature:

.. code-block:: python

   def load_prepared_target(
       output_dir: Path | str,
       target_id: str,
       *,
       require_ltcube: bool = True,
       data_dirs: Sequence[Path | str] = (),
       scfile: Path | str | None = None,
       ltcube: Path | str | None = None,
       verify_size: bool = True,
       fallback_scfile: Path | str | None = None,
   ) -> PreparedTarget: ...

Stable Data Objects
-------------------

:class:`~fermi_tools.prep.PreparedSelection`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Immutable record of the exact Stage 1 physical cuts applied to the extracted event file. Downstream stages (such as FermiPy likelihood setups) inherit these bounds and validate that any Stage 2 selection is a valid subset.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Field
     - Type
     - Physical Meaning
   * - ``ra_deg``, ``dec_deg``
     - ``float``
     - Target ROI center in ICRS degrees.
   * - ``tmin_met``, ``tmax_met``
     - ``float``
     - Observation time window in Fermi MET seconds.
   * - ``tmin_utc``, ``tmax_utc``
     - ``str``
     - ISO-8601 UTC representation of ``[tmin_met, tmax_met]``.
   * - ``emin_mev``, ``emax_mev``
     - ``float``
     - Photon energy range in MeV passed to ``gtselect``.
   * - ``zmax_deg``
     - ``float``
     - Maximum zenith angle cut in degrees.
   * - ``evclass``, ``evtype``
     - ``int``
     - Pass 8 event class and event type bitmasks used during extraction.
   * - ``gtmktime_filter``
     - ``str``
     - ``gtmktime`` boolean GTI filter expression.
   * - ``roicut``
     - ``bool``
     - Whether ``gtmktime`` applied an ROI-based zenith cut (``False`` for shared all-sky livetime cubes).
   * - ``roi_width_deg``
     - ``float``
     - Reference square ROI width in degrees.
   * - ``extract_radius_deg``
     - ``float``
     - Actual ``gtselect`` circular extraction radius in degrees.

:class:`~fermi_tools.prep.PreparedTarget`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Immutable deliverable container returned by :func:`~fermi_tools.prep.load_prepared_target`:

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Field / Property
     - Type
     - Description
   * - ``target_id``
     - ``str``
     - Target identifier.
   * - ``evfile``
     - ``Path``
     - Resolved, size-verified GTI-filtered event FITS file.
   * - ``scfile``
     - ``Path``
     - Resolved, size-verified spacecraft (FT2) FITS file.
   * - ``ltcube``
     - ``Path | None``
     - Resolved, size-verified full-window livetime cube FITS file (if available).
   * - ``ltcube_time_bins``
     - ``dict[str, Path]``
     - Optional per-time-bin livetime cubes keyed by ``bin_id``.
   * - ``selection``
     - ``PreparedSelection``
     - Complete Stage 1 physical selection contract.
   * - ``ra_deg``, ``dec_deg``, ``tmin_met``, ``tmax_met``
     - ``float`` (properties)
     - Convenience aliases forwarding to ``selection``.
   * - ``n_events``
     - ``int | None``
     - Event count in ``evfile`` (``EVENTS`` HDU ``NAXIS2``).
   * - ``coord_source``, ``catalog_source``, ``meta``
     - ``str``, ``str | None``, ``dict``
     - Coordinate provenance and user-supplied target metadata.
   * - ``ltcube_mode``, ``ltcube_zmax_deg``
     - ``str | None``, ``float | None``
     - Livetime cube provenance (``reuse``, ``single``, or ``time_bins``) and zenith cut.
   * - ``resolution_sources``
     - ``dict[str, str]``
     - How each file was located (``override``, ``contract``, ``prep_dir``, ``data_dir``, or ``env``).
   * - ``nearby_catalog_sources(...)``
     - method
     - Convenience wrapper querying ``4FGL-DR4`` / ``FL16Y`` around ``(ra_deg, dec_deg)``.

External File Resolution & Size Verification
--------------------------------------------

Cluster-generated contracts often reference shared external files (such as FT2 spacecraft files or reused livetime cubes at ``/disk/gamma/...``). When those outputs are copied to another machine (e.g., a laptop), :func:`~fermi_tools.prep.load_prepared_target` resolves every file deterministically in 4 steps—with **no machine-specific mode flag**:

1. **Explicit override**: ``scfile=...`` or ``ltcube=...`` passed to :func:`~fermi_tools.prep.load_prepared_target`.
2. **Contract path**: ``files.<name>.path`` inside ``target.json`` / ``ltcube.json`` (relative paths such as ``DA495_ev_gti.fits`` resolve directly on every machine).
3. **Local prep directory**: ``<output_dir>/prep/`` (and ``<output_dir>/prep/ltcube/``), supporting ``copy_spacecraft = true``, ``rsync -L``, or local symlinks.
4. **Declared data directories**: ``data_dirs=[...]`` followed by the ``FERMI_TOOLS_DATA_DIRS`` environment variable (colon-separated on POSIX).

Every resolved file is checked against the recorded ``size_bytes`` (``verify_size=True`` by default). Because ``mtime_ns`` is intentionally excluded from the deliverable contract, ``scp`` / ``rsync`` timestamp changes never cause false errors while truncated or mismatched files are immediately rejected.

On-Disk Deliverable JSON Contracts (``schema_version = 1``)
-----------------------------------------------------------

``targets/<id>/target.json``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: json

   {
     "schema_version": 1,
     "kind": "fermi_tools.prep.target",
     "produced_by": "0.1.0.dev0",
     "target_id": "DA495",
     "coord_source": "equatorial",
     "catalog_source": null,
     "n_events": 11796823,
     "files": {
       "evfile": {
         "path": "DA495_ev_gti.fits",
         "basename": "DA495_ev_gti.fits",
         "size_bytes": 1157754240
       },
       "spacecraft": {
         "path": "/disk/gamma/.../lat_spacecraft_merged.fits",
         "basename": "lat_spacecraft_merged.fits",
         "size_bytes": 2671306560
       }
     },
     "selection": {
       "ra_deg": 298.0708,
       "dec_deg": 29.4314,
       "tmin_met": 239557417.0,
       "tmax_met": 818041852.0,
       "tmin_utc": "2008-08-04T15:43:36Z",
       "tmax_utc": "2026-12-04T00:30:47Z",
       "emin_mev": 100.0,
       "emax_mev": 1000000.0,
       "zmax_deg": 90.0,
       "evclass": 128,
       "evtype": 3,
       "gtmktime_filter": "(DATA_QUAL>0)&&(LAT_CONFIG==1)",
       "roicut": false,
       "roi_width_deg": 15.0,
       "extract_radius_deg": 12.606601717798213
     }
   }

``ltcube/ltcube.json``
^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: json

   {
     "schema_version": 1,
     "kind": "fermi_tools.prep.ltcube",
     "produced_by": "0.1.0.dev0",
     "mode": "reuse",
     "files": {
       "full_ltcube": {
         "path": "/disk/gamma/.../ltcube_full.fits",
         "basename": "ltcube_full.fits",
         "size_bytes": 165654720
       },
       "time_bins": {},
       "spacecraft": {
         "path": "/disk/gamma/.../lat_spacecraft_merged.fits",
         "basename": "lat_spacecraft_merged.fits",
         "size_bytes": 2671306560
       }
     },
     "selection": {
       "tmin_met": 239557417.0,
       "tmax_met": 818041852.0,
       "zmax_deg": 90.0,
       "gtmktime_filter": "(DATA_QUAL>0)&&(LAT_CONFIG==1)",
       "roicut": false
     },
     "grid": null
   }

Recommended Downstream Integration Pattern
------------------------------------------

.. code-block:: python

   from fermi_tools.prep import load_prepared_target

   # Works identically on the cluster (recorded paths hit directly) and locally
   # (external FT2 / ltcube resolved from ./data with exact size_bytes verification)
   target = load_prepared_target(
       "./data/outputs",
       "DA495",
       data_dirs=["./data"],
   )

   # Use only the stable PreparedTarget & PreparedSelection interface:
   evfile = target.evfile
   scfile = target.scfile
   ltcube = target.ltcube
   sel = target.selection
   assert sel.emin_mev <= 300.0 <= sel.emax_mev

Stage 2 Public API (``fermi_tools.fermipy``)
--------------------------------------------

Downstream pipelines generating or validating FermiPy analyses should import only the following public interface from :mod:`fermi_tools.fermipy`:

- **Entry points**: :func:`fermi_tools.fermipy.load_fermipy_config`, :class:`fermi_tools.fermipy.FermipyConfig`, :class:`fermi_tools.fermipy.PhaseWindow`
- **Immutable builders**: ``with_section``, ``bind_prepared_target``, ``split_psf``, ``split_front_back``, ``with_phase_cut``
- **Export & execution**: ``validate``, ``resolved_components``, ``describe``, ``to_fermipy_dict``, ``to_yaml``, ``to_toml``, ``to_trackyou_params``, ``stage_input_links``, ``create_analysis``
- **CLI**: ``fermi-tools fermipy check``, ``fermi-tools fermipy render``, ``fermi-tools fermipy describe``

All syntax sugar (``[prep]``, ``[psf]``, ``[phase]``, ``[fermi_tools]``) is compiled strictly at load/render time; on-disk ``config.yaml`` outputs are always 100% standard native FermiPy YAML files.
