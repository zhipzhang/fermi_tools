Stage 2: FermiPy Configuration Wrapper (``fermi-tools fermipy``)
================================================================

:mod:`fermi_tools.fermipy` provides a schema-validated, immutable wrapper around FermiPy configurations. You author concise **TOML** files with high-level syntax sugar (``[prep]``, ``[psf]``, ``[phase]``) and compile them into **100% standard native FermiPy ``config.yaml``** files ready for ``fermipy.gtanalysis.GTAnalysis``.

Key Design Guarantees
---------------------

1. **Single Source of Truth**: Standard section and option validation reads directly from ``GTAnalysis.defaults`` and ``GTBinnedAnalysis.defaults``—no duplicated 200-field dataclasses—while adding strict value-type checking and **recursive validation of ``components``**.
2. **Stage 1 Consistency Guardrails**: ``[prep]`` loads deliverables exclusively through the stable Stage 1 API (:func:`fermi_tools.prep.load_prepared_target`), automatically inherits cuts, and verifies that Stage 2 cuts (energy, time, zenith, ``evtype``, ROI geometry/offset) stay within Stage 1 bounds.
3. **Orthogonal Multi-Component Composition**: ``[psf]`` / ``[event_types]`` and ``[phase]`` compose via Cartesian product into standard FermiPy ``components`` lists with readable YAML comments (``# component 00: psf1_off_a``).
4. **Non-Destructive Input Symlinks**: Read-only ``load`` / ``check`` never touch disk. During ``render`` / ``to_yaml``, when ``[fermi_tools].link_inputs = true`` (the default), symlinks are created under ``<outdir>/inputs/`` pointing to the real ``evfile``, ``scfile``, and ``ltcube``.

Example 1: Multi-Component Pass 8 PSF Joint Likelihood
------------------------------------------------------

Complete annotated template at ``configs/fermipy_psf.example.toml``:

.. literalinclude:: ../../configs/fermipy_psf.example.toml
   :language: toml

Rendering via ``fermi-tools fermipy render configs/fermipy_psf.example.toml`` creates:

.. code-block:: text

   out/da495_psf_joint/
   ├── inputs/
   │   ├── DA495_ev_gti.fits          -> .../outputs/prep/targets/DA495/DA495_ev_gti.fits
   │   ├── lat_spacecraft_merged.fits -> .../data/lat_spacecraft_merged.fits
   │   └── ltcube_full.fits           -> .../data/ltcube_full.fits
   └── config.yaml

The compiled ``config.yaml`` automatically removes conflicting top-level ``selection.evtype`` and ``model.isodiff`` and emits 4 validated ``components`` (``psf0`` .. ``psf3``) with matching Pass 8 bitmasks (``4, 8, 16, 32``) and ``iso_P8R3_SOURCE_V3_PSF*_v1.txt`` templates.

Example 2: Pulsar Off-Pulse + PSF Joint Likelihood
--------------------------------------------------

Complete annotated template at ``configs/fermipy_phase.example.toml``:

.. literalinclude:: ../../configs/fermipy_phase.example.toml
   :language: toml

How ``[phase]`` handles off-pulse pulsar suppression and wrap-around intervals:

- **Cross-zero splitting**: ``windows = [[0.85, 0.15]]`` automatically expands into ``[0.85, 1.0]`` (``off_a``) and ``[0.0, 0.15]`` (``off_b``), each receiving ``gtlike.expscale = 0.15``.
- **Per-source exposure zeroing**: ``zero_sources = ["4FGL J1954.2+2836"]`` (equivalent to ``src_expscale = { "4FGL J1954.2+2836" = 0.0 }``) writes ``gtlike.src_expscale`` alongside ``gtlike.expscale``, zeroing the pulsar's counts contribution while steady background and PWN/SNR sources remain scaled by ``0.15``.
- **Cartesian product**: Combining 3 PSF types (``PSF1–PSF3``) with 2 wrap-around off-pulse segments yields 6 validated components (``psf1_off_a`` .. ``psf3_off_b``).

Joint On-Pulse + Off-Pulse Analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For simultaneous multi-phase fitting, use the structured ``[[phase.windows]]`` table array syntax:

.. code-block:: toml

   [phase]
   auto_expscale = true

   [[phase.windows]]
   label = "off"
   range = [0.85, 0.15]
   zero_sources = ["4FGL J1954.2+2836"]

   [[phase.windows]]
   label = "on"
   range = [0.15, 0.85]
   src_expscale = { "4FGL J1954.2+2836" = 1.0 }

If a window with non-zero ``src_expscale`` wraps past phase 0 (e.g., ``[0.8, 0.2]`` with ``src_expscale = {"PSR": 1.0}``), the source exposure is split proportionally by sub-segment width (``0.5`` and ``0.5``) so the total exposure across the split window stays exactly ``1.0``.

Python API & ``trackyou`` Integration
-------------------------------------

.. code-block:: python

   from fermi_tools.fermipy import FermipyConfig, PhaseWindow, load_fermipy_config
   from fermi_tools.prep import load_prepared_target

   # Option A: Load directly from TOML (with [prep]/[psf]/[phase] sugar)
   cfg = load_fermipy_config("analysis/da495_offpulse.toml")
   warnings = cfg.validate()
   cfg.to_yaml("./out/da495_offpulse/config.yaml")

   # Option B: Immutable fluent Python builder
   target = load_prepared_target("./data/outputs", "DA495", data_dirs=["./data"])
   cfg2 = (
       FermipyConfig.from_dict({"gtlike": {"irfs": "P8R3_SOURCE_V3"}})
       .bind_prepared_target(target, outdir="./out/da495_offpulse")
       .with_section("binning", roiwidth=10.0, binsz=0.1, binsperdec=8)
       .with_section("selection", emin=300.0)
       .split_psf(("PSF1", "PSF2", "PSF3"), isodiff_dir="auto")
       .with_phase_cut(
           [PhaseWindow(0.85, 0.15, label="off", zero_sources=("4FGL J1954.2+2836",))]
       )
   )

   # Physics-only parameter dict for trackyou step caching (strips fileio/logging/plotting)
   params = cfg2.to_trackyou_params()

CLI Usage
---------

.. code-block:: bash

   # Validate TOML/YAML without creating directories or symlinks
   fermi-tools fermipy check analysis/da495_offpulse.toml

   # Compile to standard config.yaml and create <outdir>/inputs/ symlinks
   fermi-tools fermipy render analysis/da495_offpulse.toml
   fermi-tools fermipy render analysis/da495_offpulse.toml -o ./custom/config.yaml --no-link-inputs

   # Inspect native FermiPy option defaults and docstrings
   fermi-tools fermipy describe gtlike
   fermi-tools fermipy describe gtlike.src_expscale
