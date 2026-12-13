Getting Started
===============

Installation
------------

Install ``fermi-tools`` in editable mode inside the ``fermi`` conda environment without modifying conda-managed scientific dependencies (``fermitools``, ``fermipy``, ``gammapy``, ``astropy``):

.. code-block:: bash

   conda run -n fermi pip install --no-build-isolation --no-deps -e .

Verify the CLI installation:

.. code-block:: bash

   conda run -n fermi fermi-tools --version
   conda run -n fermi fermi-tools --help

Architecture Overview
---------------------

``fermi-tools`` is organized into modular stages designed both for standalone CLI use and direct Python import by downstream *Fermi*-LAT analysis projects:

- **Core utilities** (:mod:`fermi_tools.time`, :mod:`fermi_tools.gt`, :mod:`fermi_tools.parallel`):
  Fermi MET/UTC conversion with leap seconds, ``PFILES``-isolated ``GtApp`` subprocess runner, and process-pool execution.
- **Stage 1 — Data Preparation** (:mod:`fermi_tools.prep`):
  Weekly Pass 8 FT1 + FT2 staging, parallel per-target ``gtselect`` + ``gtmktime``, and flexible all-sky ``gtltcube`` (skip, verify & reuse, single full-window, or parallel time-binned + ``gtltsum``), tracked per layer with ``trackyou``.
- **Stage 2 — Catalog Query & Plotting** (:mod:`fermi_tools.catalog`):
  ``4FGL-DR4`` and ``FL16Y`` cone queries returning Gammapy-backed ``CatalogSource`` objects with all three catalog spectral fits (``PowerLaw``, ``LogParabola``, ``PLSuperExpCutoff4``), curvature statistics, 8-band ``FluxPoints``, local extended-source templates, and publication-quality sky-position and SED plots.

Building the Documentation
--------------------------

Build the HTML documentation locally with strict warning checks:

.. code-block:: bash

   make -C docs clean html
