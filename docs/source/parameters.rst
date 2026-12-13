Fermi-LAT Pass 8 & FermiPy Parameter Reference
==============================================

This page summarizes the physical meaning, bitmask encodings, and NASA Fermi Science Support Center (FSSC) Pass 8 (``P8R3``) recommendations for the key parameters used across :mod:`fermi_tools.prep` and :mod:`fermi_tools.fermipy`.

Event Class (``evclass``)
-------------------------

In Pass 8, ``evclass`` selects the level of cosmic-ray background rejection using an integer bitmask (:math:`2^n`). Tighter classes suppress residual charged-particle background at the cost of reduced effective area. Because Pass 8 photon classes are mostly nested, selecting a class retains all events that pass that class's cuts.

.. list-table:: Pass 8 ``evclass`` Bitmask Reference
   :header-rows: 1
   :widths: 12 20 14 54

   * - ``evclass``
     - Class Name
     - FT1 File Type
     - Physical Meaning & Typical Use Case
   * - ``16``
     - ``TRANSIENT020``
     - Photon
     - Loose background cut (residual background ~20% of IGRB); used for short transients (GRBs, bright flares) where statistics dominate over background.
   * - ``64``
     - ``TRANSIENT010``
     - Photon
     - Tighter transient class (~10% of IGRB); medium-duration transients and bright solar flares.
   * - ``128``
     - ``SOURCE``
     - Photon
     - **Default recommendation** for most point-source and moderately extended Galactic/extragalactic likelihood analyses (matches ``P8R3_SOURCE_V3``).
   * - ``256``
     - ``CLEAN``
     - Photon
     - Identical to ``SOURCE`` below 3 GeV; tighter cosmic-ray rejection above 3 GeV. Useful for hard-spectrum sources or high-energy studies above a few GeV.
   * - ``512``
     - ``ULTRACLEAN``
     - Photon
     - Stronger cosmic-ray rejection across the full energy range; intermediate step toward ``ULTRACLEANVETO``.
   * - ``1024``
     - ``ULTRACLEANVETO``
     - Photon
     - Cleanest standard class using Anti-Coincidence Detector (ACD) veto cuts. Recommended for isotropic diffuse (IGRB) and large-scale high-latitude diffuse studies.
   * - ``2048``
     - ``SOURCEVETO``
     - Photon
     - Introduced in ``P8R3``: matches ``SOURCE`` up to ~10 GeV and adds ACD veto cuts above ~50 GeV, reaching ``ULTRACLEANVETO``-level cleanliness at high energies while keeping ~15% higher acceptance.
   * - ``4`` / ``8`` / ``32``
     - ``TRANSIENT015S`` / ``020E`` / ``010E``
     - Extended
     - Specialized ultra-loose transient classes only present in *Extended* FT1 files (not standard weekly Photon FT1 files).

.. note::

   ``selection.evclass`` must match ``gtlike.irfs`` (for example, ``evclass = 128`` with ``P8R3_SOURCE_V3``, ``evclass = 256`` with ``P8R3_CLEAN_V3``, ``evclass = 1024`` with ``P8R3_ULTRACLEANVETO_V3``, ``evclass = 2048`` with ``P8R3_SOURCEVETO_V3``). :mod:`fermi_tools.fermipy` validates this pairing automatically.

Event Type (``evtype``)
-----------------------

Pass 8 partitions the same photon dataset along **three independent quality axes** using an integer bitmask. Combining bits via bitwise OR (sum) selects their union (e.g., ``1 + 2 = 3`` for ``FRONT + BACK``).

.. list-table:: Pass 8 ``evtype`` Bitmask Reference
   :header-rows: 1
   :widths: 12 18 18 52

   * - ``evtype``
     - Name
     - Partition Axis
     - Physical Meaning
   * - ``1``
     - ``FRONT``
     - Conversion
     - Photons converting in the thin front tungsten foils (better angular resolution / narrower PSF).
   * - ``2``
     - ``BACK``
     - Conversion
     - Photons converting in the thicker back foils (higher pair-conversion efficiency, wider PSF).
   * - ``3``
     - ``FRONT+BACK``
     - Conversion
     - Full combined Pass 8 event set (``1 | 2``). Standard choice for Stage 1 ``prep`` extraction and single-component analyses.
   * - ``4``
     - ``PSF0``
     - PSF Quartile
     - Worst 25% of directional reconstruction quality (widest PSF). Often excluded or given a higher ``emin`` in crowded Galactic regions.
   * - ``8``
     - ``PSF1``
     - PSF Quartile
     - Second-worst PSF quartile.
   * - ``16``
     - ``PSF2``
     - PSF Quartile
     - Second-best PSF quartile.
   * - ``32``
     - ``PSF3``
     - PSF Quartile
     - Best 25% of directional reconstruction quality (sharpest PSF; highest localization and morphology resolving power).
   * - ``64``
     - ``EDISP0``
     - Energy Dispersion
     - Worst 25% of energy reconstruction quality.
   * - ``128``
     - ``EDISP1``
     - Energy Dispersion
     - Second-worst energy dispersion quartile.
   * - ``256``
     - ``EDISP2``
     - Energy Dispersion
     - Second-best energy dispersion quartile.
   * - ``512``
     - ``EDISP3``
     - Energy Dispersion
     - Best 25% of energy reconstruction quality (useful for sharp spectral features / line searches).

.. tip::

   - ``evtype = 3`` (``FRONT+BACK``), ``60`` (``PSF0+1+2+3``), and ``960`` (``EDISP0+1+2+3``) each span **100% of Pass 8 photons**. Extracting Stage 1 with ``evtype = 3`` allows Stage 2 to split freely into ``PSF0–PSF3``, ``FRONT/BACK``, or ``EDISP0–EDISP3`` joint-likelihood components without re-running Stage 1.
   - Do **not** mix different partition axes inside a single summed ``evtype`` bitmask (e.g., ``FRONT`` + ``PSF3`` is not supported by CALDB IRFs).

IRFs & Diffuse Background Models
--------------------------------

- **``gtlike.irfs``** (e.g. ``"P8R3_SOURCE_V3"``): Instrument Response Functions encoding effective area, PSF, and energy dispersion for a specific Pass 8 release and event class.
- **``model.galdiff``** (e.g. ``"gll_iem_v07.fits"``): Galactic Interstellar Emission Model (IEM) spatial-spectral cube. The same Galactic IEM file is shared across all PSF / FRONT-BACK components.
- **``model.isodiff``**: Isotropic diffuse background spectrum (extragalactic gamma rays + residual misclassified cosmic rays). **Crucially**, each ``(irfs, evtype)`` combination requires its own matching template, e.g.:

  - Combined ``evtype = 3``: ``iso_P8R3_SOURCE_V3_v1.txt``
  - PSF components: ``iso_P8R3_SOURCE_V3_PSF0_v1.txt`` .. ``iso_P8R3_SOURCE_V3_PSF3_v1.txt``
  - Front/Back components: ``iso_P8R3_SOURCE_V3_FRONT_v1.txt``, ``iso_P8R3_SOURCE_V3_BACK_v1.txt``

  In :mod:`fermi_tools.fermipy`, setting ``isodiff_dir = "auto"`` inside ``[psf]`` automatically resolves these templates from ``$FERMI_DIR/refdata/fermi/galdiffuse`` and strips any conflicting top-level ``model.isodiff``.

Earth-Limb Cut, GTI Filter, and ``roicut``
------------------------------------------

- **``selection.zmax``** (degrees): Maximum angle from the local zenith. Bright gamma-ray albedo from the Earth's limb peaks near :math:`113^\circ`. FSSC recommends ``zmax = 90`` deg for standard analyses starting at :math:`E_{\min} = 100\,\mathrm{MeV}` (or ``100`` deg for higher-energy / transient studies). When reusing an all-sky ``ltcube``, ``selection.zmax`` should match the ``zmax`` used to build that ``ltcube`` so exposure remains self-consistent.
- **``selection.filter``**: ``gtmktime`` boolean expression defining Good Time Intervals (GTIs). The standard FSSC filter is ``"(DATA_QUAL>0)&&(LAT_CONFIG==1)"`` (good data quality and LAT in nominal science configuration).
- **``selection.roicut``** (``'no'`` or ``'yes'``): Whether ``gtmktime`` discards time intervals where any part of the ROI dips below the zenith cut. For standard long-duration analyses with ``zmax = 90`` and a shared all-sky livetime cube, FSSC recommends ``roicut = 'no'`` (with ``zmax`` passed to ``gtltcube``). ``roicut = 'yes'`` is mainly used for short bursts / GRBs and is incompatible with a shared all-sky livetime cube.

Energy Dispersion (``edisp``, ``edisp_bins``, ``edisp_disable``)
----------------------------------------------------------------

The LAT energy resolution degrades below ~300 MeV (~20% at 100 MeV). FSSC strongly recommends enabling energy dispersion for binned likelihood analyses:

- **``gtlike.edisp = true``**: Enables convolution of model spectra with the energy-dispersion matrix.
- **``gtlike.edisp_bins``**: Controls extra energy padding bins added when convolving true energy into reconstructed energy:

  - ``0``: No padding bins outside ``[emin, emax]``.
  - **Negative integers (e.g. ``-1``, ``-2``; FermiPy default ``-1``)**: Adds ``|edisp_bins|`` extra energy bins on both the low- and high-energy sides of the model energy grid during convolution while evaluating the likelihood strictly inside ``[emin, emax]``. Recommended to avoid edge-effect flux bias near ``emin`` and ``emax``.
  - Positive integers (``+1``, ``+2``): Legacy Fermitools convention adding extra bins.

- **``gtlike.edisp_disable = ["isodiff"]``**: Disables energy dispersion for the isotropic template. Because the official ``iso_P8R3_*`` templates are derived empirically in *reconstructed* energy, convolving them a second time would double-count energy dispersion.

Pulsar Phase Cuts & Exposure Scaling (``phasemin``, ``phasemax``, ``expscale``, ``src_expscale``)
-------------------------------------------------------------------------------------------------

When the FT1 file contains a ``PULSE_PHASE`` column (e.g. assigned with ``tempo2`` / ``PINT``):

- **``selection.phasemin`` / ``selection.phasemax``**: Passed directly to ``gtselect`` and required to satisfy :math:`0 \le \phi_{\min} < \phi_{\max} \le 1`. A wrap-around phase interval such as ``[0.85, 0.15]`` **cannot** be represented in one ``gtselect`` call and must be split into two components: ``[0.85, 1.0]`` and ``[0.0, 0.15]``.
- **``gtlike.expscale``**: Multiplicative exposure correction applied to **all** sources in a component. Because a full-time all-sky livetime cube corresponds to phase width :math:`1.0`, a phase slice :math:`[\phi_{\min}, \phi_{\max}]` needs ``expscale = phasemax - phasemin`` so fitted fluxes of steady sources and diffuse backgrounds retain physical normalization.
- **``gtlike.src_expscale``**: Per-source dictionary ``{source_name: scale}`` that **supersedes** ``gtlike.expscale`` for listed sources:

  - **Off-pulse pulsar suppression**: Set ``src_expscale = {"4FGL J...": 0.0}`` (or ``zero_sources = ["4FGL J..."]`` in ``[phase]``). In FermiPy's ``GTBinnedAnalysis._scale_srcmap``, values ``< 1e-20`` are automatically clamped to ``1e-8`` to prevent division by zero, effectively removing the pulsar's predicted counts in the off-pulse window while keeping it in the ROI XML model.
  - **Joint on-pulse + off-pulse fits**: Set ``0.0`` in the off-pulse component(s) and ``1.0`` (split proportionally across sub-pieces if the on-pulse window wraps past phase 0) in the on-pulse component(s) so the fitted pulsar flux directly represents its phase-averaged flux.

ROI Geometry & Livetime Cube Grid
---------------------------------

- **``binning.roiwidth``** (deg): Side length of the square counts cube (e.g. ``10.0`` deg). Its half-diagonal :math:`\frac{\sqrt{2}}{2}\,\text{roiwidth}` plus any center offset :math:`\Delta\theta` must fit inside Stage 1's circular ``extract_radius_deg``.
- **``binning.binsz``** (deg): Spatial pixel size (typically ``0.1`` deg; FSSC minimum guideline ``<= 0.2`` deg).
- **``binning.binsperdec``**: Logarithmic energy bins per decade (typically ``8`` or ``10``).
- **``model.src_roiwidth``** (deg): Width of the larger square region from which catalog sources are included in the ROI model (typically ``roiwidth + 5°`` to ``roiwidth + 10°``, e.g. ``15°`` for a ``10°`` ROI) to capture PSF tails leaking from outside the counts cube.
- **``ltcube`` grid (``dcostheta``, ``sky_binsz_deg``, ``phibins``)**: ``dcostheta = 0.025`` (:math:`\cos\theta` bin size), ``sky_binsz_deg = 1.0`` deg (HEALPix sky grid resolution), and ``phibins = 0`` (azimuthal averaging; set ``> 0`` only if modeling azimuthal IRF dependence).
