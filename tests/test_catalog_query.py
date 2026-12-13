"""Tests for Gammapy-backed 4FGL-DR4 / FL16Y catalog querying, models, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import astropy.units as u
from gammapy.estimators import FluxPoints
from gammapy.modeling.models import (
    DiskSpatialModel,
    GaussianSpatialModel,
    LogParabolaSpectralModel,
    Models,
    PointSpatialModel,
    PowerLawSpectralModel,
    SkyModel,
    SuperExpCutoffPowerLaw4FGLDR3SpectralModel,
    TemplateSpatialModel,
)

from fermi_tools import cli
from fermi_tools.catalog import FermiCatalog, load_catalog
from fermi_tools.prep import PreparedSelection, PreparedTarget, ResolvedTarget, load_config


class TestFermiCatalogModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cat_4fgl = load_catalog("4FGL-DR4")
        cls.cat_fl16y = load_catalog("FL16Y")

    def test_load_supported_and_reject_unsupported_aliases(self) -> None:
        self.assertEqual(self.cat_4fgl.name, "4FGL-DR4")
        self.assertEqual(self.cat_fl16y.name, "FL16Y")
        self.assertGreater(len(self.cat_4fgl), 7000)
        self.assertGreater(len(self.cat_fl16y), 7000)

        with self.assertRaises(FileNotFoundError):
            FermiCatalog.load("3FGL")

    def test_multi_spectral_models_curvature_and_sky_model_switching(self) -> None:
        src = self.cat_4fgl.get_source("4FGL J2219.4+3229")
        self.assertEqual(src.name, "4FGL J2219.4+3229")
        self.assertEqual(src.catalog, "4FGL-DR4")
        self.assertGreater(src.signif_avg, 0.0)
        self.assertEqual(len(src.ts_band), 8)
        self.assertAlmostEqual(src.ts_band_sum, sum(src.ts_band), places=6)

        spec = src.spectral
        self.assertIsNotNone(spec.power_law)
        self.assertIsNotNone(spec.log_parabola)
        self.assertIsNotNone(spec.plec)
        assert spec.power_law is not None
        assert spec.log_parabola is not None
        assert spec.plec is not None

        self.assertIsInstance(spec.power_law.model, PowerLawSpectralModel)
        self.assertIsInstance(spec.log_parabola.model, LogParabolaSpectralModel)
        self.assertIsInstance(spec.plec.model, SuperExpCutoffPowerLaw4FGLDR3SpectralModel)

        # Exactly one fit matches preferred_type
        preferred_flags = [
            spec.power_law.is_preferred,
            spec.log_parabola.is_preferred,
            spec.plec.is_preferred,
        ]
        self.assertEqual(sum(preferred_flags), 1)
        self.assertEqual(spec.preferred.model_type, spec.preferred_type)

        # Curvature significance and TS_curv
        self.assertIsNone(spec.power_law.sig_curv)
        self.assertIsNone(spec.power_law.ts_curv)
        self.assertIsNotNone(spec.log_parabola.sig_curv)
        assert spec.log_parabola.sig_curv is not None
        self.assertAlmostEqual(spec.log_parabola.ts_curv or 0.0, spec.log_parabola.sig_curv**2)
        self.assertIsNotNone(spec.plec.sig_curv)

        # Short aliases work and model evaluates cleanly at 1 GeV
        self.assertEqual(spec.get("pl").model_type, "PowerLaw")
        self.assertEqual(spec.get("lp").model_type, "LogParabola")
        self.assertEqual(spec.get("plec").model_type, "PLSuperExpCutoff4")
        val = spec.plec.model(1.0 * u.GeV).to_value("cm-2 s-1 MeV-1")
        self.assertGreater(float(val), 0.0)

        # SkyModel switching
        self.assertIsInstance(src.spatial_model, PointSpatialModel)
        self.assertIsInstance(src.sky_model, SkyModel)
        sky_plec = src.build_sky_model("plec")
        self.assertIsInstance(sky_plec.spectral_model, SuperExpCutoffPowerLaw4FGLDR3SpectralModel)

        # FluxPoints & strict JSON serialization (no NaNs)
        self.assertIsInstance(src.flux_points, FluxPoints)
        fp_rows = src.flux_points_rows()
        self.assertEqual(len(fp_rows), 8)
        encoded = json.dumps(src.to_dict(), allow_nan=False)
        parsed = json.loads(encoded)
        self.assertEqual(parsed["name"], "4FGL J2219.4+3229")
        self.assertEqual(len(parsed["flux_points"]), 8)

    def test_extended_spatial_models_disk_gauss_and_template_on_both_catalogs(self) -> None:
        cases = [
            (self.cat_4fgl, "4FGL J0221.4+6241e", DiskSpatialModel),
            (self.cat_4fgl, "4FGL J0205.6+6449e", GaussianSpatialModel),
            (self.cat_4fgl, "4FGL J0058.0-7245e", TemplateSpatialModel),
            (self.cat_fl16y, "FL16Y J0221.4+6241e", DiskSpatialModel),
            (self.cat_fl16y, "FL16Y J0205.6+6449e", GaussianSpatialModel),
            (self.cat_fl16y, "FL16Y J0058.0-7245e", TemplateSpatialModel),
        ]
        for cat, name, expected_cls in cases:
            with self.subTest(catalog=cat.name, source=name):
                src = cat[name]
                self.assertTrue(src.is_extended)
                self.assertIsInstance(src.spatial_model, expected_cls)
                self.assertIsInstance(src.sky_model, SkyModel)

    def test_cone_query_filtering_sorting_and_gammapy_models_export(self) -> None:
        # Around Galactic plane (rich in point + extended sources)
        ra, dec = 266.405, -28.936
        nearby = self.cat_4fgl.query_cone(ra, dec, radius_deg=5.0, min_signif=10.0)
        self.assertGreater(len(nearby), 5)
        seps = [s.separation_deg for s in nearby]
        assert all(x is not None for x in seps)
        self.assertEqual(seps, sorted(seps))
        self.assertTrue(all(x <= 5.0 for x in seps if x is not None))
        self.assertTrue(all(s.signif_avg >= 10.0 for s in nearby))

        ext_only = self.cat_4fgl.query_cone(
            ra, dec, radius_deg=10.0, only_extended=True, max_sources=3
        )
        self.assertGreater(len(ext_only), 0)
        self.assertLessEqual(len(ext_only), 3)
        self.assertTrue(all(s.is_extended for s in ext_only))

        models = FermiCatalog.to_gammapy_models(nearby[:3], model_type="pl")
        self.assertIsInstance(models, Models)
        self.assertEqual(len(models), 3)
        self.assertTrue(all(isinstance(m.spectral_model, PowerLawSpectralModel) for m in models))

    def test_target_integration_resolved_and_prepared(self) -> None:
        resolved = ResolvedTarget(
            id="J2219",
            ra_deg=334.8363,
            dec_deg=32.4651,
            coord_source="equatorial",
            roi_width_deg=10.0,
            extract_radius_deg=5.0,
            emin_mev=100.0,
            emax_mev=1000000.0,
            evclass=128,
            evtype=3,
        )
        # Default radius uses extract_radius_deg (= 5.0)
        near_res = resolved.nearby_catalog_sources(catalog=self.cat_4fgl)
        self.assertGreater(len(near_res), 0)
        self.assertEqual(near_res[0].name, "4FGL J2219.4+3229")
        self.assertTrue(all((s.separation_deg or 0.0) <= 5.0 for s in near_res))

        prepared = PreparedTarget(
            target_id="J2219",
            evfile=Path("/tmp/ev.fits"),
            scfile=Path("/tmp/sc.fits"),
            ltcube=None,
            selection=PreparedSelection(
                ra_deg=334.8363,
                dec_deg=32.4651,
                tmin_met=240000000.0,
                tmax_met=250000000.0,
                tmin_utc="2008-08-09T18:39:59Z",
                tmax_utc="2008-12-03T12:26:39Z",
                emin_mev=100.0,
                emax_mev=1000000.0,
                zmax_deg=90.0,
                evclass=128,
                evtype=3,
                gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
                roicut=False,
                roi_width_deg=10.0,
                extract_radius_deg=5.0,
            ),
            extract_manifest_path=Path("/tmp/manifest.json"),
        )
        near_prep = prepared.nearby_catalog_sources(radius_deg=5.0, catalog=self.cat_fl16y)
        self.assertGreater(len(near_prep), 0)
        self.assertEqual(near_prep[0].name, "FL16Y J2219.3+3227")


class TestCatalogCLI(unittest.TestCase):
    def test_cli_info_nearby_and_config_mode(self) -> None:
        # 1) info text & json
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["catalog", "info", "4FGL J2219.4+3229", "--catalog", "4FGL-DR4"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("4FGL J2219.4+3229", out)
        self.assertIn("Flux Points", out)
        self.assertIn("PLSuperExpCutoff4", out)

        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            rc = cli.main(
                ["catalog", "info", "FL16Y J1105.5-0626", "--catalog", "FL16Y", "--json"]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf_json.getvalue())
        self.assertEqual(data["name"], "FL16Y J1105.5-0626")
        self.assertIn("models", data["spectral"])

        # 2) nearby by coordinates
        buf_near = io.StringIO()
        with contextlib.redirect_stdout(buf_near):
            rc = cli.main(
                [
                    "catalog",
                    "nearby",
                    "--ra",
                    "334.8363",
                    "--dec",
                    "32.4651",
                    "--radius",
                    "5.0",
                    "--catalog",
                    "4FGL-DR4",
                    "--min-signif",
                    "5.0",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("4FGL J2219.4+3229", buf_near.getvalue())

        # 3) nearby from prep.toml
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "prep.toml"
            cfg_path.write_text(
                f"""
[data]
weekly_dir = "{(root / "w").as_posix()}"
spacecraft_file = "{(root / "sc.fits").as_posix()}"
output_dir = "{(root / "out").as_posix()}"

[[targets]]
id = "J2219"
ra_deg = 334.8363
dec_deg = 32.4651
""",
                encoding="utf-8",
            )
            self.assertEqual(len(load_config(cfg_path).targets), 1)
            buf_cfg = io.StringIO()
            with contextlib.redirect_stdout(buf_cfg):
                rc = cli.main(
                    [
                        "catalog",
                        "nearby",
                        "-c",
                        str(cfg_path),
                        "--radius",
                        "4.0",
                        "--catalog",
                        "FL16Y",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf_cfg.getvalue())
            self.assertIn("J2219", payload)
            self.assertEqual(payload["J2219"]["sources"][0]["name"], "FL16Y J2219.3+3227")

        # 4) Missing source returns clean nonzero exit code
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_err = cli.main(["catalog", "info", "4FGL J9999.9+9999", "--catalog", "4FGL-DR4"])
        self.assertEqual(rc_err, 1)
        self.assertIn("[ERROR]", err.getvalue())

    def test_plotting_functions_and_cli_plot(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from fermi_tools.catalog import plot_field_overview, plot_positions, plot_seds

        cat = load_catalog("4FGL-DR4")
        srcs = cat.query_cone(298.04, 29.43, 3.0)
        self.assertEqual(len(srcs), 5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fig_pos, _ = plot_positions(
                srcs,
                center_ra_deg=298.04,
                center_dec_deg=29.43,
                radius_deg=3.0,
                save_path=root / "pos.png",
            )
            plt.close(fig_pos)
            self.assertTrue((root / "pos.png").is_file())
            self.assertGreater((root / "pos.png").stat().st_size, 5000)

            fig_ov, _ = plot_seds(srcs, layout="overlay", save_path=root / "sed_ov.png")
            plt.close(fig_ov)
            self.assertTrue((root / "sed_ov.png").is_file())

            res = plot_field_overview(
                srcs,
                center_ra_deg=298.04,
                center_dec_deg=29.43,
                radius_deg=3.0,
                sed_layout="grid",
                out_dir=root / "overview",
                prefix="snr",
            )
            plt.close(res["positions_fig"])
            plt.close(res["seds_fig"])
            self.assertTrue(res["positions_path"].is_file())
            self.assertTrue(res["seds_path"].is_file())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    [
                        "catalog",
                        "plot",
                        "--ra",
                        "298.04",
                        "--dec",
                        "29.43",
                        "--radius",
                        "3.0",
                        "--catalog",
                        "4FGL-DR4",
                        "--out-dir",
                        str(root / "cli_plots"),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((root / "cli_plots" / "catalog_field_positions.png").is_file())
            self.assertTrue((root / "cli_plots" / "catalog_field_seds.png").is_file())

            # Empty cone does not crash; writes positions figure and skips SEDs
            empty_res = plot_field_overview(
                [],
                center_ra_deg=298.04,
                center_dec_deg=29.43,
                radius_deg=0.01,
                out_dir=root / "empty_plots",
                prefix="empty",
            )
            plt.close(empty_res["positions_fig"])
            self.assertTrue(empty_res["positions_path"].is_file())
            self.assertIsNone(empty_res["seds_fig"])
            self.assertIsNone(empty_res["seds_path"])

    def test_review_edge_cases_zero_coords_custom_filename_and_bad_ext_dir(self) -> None:
        import shutil
        import types

        from fermi_tools.catalog.models import CatalogSource

        # 1) Zero coordinates and fluxes must stay 0.0, not become NaN
        fake_raw = types.SimpleNamespace(
            data={
                "Source_Name": "4FGL J0000.0+0000",
                "RAJ2000": 0.0,
                "DEJ2000": 0.0,
                "GLON": 0.0,
                "GLAT": 0.0,
                "Signif_Avg": 0.0,
                "SpectrumType": "PowerLaw",
                "Pivot_Energy": 1000.0,
                "Flux1000": 0.0,
                "Energy_Flux100": 0.0,
            }
        )
        zero_src = CatalogSource(fake_raw, catalog="test")
        self.assertEqual(zero_src.ra_deg, 0.0)
        self.assertEqual(zero_src.dec_deg, 0.0)
        self.assertEqual(zero_src.glon_deg, 0.0)
        self.assertEqual(zero_src.glat_deg, 0.0)
        self.assertEqual(zero_src.spectral.flux1000, 0.0)
        self.assertEqual(zero_src.spectral.energy_flux100, 0.0)

        # 2) Custom file named "4FGL-DR4.fit" must load that exact path, not bundled catalog
        with tempfile.TemporaryDirectory() as tmp:
            custom_path = Path(tmp) / "4FGL-DR4.fit"
            shutil.copy2(load_catalog("4FGL-DR4").path, custom_path)
            loaded = load_catalog(custom_path)
            self.assertEqual(loaded.path, custom_path.resolve())

            # 3) Explicit nonexistent extended_templates_dir must raise FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                FermiCatalog.load("4FGL-DR4", extended_templates_dir=Path(tmp) / "no_such_dir")


if __name__ == "__main__":
    unittest.main()
