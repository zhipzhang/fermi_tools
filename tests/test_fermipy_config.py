"""Unit and integration tests for ``fermi_tools.fermipy`` config wrapper and CLI."""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from fermipy.config import validate_config
from fermipy.gtanalysis import GTAnalysis

from fermi_tools import cli
from fermi_tools.fermipy import (
    FermipyConfig,
    PhaseWindow,
    describe_option,
    load_fermipy_config,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _setup_relocated_prep_dir(root: Path) -> tuple[Path, Path]:
    """Create a relocated Stage 1 prep output tree + local data dir from golden fixtures."""
    out_dir = root / "data" / "outputs"
    t_dir = out_dir / "prep" / "targets" / "DA495"
    lt_dir = out_dir / "prep" / "ltcube"
    t_dir.mkdir(parents=True)
    lt_dir.mkdir(parents=True)

    shutil.copy2(FIXTURES_DIR / "prep_v1_target.json", t_dir / "target.json")
    shutil.copy2(FIXTURES_DIR / "prep_v1_ltcube.json", lt_dir / "ltcube.json")

    (t_dir / "DA495_ev_gti.fits").write_bytes(b"0123456789abcdef01234567")  # 24 B
    data_dir = root / "data"
    (data_dir / "lat_spacecraft_merged.fits").write_bytes(b"SPACECRAFT_LOCAL_28_BYTES!!!")  # 28 B
    (data_dir / "ltcube_full.fits").write_bytes(b"LTCUBE_LOCAL_20BYTE!")  # 20 B
    return out_dir, data_dir


class TestFermipySchemaAndNormalization(unittest.TestCase):
    def test_schema_validation_unknown_keys_types_and_recursive_components(self) -> None:
        cfg = FermipyConfig.from_dict(
            {
                "selection": {
                    "emin": 100.0,
                    "emax": 1000000.0,
                    "tmin": "2008-08-04T15:43:36Z",
                    "tmax": "2024-08-04T15:43:36Z",
                    "evclass": 128,
                    "zmax": 90.0,
                    "roicut": False,
                    "ra": 298.0708,
                    "dec": 29.4314,
                },
                "binning": {"roiwidth": 10.0, "binsz": 0.1},
                "gtlike": {"irfs": "P8R3_SOURCE_V3", "edisp_bins": -1},
                "model": {"src_roiwidth": 15.0, "catalogs": ["4FGL-DR4"]},
            }
        )
        exported = cfg.to_fermipy_dict()
        self.assertAlmostEqual(exported["selection"]["tmin"], 239557417.0, places=1)
        self.assertEqual(exported["selection"]["roicut"], "no")
        validate_config(exported, GTAnalysis.defaults)

        # Unknown section
        with self.assertRaisesRegex(ValueError, "Unknown FermiPy section"):
            FermipyConfig.from_dict({"not_a_section": {"foo": 1}})

        # Unknown key inside a valid section
        with self.assertRaisesRegex(ValueError, "Unknown option 'emin_mev'"):
            FermipyConfig.from_dict({"selection": {"emin_mev": 100.0}})

        # Wrong type
        with self.assertRaisesRegex(ValueError, "expected int"):
            FermipyConfig.from_dict({"selection": {"evclass": "SOURCE"}})

        # Recursive check catches bad key inside components
        with self.assertRaisesRegex(ValueError, "components\\[0\\]"):
            FermipyConfig.from_dict({"components": [{"selection": {"bogus_key": 1}}]})

        # IRF vs evclass mismatch
        with self.assertRaisesRegex(ValueError, "does not match gtlike.irfs"):
            FermipyConfig.from_dict(
                {"selection": {"evclass": 256}, "gtlike": {"irfs": "P8R3_SOURCE_V3"}}
            )

    def test_describe_option_and_catalog_resolution(self) -> None:
        desc = describe_option("gtlike.expscale")
        self.assertIn("gtlike.expscale", desc)
        self.assertIn("float", desc)
        sec_desc = describe_option("gtlike")
        self.assertIn("src_expscale", sec_desc)

        cfg = FermipyConfig.from_dict(
            {
                "fermi_tools": {"resolve_catalogs": True, "auto_extdir": True},
                "model": {"catalogs": ["4FGL-DR4"]},
            }
        )
        exported = cfg.to_fermipy_dict()
        self.assertTrue(Path(exported["model"]["catalogs"][0]).is_file())
        self.assertTrue(Path(exported["model"]["extdir"]).is_dir())


class TestFermipyPsfAndPhaseBuilders(unittest.TestCase):
    def test_psf_joint_likelihood_four_components_with_auto_isodiff(self) -> None:
        cfg = FermipyConfig.from_dict(
            {
                "selection": {
                    "emin": 100.0,
                    "emax": 1e6,
                    "evclass": 128,
                    "evtype": 3,
                    "zmax": 90.0,
                },
                "gtlike": {"irfs": "P8R3_SOURCE_V3"},
                "model": {"isodiff": "should_be_removed.txt", "galdiff": "gll_iem_v07.fits"},
                "psf": {
                    "types": ["PSF0", "PSF1", "PSF2", "PSF3"],
                    "isodiff_dir": "auto",
                    "emin": {"PSF0": 1000.0, "PSF1": 300.0, "PSF2": 100.0, "PSF3": 100.0},
                    "zmax": {"PSF0": 85.0, "PSF1": 90.0, "PSF2": 90.0, "PSF3": 90.0},
                },
            }
        )
        exported = cfg.to_fermipy_dict()
        validate_config(exported, GTAnalysis.defaults)
        self.assertNotIn("evtype", exported["selection"])
        self.assertNotIn("isodiff", exported["model"])
        self.assertEqual(len(exported["components"]), 4)
        self.assertEqual(cfg.component_labels, ("psf0", "psf1", "psf2", "psf3"))
        self.assertEqual([c["selection"]["evtype"] for c in exported["components"]], [4, 8, 16, 32])
        self.assertEqual(exported["components"][0]["selection"]["emin"], 1000.0)
        self.assertEqual(exported["components"][0]["selection"]["zmax"], 85.0)
        self.assertTrue(
            exported["components"][3]["model"]["isodiff"].endswith("iso_P8R3_SOURCE_V3_PSF3_v1.txt")
        )

        # Front/back helper
        fb = FermipyConfig.from_dict({"gtlike": {"irfs": "P8R3_SOURCE_V3"}}).split_front_back(
            isodiff_dir="auto"
        )
        self.assertEqual(fb.component_labels, ("front", "back"))
        self.assertEqual(
            [c["selection"]["evtype"] for c in fb.to_fermipy_dict()["components"]], [1, 2]
        )

    def test_phase_offpulse_zero_sources_and_cartesian_product_with_psf(self) -> None:
        # 1) Single non-wrapping phase window stays at top level with src_expscale=0.0
        single = FermipyConfig.from_dict(
            {
                "selection": {"emin": 100.0, "emax": 1e6},
                "phase": {
                    "windows": [[0.2, 0.6]],
                    "labels": ["off"],
                    "auto_expscale": True,
                    "zero_sources": ["4FGL J1954.2+2836"],
                },
            }
        )
        s_dict = single.to_fermipy_dict()
        self.assertNotIn("components", s_dict)
        self.assertEqual(s_dict["selection"]["phasemin"], 0.2)
        self.assertEqual(s_dict["selection"]["phasemax"], 0.6)
        self.assertAlmostEqual(s_dict["gtlike"]["expscale"], 0.4)
        self.assertEqual(s_dict["gtlike"]["src_expscale"], {"4FGL J1954.2+2836": 0.0})

        # 2) Cross-zero off-pulse [0.85, 0.15] x 3 PSF types -> 6 components
        joint = FermipyConfig.from_dict(
            {
                "selection": {"emin": 300.0, "emax": 1e6, "evclass": 128, "zmax": 90.0},
                "gtlike": {"irfs": "P8R3_SOURCE_V3"},
                "psf": {"types": ["PSF1", "PSF2", "PSF3"], "isodiff_dir": "auto"},
                "phase": {
                    "windows": [[0.85, 0.15]],
                    "labels": ["off"],
                    "auto_expscale": True,
                    "zero_sources": ["4FGL J1954.2+2836"],
                },
            }
        )
        j_dict = joint.to_fermipy_dict()
        validate_config(j_dict, GTAnalysis.defaults)
        self.assertEqual(
            joint.component_labels,
            ("psf1_off_a", "psf1_off_b", "psf2_off_a", "psf2_off_b", "psf3_off_a", "psf3_off_b"),
        )
        self.assertEqual(len(j_dict["components"]), 6)
        self.assertEqual(j_dict["components"][0]["selection"]["phasemin"], 0.85)
        self.assertEqual(j_dict["components"][0]["selection"]["phasemax"], 1.0)
        self.assertEqual(j_dict["components"][0]["gtlike"]["expscale"], 0.15)
        self.assertEqual(
            j_dict["components"][0]["gtlike"]["src_expscale"], {"4FGL J1954.2+2836": 0.0}
        )
        self.assertEqual(j_dict["components"][1]["selection"]["phasemin"], 0.0)
        self.assertEqual(j_dict["components"][1]["selection"]["phasemax"], 0.15)
        self.assertEqual(
            j_dict["components"][1]["gtlike"]["src_expscale"], {"4FGL J1954.2+2836": 0.0}
        )

    def test_joint_on_and_off_pulse_windows_and_cross_zero_conservation(self) -> None:
        cfg = FermipyConfig.from_dict(
            {
                "selection": {"emin": 100.0, "emax": 1e6},
                "phase": {
                    "auto_expscale": True,
                    "windows": [
                        {
                            "label": "off",
                            "range": [0.2, 0.8],
                            "zero_sources": ["4FGL J1954.2+2836"],
                        },
                        {
                            "label": "on",
                            "range": [0.8, 0.2],  # Cross-zero on-pulse (width 0.4 = 0.2 + 0.2)
                            "src_expscale": {"4FGL J1954.2+2836": 1.0},
                        },
                    ],
                },
            }
        )
        exported = cfg.to_fermipy_dict()
        self.assertEqual(cfg.component_labels, ("off", "on_a", "on_b"))
        comps = exported["components"]
        self.assertEqual(comps[0]["gtlike"]["expscale"], 0.6)
        self.assertEqual(comps[0]["gtlike"]["src_expscale"]["4FGL J1954.2+2836"], 0.0)
        # Cross-zero on-pulse splits src_expscale=1.0 proportionally -> 0.5 + 0.5 = 1.0!
        self.assertEqual(comps[1]["gtlike"]["expscale"], 0.2)
        self.assertEqual(comps[1]["gtlike"]["src_expscale"]["4FGL J1954.2+2836"], 0.5)
        self.assertEqual(comps[2]["gtlike"]["expscale"], 0.2)
        self.assertEqual(comps[2]["gtlike"]["src_expscale"]["4FGL J1954.2+2836"], 0.5)

        # Overlapping windows rejected
        with self.assertRaisesRegex(ValueError, "Overlapping phase"):
            FermipyConfig.from_dict({}).with_phase_cut([(0.0, 0.5), (0.4, 0.8)])

        # Conflicting zero_sources and non-zero src_expscale rejected
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            PhaseWindow(
                0.0,
                0.5,
                zero_sources=("4FGL J1954.2+2836",),
                src_expscale={"4FGL J1954.2+2836": 1.0},
            ).expand(default_label="p0")

        # Missing expscale triggers warning (or error under strict_expscale=True)
        no_exp = FermipyConfig.from_dict({}).with_phase_cut([(0.2, 0.6)], auto_expscale=False)
        warns = no_exp.validate()
        self.assertTrue(any("expscale" in w for w in warns))
        with self.assertRaisesRegex(ValueError, "expscale"):
            no_exp.validate(strict_expscale=True)


class TestPrepBindingSymlinksAndCLI(unittest.TestCase):
    def test_prep_binding_subset_checks_symlinks_yaml_comments_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _setup_relocated_prep_dir(root)
            analysis_dir = root / "analysis"
            analysis_dir.mkdir()
            toml_path = analysis_dir / "da495_offpulse.toml"
            toml_path.write_text(
                """
schema_version = 1

[prep]
output_dir = "../data/outputs"
target = "DA495"
data_dirs = ["../data"]

[fermi_tools]
link_inputs = true

[fileio]
outdir = "./out/da495_offpulse"

[binning]
roiwidth = 10.0
binsz = 0.1
binsperdec = 8

[selection]
emin = 300.0

[gtlike]
irfs = "P8R3_SOURCE_V3"
edisp = true
edisp_bins = -1
edisp_disable = ["isodiff"]

[model]
src_roiwidth = 15.0
galdiff = "gll_iem_v07.fits"
catalogs = ["4FGL-DR4"]

[psf]
types = ["PSF1", "PSF2", "PSF3"]
isodiff_dir = "auto"

[phase]
windows = [[0.85, 0.15]]
labels = ["off"]
auto_expscale = true
zero_sources = ["4FGL J1954.2+2836"]
""",
                encoding="utf-8",
            )

            # 1) load + CLI check are strictly read-only (no outdir/inputs created)
            cfg = load_fermipy_config(toml_path)
            outdir = analysis_dir / "out" / "da495_offpulse"
            self.assertFalse(outdir.exists())

            buf_chk = io.StringIO()
            with contextlib.redirect_stdout(buf_chk):
                rc = cli.main(["fermipy", "check", str(toml_path)])
            self.assertEqual(rc, 0)
            self.assertIn("Components: 6", buf_chk.getvalue())
            self.assertIn("psf1_off_a", buf_chk.getvalue())
            self.assertFalse(outdir.exists())

            # 2) CLI render creates <outdir>/inputs/* symlinks and commented native YAML
            buf_rnd = io.StringIO()
            with contextlib.redirect_stdout(buf_rnd):
                rc2 = cli.main(["fermipy", "render", str(toml_path)])
            self.assertEqual(rc2, 0)
            yaml_path = outdir / "config.yaml"
            self.assertTrue(yaml_path.is_file())

            inputs_dir = outdir / "inputs"
            ev_link = inputs_dir / "DA495_ev_gti.fits"
            sc_link = inputs_dir / "lat_spacecraft_merged.fits"
            lt_link = inputs_dir / "ltcube_full.fits"
            for lnk in (ev_link, sc_link, lt_link):
                self.assertTrue(lnk.is_symlink())
                self.assertTrue(lnk.is_file())

            yaml_text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("# component 00: psf1_off_a", yaml_text)
            self.assertIn("# component 05: psf3_off_b", yaml_text)
            parsed = yaml.safe_load(yaml_text)
            validate_config(parsed, GTAnalysis.defaults)
            self.assertEqual(parsed["data"]["evfile"], str(ev_link))
            self.assertEqual(parsed["data"]["scfile"], str(sc_link))
            self.assertEqual(parsed["data"]["ltcube"], str(lt_link))
            self.assertEqual(len(parsed["components"]), 6)

            # 3) to_trackyou_params strips fileio/logging/plotting and resolves canonical files
            tp_linked = load_fermipy_config(yaml_path).to_trackyou_params()
            tp_raw = cfg.to_trackyou_params()
            self.assertNotIn("fileio", tp_raw)
            self.assertEqual(tp_linked, tp_raw)

            # 4) to_toml roundtrip
            toml_out = root / "normalized.toml"
            cfg.to_toml(toml_out)
            reloaded = load_fermipy_config(toml_out)
            self.assertEqual(reloaded.to_fermipy_dict(), cfg.to_fermipy_dict())

            # 5) CLI describe
            buf_dsc = io.StringIO()
            with contextlib.redirect_stdout(buf_dsc):
                rc3 = cli.main(["fermipy", "describe", "gtlike.src_expscale"])
            self.assertEqual(rc3, 0)
            self.assertIn("gtlike.src_expscale", buf_dsc.getvalue())

            # 6) Stage 1 subset guardrails catch invalid widening or offset
            with self.assertRaisesRegex(ValueError, "below Stage 1 prep emin_mev"):
                cfg.with_section("selection", emin=50.0).validate()
            with self.assertRaisesRegex(ValueError, "exceeds Stage 1 prep zmax_deg"):
                cfg.with_section("selection", zmax=100.0).validate()
            with self.assertRaisesRegex(ValueError, "exceeds Stage 1 extract_radius_deg"):
                cfg.with_section("selection", ra=310.0, dec=29.4314).validate()
            # Changing zmax below ltcube zmax produces a warning (valid cut, ltcube mismatch note)
            warns = cfg.with_section("selection", zmax=85.0).validate()
            self.assertTrue(any("differs from Stage 1 ltcube zmax" in w for w in warns))


if __name__ == "__main__":
    unittest.main()
