"""Unit tests for ``fermi_tools.prep.config`` parsing, inheritance, and validation."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from astropy.io import fits

from fermi_tools.prep.config import apply_cli_overrides, load_config


def _write_toml(tmp: Path, body: str) -> Path:
    cfg = tmp / "prep.toml"
    cfg.write_text(body, encoding="utf-8")
    return cfg


def _base_header(tmp: Path) -> str:
    return f"""
[data]
weekly_dir = "{(tmp / "weekly").as_posix()}"
spacecraft_file = "{(tmp / "sc.fits").as_posix()}"
output_dir = "{(tmp / "out").as_posix()}"
"""


class TestPrepConfig(unittest.TestCase):
    def test_three_coordinate_modes_and_per_target_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_path = root / "cat.fit"
            hdu = fits.BinTableHDU.from_columns(
                [
                    fits.Column(name="Source_Name", format="24A", array=["4FGL J2219.4+3229"]),
                    fits.Column(name="RAJ2000", format="D", array=[334.85]),
                    fits.Column(name="DEJ2000", format="D", array=[32.48]),
                ],
                name="LAT_Point_Source_Catalog",
            )
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(cat_path, overwrite=True)

            cfg_path = _write_toml(
                root,
                _base_header(root)
                + f"""
default_catalog = "{cat_path.as_posix()}"

[selection]
tmin = "2008-08-04T15:43:36Z"
tmax = 300000000.0
emin_mev = 100.0
emax_mev = 1000000.0
roi_width_deg = 10.0
extract_radius_margin_deg = 2.0

[[targets]]
id = "ManualEq"
ra_deg = 120.0
dec_deg = 30.0
emin_mev = 1000.0
evclass = 256

[[targets]]
id = "GalCenter"
glon_deg = 0.0
glat_deg = 0.0
extract_radius_deg = 15.0

[[targets]]
catalog_source = "4FGL J2219.4+3229"
roi_width_deg = 12.0
meta = {{ tag = "dm_candidate" }}
""",
            )
            cfg = load_config(cfg_path)
            resolved = cfg.resolve_targets()
            self.assertEqual(
                [t.id for t in resolved],
                ["ManualEq", "GalCenter", "4FGL_J2219.4+3229"],
            )

            t_eq, t_gal, t_cat = resolved
            self.assertEqual(t_eq.coord_source, "equatorial")
            self.assertAlmostEqual(t_eq.extract_radius_deg, (math.sqrt(2.0) / 2.0) * 10.0 + 2.0)
            self.assertEqual(t_eq.emin_mev, 1000.0)
            self.assertEqual(t_eq.evclass, 256)

            self.assertEqual(t_gal.coord_source, "galactic")
            self.assertAlmostEqual(t_gal.ra_deg, 266.405, places=1)
            self.assertAlmostEqual(t_gal.dec_deg, -28.936, places=1)
            self.assertEqual(t_gal.extract_radius_deg, 15.0)

            self.assertEqual(t_cat.coord_source, "catalog")
            self.assertAlmostEqual(t_cat.ra_deg, 334.85)
            self.assertAlmostEqual(t_cat.dec_deg, 32.48)
            self.assertAlmostEqual(t_cat.extract_radius_deg, (math.sqrt(2.0) / 2.0) * 12.0 + 2.0)
            self.assertEqual(t_cat.meta, {"tag": "dm_candidate"})

    def test_rejects_target_time_override_and_conflicting_coord_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Target-level tmin/tmax must be rejected (only allowed in top-level [selection])
            bad_time = _write_toml(
                root,
                _base_header(root)
                + """
[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
tmin = 240000000.0
""",
            )
            with self.assertRaisesRegex(ValueError, "Unknown key 'tmin'"):
                load_config(bad_time)

            # Specifying both equatorial and catalog coordinates must fail
            bad_coords = _write_toml(
                root,
                _base_header(root)
                + """
[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
catalog_source = "4FGL J2219.4+3229"
""",
            )
            with self.assertRaisesRegex(ValueError, "exactly one coordinate source"):
                load_config(bad_coords)

            # Missing id when not using catalog_source
            bad_id = _write_toml(
                root,
                _base_header(root)
                + """
[[targets]]
ra_deg = 10.0
dec_deg = 20.0
""",
            )
            with self.assertRaisesRegex(ValueError, "must specify 'id'"):
                load_config(bad_id)

    def test_roicut_vs_ltcube_validation_and_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_roicut = _write_toml(
                root,
                _base_header(root)
                + """
[selection]
roicut = true

[ltcube]
enabled = true

[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
""",
            )
            with self.assertRaisesRegex(ValueError, "selection.roicut = false"):
                load_config(bad_roicut)

            # Allowed when ltcube.enabled = false
            ok_roicut = _write_toml(
                root,
                _base_header(root)
                + """
[selection]
roicut = true

[ltcube]
enabled = false

[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
""",
            )
            cfg = load_config(ok_roicut)
            self.assertFalse(cfg.ltcube.enabled)
            self.assertTrue(cfg.selection.roicut)

            # CLI overrides work cleanly
            reuse_path = root / "existing_lt.fits"
            over = apply_cli_overrides(
                cfg,
                reuse_ltcube=reuse_path,
                n_workers=8,
                use_time_bins=False,
            )
            self.assertTrue(over.ltcube.enabled)
            self.assertEqual(over.ltcube.reuse_file, reuse_path.resolve())
            self.assertFalse(over.ltcube.use_time_bins)
            self.assertEqual(over.runtime.n_workers, 8)

    def test_time_bin_edges_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok = _write_toml(
                root,
                _base_header(root)
                + """
[ltcube]
use_time_bins = true
time_bin_edges = ["2008-08-04T15:43:36Z", "2009-08-04T15:43:36Z", "2010-08-04T15:43:36Z"]

[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
""",
            )
            cfg = load_config(ok)
            self.assertIsNotNone(cfg.ltcube.time_bin_edges)
            assert cfg.ltcube.time_bin_edges is not None
            self.assertEqual(len(cfg.ltcube.time_bin_edges), 3)

            bad = _write_toml(
                root,
                _base_header(root)
                + """
[ltcube]
time_bin_edges = [300000000.0, 290000000.0]

[[targets]]
id = "T1"
ra_deg = 10.0
dec_deg = 20.0
""",
            )
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_config(bad)


if __name__ == "__main__":
    unittest.main()
