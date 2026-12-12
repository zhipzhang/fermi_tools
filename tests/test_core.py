"""Unit tests for core helpers: time, gt (PFILES/GtApp), and catalog lookup."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from astropy.io import fits

from fermi_tools.catalog import (
    galactic_to_icrs,
    lookup_catalog_source,
    resolve_catalog_path,
    sanitize_target_id,
)
from fermi_tools.gt import build_isolated_pfiles, isolated_pfiles_env, run_gt
from fermi_tools.time import met_to_utc, parse_time_spec, utc_to_met


def _write_test_catalog(
    path: Path, rows: list[tuple[str, float, float, str, str]]
) -> Path:
    col_name = fits.Column(name="Source_Name", format="24A", array=[r[0] for r in rows])
    col_ra = fits.Column(name="RAJ2000", format="D", array=[r[1] for r in rows])
    col_dec = fits.Column(name="DEJ2000", format="D", array=[r[2] for r in rows])
    col_assoc1 = fits.Column(name="ASSOC1", format="24A", array=[r[3] for r in rows])
    col_assoc2 = fits.Column(name="ASSOC2", format="24A", array=[r[4] for r in rows])
    hdu = fits.BinTableHDU.from_columns(
        [col_name, col_ra, col_dec, col_assoc1, col_assoc2],
        name="LAT_Point_Source_Catalog",
    )
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return path


class TestTimeHelpers(unittest.TestCase):
    def test_utc_met_roundtrip_across_leap_seconds(self) -> None:
        # 2008-08-04T15:43:36Z is Fermi launch epoch (MET 239557417.0)
        met = utc_to_met("2008-08-04T15:43:36Z")
        self.assertAlmostEqual(met, 239557417.0, places=6)
        self.assertEqual(met_to_utc(met), "2008-08-04T15:43:36Z")

        # Post-2017 leap second roundtrip
        ts = "2022-06-15T12:00:00Z"
        self.assertEqual(met_to_utc(utc_to_met(ts)), ts)

    def test_parse_time_spec(self) -> None:
        self.assertIsNone(parse_time_spec("auto"))
        self.assertIsNone(parse_time_spec(None))
        self.assertEqual(parse_time_spec(250000000), 250000000.0)
        self.assertEqual(parse_time_spec("250000000.5"), 250000000.5)
        self.assertAlmostEqual(parse_time_spec("2008-08-04T15:43:36Z") or 0.0, 239557417.0)
        with self.assertRaises(ValueError):
            parse_time_spec(True)
        with self.assertRaises(ValueError):
            parse_time_spec("2020-01-01T00:00:00")  # missing timezone


class TestGtHelpers(unittest.TestCase):
    def test_build_isolated_pfiles_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            syspfiles = root / "share" / "fermitools" / "syspfiles"
            syspfiles.mkdir(parents=True)
            writable = root / "pfiles_tmp"
            writable.mkdir()

            val = build_isolated_pfiles(
                writable, base_pfiles="", conda_prefix=str(root), fermi_dir=""
            )
            self.assertEqual(val, f"{writable};{syspfiles}")

            old = os.environ.get("PFILES")
            try:
                os.environ["PFILES"] = f"/old/write;{syspfiles}"
                with isolated_pfiles_env("gtselect") as child_env:
                    self.assertTrue(child_env["PFILES"].endswith(f";{syspfiles}"))
                    self.assertFalse(child_env["PFILES"].startswith("/old/write"))
                self.assertEqual(os.environ["PFILES"], f"/old/write;{syspfiles}")
            finally:
                if old is None:
                    os.environ.pop("PFILES", None)
                else:
                    os.environ["PFILES"] = old

    def test_run_gt_executes_and_raises_on_nonzero(self) -> None:
        class _FakePars(dict):
            def __getitem__(self, key: str) -> Any:
                val = super().__getitem__(key)
                if val is None:
                    raise ValueError("empty par")
                return val

        class _FakeGtApp:
            def __init__(self, tool: str) -> None:
                self.app = tool
                self.pars = _FakePars({"infile": "", "outfile": "", "empty_default": None})

            def __setitem__(self, key: str, value: Any) -> None:
                self.pars[key] = value

        fake_mod = types.ModuleType("fermitools.GtApp")
        fake_mod.GtApp = _FakeGtApp  # type: ignore[attr-defined]
        fake_pkg = types.ModuleType("fermitools")
        fake_pkg.GtApp = fake_mod  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.fits"
            recorded: list[dict[str, Any]] = []

            class _FakeStep:
                def record_command(self, **kwargs: Any) -> None:
                    recorded.append(kwargs)

            def _subproc_ok(argv: list[str], **kwargs: Any) -> Any:
                out_arg = next(a.split("=", 1)[1] for a in argv if a.startswith("outfile="))
                Path(out_arg).write_text("OK", encoding="utf-8")
                return types.SimpleNamespace(returncode=0)

            fake_mods = {"fermitools": fake_pkg, "fermitools.GtApp": fake_mod}
            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch("fermi_tools.gt.subprocess.run", side_effect=_subproc_ok),
            ):
                run_gt(
                    "gtselect",
                    {"infile": "in.fits", "outfile": str(dest)},
                    log_path=Path(tmp) / "ok.log",
                    step=_FakeStep(),
                )
            self.assertEqual(dest.read_text(encoding="utf-8"), "OK")
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0]["program"], "gtselect")
            self.assertEqual(recorded[0]["returncode"], 0)

            with (
                mock.patch.dict(sys.modules, fake_mods),
                mock.patch(
                    "fermi_tools.gt.subprocess.run",
                    return_value=types.SimpleNamespace(returncode=3),
                ),
                self.assertRaisesRegex(RuntimeError, "returncode=3"),
            ):
                run_gt(
                    "gtselect",
                    {"infile": "in.fits", "outfile": str(dest)},
                    log_path=Path(tmp) / "fail.log",
                )


class TestCatalogHelpers(unittest.TestCase):
    def test_custom_fits_lookup_exact_assoc_and_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_path = _write_test_catalog(
                Path(tmp) / "custom_cat.fit",
                [
                    ("4FGL J2219.4+3229", 334.85, 32.48, "PSR J2219", ""),
                    ("4FGL J0534.5+2201", 83.6331, 22.0145, "Crab", ""),
                    ("4FGL J0001.0+0001", 0.25, 0.02, "DUP_ASSOC", ""),
                    ("4FGL J0002.0+0002", 0.50, 0.04, "DUP_ASSOC", ""),
                    ("4FGL J0003.0+0003", 0.75, 0.06, "CROSS_COL", ""),
                    ("4FGL J0004.0+0004", 1.00, 0.08, "", "CROSS_COL"),
                ],
            )
            m1 = lookup_catalog_source("4fgl  j2219.4+3229 ", cat_path)
            self.assertEqual(m1.source_name, "4FGL J2219.4+3229")
            self.assertEqual(m1.matched_column, "Source_Name")
            self.assertAlmostEqual(m1.ra_deg, 334.85)
            self.assertAlmostEqual(m1.dec_deg, 32.48)

            m2 = lookup_catalog_source("Crab", cat_path)
            self.assertEqual(m2.source_name, "4FGL J0534.5+2201")
            self.assertEqual(m2.matched_column, "ASSOC1")
            self.assertAlmostEqual(m2.ra_deg, 83.6331)

            with self.assertRaisesRegex(ValueError, "matched 2 entries"):
                lookup_catalog_source("DUP_ASSOC", cat_path)

            with self.assertRaisesRegex(ValueError, "matched 2 entries"):
                lookup_catalog_source("CROSS_COL", cat_path)

            with self.assertRaisesRegex(ValueError, "not found"):
                lookup_catalog_source("4FGL J9999.9+9999", cat_path)

    def test_builtin_fermipy_catalogs_lookup(self) -> None:
        cat_4fgl = resolve_catalog_path("4FGL-DR4")
        self.assertTrue(cat_4fgl.is_file())
        m = lookup_catalog_source("4FGL J2219.4+3229", "4FGL-DR4")
        self.assertEqual(m.source_name, "4FGL J2219.4+3229")
        self.assertTrue(334.0 < m.ra_deg < 336.0)
        self.assertTrue(32.0 < m.dec_deg < 33.0)

        m_fl16y = lookup_catalog_source("FL16Y J1105.5-0626", "FL16Y")
        self.assertEqual(m_fl16y.source_name, "FL16Y J1105.5-0626")
        self.assertTrue(165.0 < m_fl16y.ra_deg < 168.0)

    def test_galactic_to_icrs_and_sanitize_id(self) -> None:
        ra, dec = galactic_to_icrs(0.0, 0.0)
        # Galactic center is ~ (266.405, -28.936) deg in ICRS
        self.assertAlmostEqual(ra, 266.405, places=1)
        self.assertAlmostEqual(dec, -28.936, places=1)

        self.assertEqual(sanitize_target_id("4FGL J2219.4+3229"), "4FGL_J2219.4+3229")
        self.assertEqual(sanitize_target_id("Mrk 421 / TeV"), "Mrk_421_TeV")


if __name__ == "__main__":
    unittest.main()
