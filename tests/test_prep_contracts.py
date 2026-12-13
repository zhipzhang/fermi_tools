"""Tests for Stage 1 deliverable contracts (target.json / ltcube.json), loader, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from test_prep_pipeline import _make_fake_run_gt, _setup_workspace, _write_real_ltcube_fits

from fermi_tools import cli
from fermi_tools.prep import (
    DATA_DIRS_ENV_VAR,
    PreparedSelection,
    load_config,
    load_prepared_target,
    ltcube_contract_path_for,
    read_ltcube_contract,
    read_target_contract,
    run_prep,
    target_contract_path_for,
)
from fermi_tools.prep.extract import extract_manifest_path_for
from fermi_tools.prep.ltcube import ltcube_manifest_path_for
from fermi_tools.time import SECONDS_PER_DAY

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class TestPrepContractsAndLoader(unittest.TestCase):
    def test_prep_toml_schema_version_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _setup_workspace(root)
            original = cfg_path.read_text(encoding="utf-8")

            cfg_path.write_text("schema_version = 1\n" + original, encoding="utf-8")
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.targets[0].effective_id, "T1")

            cfg_path.write_text("schema_version = 2\n" + original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported prep.toml schema_version"):
                load_config(cfg_path)

    def test_contracts_written_on_run_and_reuse_and_skipped_on_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(_setup_workspace(root, use_time_bins=False))

            t_contract = target_contract_path_for(cfg.output_dir, "T1")
            lt_contract = ltcube_contract_path_for(cfg.output_dir)

            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                run_prep(cfg, dry_run=True)
                self.assertFalse(t_contract.exists())
                self.assertFalse(lt_contract.exists())

                run_prep(cfg)
                self.assertTrue(t_contract.is_file())
                self.assertTrue(lt_contract.is_file())

                tdata = read_target_contract(t_contract)
                self.assertEqual(tdata["schema_version"], 1)
                self.assertEqual(tdata["kind"], "fermi_tools.prep.target")
                self.assertEqual(tdata["target_id"], "T1")
                self.assertEqual(tdata["files"]["evfile"]["path"], "T1_ev_gti.fits")
                self.assertGreater(tdata["files"]["evfile"]["size_bytes"], 0)
                self.assertEqual(tdata["selection"]["emin_mev"], 100.0)
                self.assertEqual(tdata["selection"]["evclass"], 128)
                self.assertEqual(tdata["selection"]["evtype"], 3)

                ltdata = read_ltcube_contract(lt_contract)
                self.assertEqual(ltdata["schema_version"], 1)
                self.assertEqual(ltdata["mode"], "single")
                self.assertEqual(ltdata["files"]["full_ltcube"]["path"], "ltcube_full.fits")
                self.assertEqual(ltdata["grid"]["dcostheta"], 0.025)

                # Delete contracts, re-run with cached trackyou manifests -> contracts regenerated
                t_contract.unlink()
                lt_contract.unlink()
                calls.clear()
                res2 = run_prep(cfg)
                self.assertEqual(calls, [])
                self.assertEqual(res2.extract_manifests["T1"].steps["extract"].status, "reused")
                self.assertTrue(t_contract.is_file())
                self.assertTrue(lt_contract.is_file())

                # Deleting trackyou manifests still allows load_prepared_target via contracts
                extract_manifest_path_for(cfg.output_dir, "T1").unlink()
                ltcube_manifest_path_for(cfg.output_dir).unlink()
                loaded = load_prepared_target(cfg.output_dir, "T1")
                self.assertIsInstance(loaded.selection, PreparedSelection)
                self.assertEqual(loaded.ra_deg, 120.0)
                self.assertEqual(loaded.dec_deg, 30.0)
                self.assertEqual(loaded.selection.zmax_deg, 90.0)
                self.assertEqual(loaded.ltcube_mode, "single")
                self.assertEqual(loaded.ltcube_zmax_deg, 90.0)
                self.assertEqual(loaded.target_contract_path, t_contract)
                self.assertEqual(loaded.ltcube_contract_path, lt_contract)
                self.assertIsNone(loaded.extract_manifest_path)

    def test_relocated_four_step_resolution_and_size_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "outputs"
            t_dir = out_dir / "prep" / "targets" / "DA495"
            lt_dir = out_dir / "prep" / "ltcube"
            t_dir.mkdir(parents=True)
            lt_dir.mkdir(parents=True)

            # Copy golden v1 contracts containing unreachable cluster /disk/gamma/... paths
            shutil.copy2(FIXTURES_DIR / "prep_v1_target.json", t_dir / "target.json")
            shutil.copy2(FIXTURES_DIR / "prep_v1_ltcube.json", lt_dir / "ltcube.json")

            ev_bytes = b"0123456789abcdef01234567"  # 24 bytes
            sc_bytes = b"SPACECRAFT_LOCAL_28_BYTES!!!"  # 28 bytes
            lt_bytes = b"LTCUBE_LOCAL_20BYTE!"  # 20 bytes
            (t_dir / "DA495_ev_gti.fits").write_bytes(ev_bytes)

            # Without data_dirs/env/overrides, missing external FT2 gives actionable error
            with self.assertRaisesRegex(FileNotFoundError, "expected 28 bytes"):
                load_prepared_target(out_dir, "DA495")

            # Step 4a: data_dirs resolves FT2 & ltcube + verifies exact byte size
            local_data = root / "data"
            local_data.mkdir()
            sc_local = local_data / "lat_spacecraft_merged.fits"
            lt_local = local_data / "ltcube_full.fits"
            sc_local.write_bytes(sc_bytes)
            lt_local.write_bytes(lt_bytes)
            # Touch mtime to simulate scp/rsync timestamp change -> must still succeed!
            os.utime(sc_local, (1234567890, 1234567890))
            os.utime(lt_local, (1234567890, 1234567890))

            loaded = load_prepared_target(out_dir, "DA495", data_dirs=[local_data])
            self.assertEqual(loaded.scfile, sc_local.resolve())
            self.assertEqual(loaded.ltcube, lt_local.resolve())
            self.assertEqual(loaded.resolution_sources["evfile"], "contract")
            self.assertEqual(loaded.resolution_sources["spacecraft"], "data_dir")
            self.assertEqual(loaded.resolution_sources["ltcube"], "data_dir")
            self.assertEqual(loaded.selection.emin_mev, 100.0)
            self.assertEqual(loaded.selection.roi_width_deg, 15.0)
            self.assertEqual(loaded.n_events, 11796823)

            # Step 4b: FERMI_TOOLS_DATA_DIRS environment variable works with zero code changes
            with mock.patch.dict(os.environ, {DATA_DIRS_ENV_VAR: str(local_data)}):
                loaded_env = load_prepared_target(out_dir, "DA495")
                self.assertEqual(loaded_env.scfile, sc_local.resolve())
                self.assertEqual(loaded_env.resolution_sources["spacecraft"], "env")
                self.assertEqual(loaded_env.resolution_sources["ltcube"], "env")

            # Step 3: symlink/copy inside outputs/prep/ takes precedence over data_dirs
            prep_sc = out_dir / "prep" / "lat_spacecraft_merged.fits"
            prep_sc.symlink_to(sc_local)
            loaded_prep = load_prepared_target(out_dir, "DA495", data_dirs=[local_data])
            self.assertEqual(loaded_prep.resolution_sources["spacecraft"], "prep_dir")
            prep_sc.unlink()

            # Step 1: explicit scfile/ltcube overrides work even with renamed files
            renamed_sc = root / "custom_ft2_name.fits"
            renamed_lt = root / "custom_lt_name.fits"
            renamed_sc.write_bytes(sc_bytes)
            renamed_lt.write_bytes(lt_bytes)
            loaded_ovr = load_prepared_target(
                out_dir, "DA495", scfile=renamed_sc, ltcube=renamed_lt
            )
            self.assertEqual(loaded_ovr.scfile, renamed_sc.resolve())
            self.assertEqual(loaded_ovr.ltcube, renamed_lt.resolve())
            self.assertEqual(loaded_ovr.resolution_sources["spacecraft"], "override")
            self.assertEqual(loaded_ovr.resolution_sources["ltcube"], "override")

            # Size mismatch (off by 1 byte) is rejected even on explicit override
            bad_sc = root / "wrong_size_ft2.fits"
            bad_sc.write_bytes(sc_bytes + b"X")
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                load_prepared_target(out_dir, "DA495", scfile=bad_sc, ltcube=renamed_lt)

            # Opt-in verify_size=False allows bypassing byte check
            loaded_unchecked = load_prepared_target(
                out_dir, "DA495", scfile=bad_sc, ltcube=renamed_lt, verify_size=False
            )
            self.assertEqual(loaded_unchecked.scfile, bad_sc.resolve())

    def test_golden_legacy_manifest_fallback_without_contracts(self) -> None:
        """Historical directories with only manifest.json still load seamlessly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "outputs"
            t_dir = out_dir / "prep" / "targets" / "DA495"
            lt_dir = out_dir / "prep" / "ltcube"
            t_dir.mkdir(parents=True)
            lt_dir.mkdir(parents=True)

            shutil.copy2(
                FIXTURES_DIR / "prep_legacy_extract_manifest.json", t_dir / "manifest.json"
            )
            shutil.copy2(
                FIXTURES_DIR / "prep_legacy_ltcube_manifest.json", lt_dir / "manifest.json"
            )

            (t_dir / "DA495_ev_gti.fits").write_bytes(b"0123456789abcdef01234567")  # 24 B
            local_data = root / "data"
            local_data.mkdir()
            (local_data / "lat_spacecraft_merged.fits").write_bytes(
                b"SPACECRAFT_LOCAL_28_BYTES!!!"  # 28 B
            )
            (local_data / "ltcube_full.fits").write_bytes(b"LTCUBE_LOCAL_20BYTE!")  # 20 B

            loaded = load_prepared_target(out_dir, "DA495", data_dirs=[local_data])
            self.assertIsNone(loaded.target_contract_path)
            self.assertIsNotNone(loaded.extract_manifest_path)
            self.assertEqual(loaded.ra_deg, 298.0708)
            self.assertEqual(loaded.selection.emin_mev, 100.0)
            self.assertEqual(loaded.selection.zmax_deg, 90.0)
            self.assertEqual(loaded.ltcube_mode, "reuse")
            self.assertEqual(loaded.resolution_sources["spacecraft"], "data_dir")

            # Truncating local FT2 still triggers size mismatch even on legacy manifest fallback
            (local_data / "lat_spacecraft_merged.fits").write_bytes(b"SHORT")
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                load_prepared_target(out_dir, "DA495", data_dirs=[local_data])

    def test_contract_schema_version_rejection_and_cli_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = 240000000.0
            t1 = t0 + 20.0 * SECONDS_PER_DAY
            ext_lt = _write_real_ltcube_fits(root / "ltcube_ext.fits", tstart=t0, tstop=t1)
            cfg_path = _setup_workspace(root, n_weeks=2, week_days=10.0, reuse_file=ext_lt)
            calls: list[tuple[str, dict[str, Any]]] = []
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                cfg = load_config(cfg_path)
                run_prep(cfg)

            # Inspect succeeds via CLI without prep.toml
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    ["prep", "inspect", "--output-dir", str(cfg.output_dir), "--target", "T1"]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Target:     T1", out)
            self.assertIn("size OK", out)
            self.assertIn("deliverable contract OK", out)

            # Relocate FT2 & ltcube and inspect with --data-dir
            reloc_dir = root / "relocated_data"
            reloc_dir.mkdir()
            shutil.move(
                str(root / "lat_spacecraft_merged.fits"),
                str(reloc_dir / "lat_spacecraft_merged.fits"),
            )
            shutil.move(str(ext_lt), str(reloc_dir / "ltcube_ext.fits"))

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli.main(
                    [
                        "prep",
                        "inspect",
                        "--output-dir",
                        str(cfg.output_dir),
                        "--target",
                        "T1",
                        "--data-dir",
                        str(reloc_dir),
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertIn("[data_dir]", buf2.getvalue())

            # Unsupported contract schema_version fails cleanly
            t_contract = target_contract_path_for(cfg.output_dir, "T1")
            raw = json.loads(t_contract.read_text(encoding="utf-8"))
            raw["schema_version"] = 99
            t_contract.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported contract schema_version"):
                load_prepared_target(cfg.output_dir, "T1", data_dirs=[reloc_dir])


if __name__ == "__main__":
    unittest.main()
