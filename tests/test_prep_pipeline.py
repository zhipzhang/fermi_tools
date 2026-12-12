"""End-to-end tests for ``fermi_tools.prep`` (stage, extract, ltcube, loader, CLI)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

from astropy.io import fits
from trackyou import Manifest, ManifestNotReadyError

from fermi_tools import cli
from fermi_tools.prep import (
    extract_manifest_path_for,
    find_weekly_gaps,
    load_config,
    load_prepared_target,
    ltcube_manifest_path_for,
    plan_time_bins,
    resolve_gti_evfile,
    run_extract,
    run_ltcube,
    run_prep,
    scan_weekly_files,
    stage_inputs,
    stage_manifest_path_for,
    verify_reused_ltcube,
)
from fermi_tools.time import SECONDS_PER_DAY


def _write_real_weekly_fits(path: Path, tstart: float, tstop: float, n_events: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["TSTART"] = tstart
    primary.header["TSTOP"] = tstop
    col = fits.Column(name="ENERGY", format="E", array=[1000.0] * n_events)
    events = fits.BinTableHDU.from_columns([col], name="EVENTS")
    events.header["TSTART"] = tstart
    events.header["TSTOP"] = tstop
    fits.HDUList([primary, events]).writeto(path, overwrite=True)


def _write_real_ltcube_fits(
    path: Path,
    *,
    tstart: float,
    tstop: float,
    zmax_deg: float = 90.0,
    include_exposure: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["TSTART"] = tstart
    primary.header["TSTOP"] = tstop
    hdus: list[Any] = [primary]
    if include_exposure:
        col = fits.Column(name="COSBINS", format="E", array=[1.0, 2.0])
        exp = fits.BinTableHDU.from_columns([col], name="EXPOSURE")
        exp.header["TSTART"] = tstart
        exp.header["TSTOP"] = tstop
        exp.header["DSTYP1"] = "ZENITH_ANGLE"
        exp.header["DSVAL1"] = f"0:{zmax_deg:g}"
        hdus.append(exp)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def _setup_workspace(
    root: Path,
    *,
    n_weeks: int = 3,
    week_days: float = 10.0,
    time_bin_days: float = 15.0,
    use_time_bins: bool = True,
    merge_time_bins: bool = True,
    ltcube_enabled: bool = True,
    reuse_file: Path | None = None,
    copy_spacecraft: bool = False,
    keep_gtselect_files: bool = False,
    n_workers: int = 1,
) -> Path:
    weekly_dir = root / "weekly"
    t0 = 240000000.0
    step = week_days * SECONDS_PER_DAY
    for idx in range(n_weeks):
        _write_real_weekly_fits(
            weekly_dir / f"lat_photon_weekly_w{idx:03d}_p305_v001.fits",
            t0 + idx * step,
            t0 + (idx + 1) * step,
        )
    sc_file = root / "lat_spacecraft_merged.fits"
    sc_file.write_bytes(b"SPACECRAFT_FT2_PAYLOAD_V1")

    reuse_line = f'reuse_file = "{reuse_file.as_posix()}"' if reuse_file else 'reuse_file = ""'
    cfg_path = root / "prep.toml"
    cfg_path.write_text(
        f"""
[data]
weekly_dir = "{weekly_dir.as_posix()}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{sc_file.as_posix()}"
copy_spacecraft = {"true" if copy_spacecraft else "false"}
output_dir = "{(root / "outputs").as_posix()}"

[selection]
tmin = "auto"
tmax = "auto"
emin_mev = 100.0
emax_mev = 1000000.0
zmax_deg = 90.0
evclass = 128
evtype = 3
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
roicut = false
roi_width_deg = 10.0
extract_radius_margin_deg = 2.0

[ltcube]
enabled = {"true" if ltcube_enabled else "false"}
{reuse_line}
verify_reuse_header = true
use_time_bins = {"true" if use_time_bins else "false"}
time_bin_days = {time_bin_days}
merge_time_bins = {"true" if merge_time_bins else "false"}
dcostheta = 0.025
sky_binsz_deg = 1.0
phibins = 0

[runtime]
n_workers = {n_workers}
chatter = 2
keep_gtselect_files = {"true" if keep_gtselect_files else "false"}

[[targets]]
id = "T1"
ra_deg = 120.0
dec_deg = 30.0
enabled = true
""",
        encoding="utf-8",
    )
    return cfg_path


def _make_fake_run_gt(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    fail_on: set[tuple[str, str]] | None = None,
    n_events: int = 777,
):
    fail_targets = fail_on or set()

    def _fake_run_gt(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        step: Any = None,
    ) -> None:
        calls.append((tool_name, dict(params)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"ran {tool_name}\n", encoding="utf-8")

        out_str = str(params.get("outfile", ""))
        argv = [tool_name] + [f"{k}={v}" for k, v in params.items()]
        should_fail = any(
            tool_name == bad_tool and (not substr or substr in log_path.name or substr in out_str)
            for bad_tool, substr in fail_targets
        )
        if step is not None:
            step.record_command(
                program=tool_name,
                argv=argv,
                shell=f"{tool_name} ...",
                returncode=2 if should_fail else 0,
                log_file=log_path,
                elapsed_seconds=0.05,
            )
        if should_fail:
            raise RuntimeError(f"{tool_name} failed with returncode=2 (see {log_path}).")

        if out_str:
            out_path = Path(out_str)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if tool_name in {"gtselect", "gtmktime"}:
                _write_real_weekly_fits(out_path, 240000000.0, 242592000.0, n_events=n_events)
            else:
                _write_real_ltcube_fits(out_path, tstart=240000000.0, tstop=242592000.0)

    return _fake_run_gt


class TestWeeklyAndPlanning(unittest.TestCase):
    def test_weekly_scan_overlap_and_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "weekly"
            _write_real_weekly_fits(
                wdir / "w002.fits",
                240000000.0 + 3 * SECONDS_PER_DAY,
                240000000.0 + 4 * SECONDS_PER_DAY,
            )
            _write_real_weekly_fits(
                wdir / "w001.fits", 240000000.0, 240000000.0 + 1 * SECONDS_PER_DAY
            )

            files = scan_weekly_files(wdir, "w*.fits")
            self.assertEqual([f.path.name for f in files], ["w001.fits", "w002.fits"])
            gaps = find_weekly_gaps(files)
            self.assertEqual(len(gaps), 1)
            self.assertAlmostEqual(
                float(gaps[0]["end_met"]) - float(gaps[0]["start_met"]),  # type: ignore[arg-type]
                2 * SECONDS_PER_DAY,
            )

            _write_real_weekly_fits(
                wdir / "w003.fits",
                240000000.0 + 0.5 * SECONDS_PER_DAY,
                240000000.0 + 1.5 * SECONDS_PER_DAY,
            )
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                scan_weekly_files(wdir, "w*.fits")

    def test_plan_time_bins_fixed_and_explicit_edges(self) -> None:
        t0 = 240000000.0
        bins = plan_time_bins(t0, t0 + 25.0 * SECONDS_PER_DAY, time_bin_days=10.0)
        self.assertEqual([b.bin_id for b in bins], ["t000", "t001", "t002"])
        self.assertEqual([b.is_full_window for b in bins], [True, True, False])
        self.assertAlmostEqual(bins[-1].tend_met, t0 + 25.0 * SECONDS_PER_DAY)

        explicit = plan_time_bins(
            t0,
            t0 + 25.0 * SECONDS_PER_DAY,
            time_bin_days=10.0,
            time_bin_edges=[t0, t0 + 5.0 * SECONDS_PER_DAY, t0 + 25.0 * SECONDS_PER_DAY],
        )
        self.assertEqual([b.bin_id for b in explicit], ["t000", "t001"])
        self.assertAlmostEqual(explicit[0].tend_met, t0 + 5.0 * SECONDS_PER_DAY)

        with self.assertRaisesRegex(ValueError, "must exactly span"):
            plan_time_bins(
                t0,
                t0 + 25.0 * SECONDS_PER_DAY,
                time_bin_days=10.0,
                time_bin_edges=[t0 - 100.0, t0 + 10.0],
            )

        # Partial interior coverage must also be rejected
        with self.assertRaisesRegex(ValueError, "must exactly span"):
            plan_time_bins(
                t0,
                t0 + 25.0 * SECONDS_PER_DAY,
                time_bin_days=10.0,
                time_bin_edges=[t0 + 1000.0, t0 + 20.0 * SECONDS_PER_DAY],
            )

    def test_verify_reused_ltcube_header_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0, t1 = 240000000.0, 242592000.0
            good = _write_real_ltcube_fits(root / "good.fits", tstart=t0, tstop=t1, zmax_deg=90.0)
            info = verify_reused_ltcube(good, tstart_met=t0, tend_met=t1, zmax_deg=90.0)
            self.assertTrue(info["header_verified"])
            self.assertEqual(info["zmax_deg"], 90.0)

            bad_zmax = _write_real_ltcube_fits(
                root / "bad_zmax.fits", tstart=t0, tstop=t1, zmax_deg=100.0
            )
            with self.assertRaisesRegex(ValueError, "zenith cut"):
                verify_reused_ltcube(bad_zmax, tstart_met=t0, tend_met=t1, zmax_deg=90.0)

            bad_time = _write_real_ltcube_fits(
                root / "bad_time.fits", tstart=t0, tstop=t1 - 5000.0, zmax_deg=90.0
            )
            with self.assertRaisesRegex(ValueError, "TSTOP"):
                verify_reused_ltcube(bad_time, tstart_met=t0, tend_met=t1, zmax_deg=90.0)

            no_exp = _write_real_ltcube_fits(
                root / "no_exp.fits", tstart=t0, tstop=t1, include_exposure=False
            )
            with self.assertRaisesRegex(ValueError, "EXPOSURE"):
                verify_reused_ltcube(no_exp, tstart_met=t0, tend_met=t1, zmax_deg=90.0)

            # Empty EXPOSURE HDU (missing TSTART/TSTOP/DSS) must fail
            empty_exp = root / "empty_exp.fits"
            fits.HDUList(
                [fits.PrimaryHDU(), fits.BinTableHDU(name="EXPOSURE")]
            ).writeto(empty_exp, overwrite=True)
            with self.assertRaisesRegex(ValueError, "missing required TSTART/TSTOP"):
                verify_reused_ltcube(empty_exp, tstart_met=t0, tend_met=t1, zmax_deg=90.0)

            # Missing ZENITH_ANGLE DSS must fail
            no_zenith = root / "no_zenith.fits"
            exp_nz = fits.BinTableHDU(name="EXPOSURE")
            exp_nz.header["TSTART"] = t0
            exp_nz.header["TSTOP"] = t1
            fits.HDUList([fits.PrimaryHDU(), exp_nz]).writeto(no_zenith, overwrite=True)
            with self.assertRaisesRegex(ValueError, "missing ZENITH_ANGLE"):
                verify_reused_ltcube(no_zenith, tstart_met=t0, tend_met=t1, zmax_deg=90.0)

            # Malformed DSVAL1 must fail
            bad_dss = root / "bad_dss.fits"
            exp_bd = fits.BinTableHDU(name="EXPOSURE")
            exp_bd.header["TSTART"] = t0
            exp_bd.header["TSTOP"] = t1
            exp_bd.header["DSTYP1"] = "ZENITH_ANGLE"
            exp_bd.header["DSVAL1"] = "not_a_range"
            fits.HDUList([fits.PrimaryHDU(), exp_bd]).writeto(bad_dss, overwrite=True)
            with self.assertRaisesRegex(ValueError, "invalid zenith DSS"):
                verify_reused_ltcube(bad_dss, tstart_met=t0, tend_met=t1, zmax_deg=90.0)


class TestPrepPipeline(unittest.TestCase):
    def test_layer1_stage_inputs_copy_reuse_invalidate_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(_setup_workspace(Path(tmp), copy_spacecraft=True))
            mpath = stage_manifest_path_for(cfg.output_dir)

            dry = stage_inputs(cfg, dry_run=True)
            self.assertEqual(dry.steps["stage_inputs"].status, "dry_run")
            self.assertFalse(mpath.exists())

            m1 = stage_inputs(cfg)
            self.assertEqual(m1.status, "completed")
            plist = m1.resolve_path(m1.products["photon_list"])
            copied_sc = m1.resolve_path(m1.products["spacecraft"])
            self.assertTrue(plist.is_file() and copied_sc.is_file())
            self.assertEqual(m1.verify_outputs(), [])

            mtime_before = plist.stat().st_mtime_ns
            m2 = stage_inputs(cfg)
            self.assertEqual(m2.steps["stage_inputs"].status, "reused")
            self.assertEqual(plist.stat().st_mtime_ns, mtime_before)

            plist.unlink()
            m3 = stage_inputs(cfg)
            self.assertEqual(m3.steps["stage_inputs"].status, "completed")
            self.assertIn("missing", m3.steps["stage_inputs"].reason or "")

    def test_layer2_extract_fresh_reuse_invalidate_keep_sel_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(_setup_workspace(Path(tmp), keep_gtselect_files=True))
            mpath = extract_manifest_path_for(cfg.output_dir, "T1")

            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                dry = run_extract(cfg, dry_run=True)
                self.assertEqual(dry["T1"].steps["extract"].status, "dry_run")
                self.assertEqual(calls, [])
                self.assertFalse(mpath.exists())

                res = run_extract(cfg)
                self.assertEqual(res["T1"].status, "completed")
                self.assertEqual(res["T1"].summary["n_events"], 777)
                self.assertEqual([c[0] for c in calls], ["gtselect", "gtmktime"])

                loaded = Manifest.load(mpath, workspace=cfg.output_dir, require_ready=True)
                self.assertEqual(loaded.products["evfile"], "T1_ev_gti.fits")
                self.assertEqual(loaded.products["evfile_gtselect"], "T1_ev_sel.fits")
                self.assertTrue(loaded.resolve_path(loaded.products["evfile_gtselect"]).is_file())
                self.assertEqual(
                    [cmd.program for cmd in loaded.steps["extract"].commands],
                    ["gtselect", "gtmktime"],
                )
                self.assertEqual(loaded.verify_outputs(), [])

                res2 = run_extract(cfg)
                self.assertEqual(res2["T1"].steps["extract"].status, "reused")
                self.assertEqual(len(calls), 2)

                cfg_zmax = replace(cfg, selection=replace(cfg.selection, zmax_deg=100.0))
                res3 = run_extract(cfg_zmax)
                self.assertEqual(res3["T1"].steps["extract"].status, "completed")
                self.assertIn("zmax_deg", res3["T1"].steps["extract"].reason or "")
                self.assertEqual(len(calls), 4)

            with (
                mock.patch(
                    "fermi_tools.gt.run_gt",
                    side_effect=_make_fake_run_gt(calls, fail_on={("gtmktime", "")}),
                ),
                self.assertRaisesRegex(RuntimeError, "T1"),
            ):
                run_extract(cfg_zmax, force=True)

            with self.assertRaises(ManifestNotReadyError):
                Manifest.load(mpath, workspace=cfg.output_dir, require_ready=True)

            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                recovered = run_extract(cfg_zmax)
                self.assertEqual(recovered["T1"].status, "completed")

    def test_layer3_ltcube_all_four_modes_and_loader(self) -> None:
        # 1) Disabled (skip)
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(_setup_workspace(Path(tmp), ltcube_enabled=False))
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                res = run_prep(cfg)
            self.assertIsNone(res.ltcube_manifest)
            self.assertFalse(ltcube_manifest_path_for(cfg.output_dir).exists())

            loaded_opt = load_prepared_target(cfg.output_dir, "T1", require_ltcube=False)
            self.assertIsNone(loaded_opt.ltcube)
            self.assertEqual(loaded_opt.n_events, 777)
            with self.assertRaises(FileNotFoundError):
                load_prepared_target(cfg.output_dir, "T1", require_ltcube=True)

        # 2) Reuse existing external ltcube (with header verification)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = 240000000.0
            t1 = t0 + 30.0 * SECONDS_PER_DAY
            ext_lt = _write_real_ltcube_fits(root / "shared_lt.fits", tstart=t0, tstop=t1)
            calls = []
            cfg = load_config(_setup_workspace(root, reuse_file=ext_lt))
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                res = run_prep(cfg)
                self.assertIsNotNone(res.ltcube_manifest)
                assert res.ltcube_manifest is not None
                self.assertEqual(res.ltcube_manifest.summary["mode"], "reuse")
                # Only gtselect + gtmktime ran; no gtltcube!
                self.assertEqual([c[0] for c in calls], ["gtselect", "gtmktime"])

                lt2 = run_ltcube(cfg, stage_manifest=res.stage_manifest)
                assert lt2 is not None
                self.assertEqual(lt2.steps["reuse_ltcube"].status, "reused")

            loaded = load_prepared_target(cfg.output_dir, "T1", require_ltcube=True)
            self.assertEqual(loaded.ltcube, ext_lt.resolve())

        # 3) Single full-window ltcube (use_time_bins = False)
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            cfg = load_config(_setup_workspace(Path(tmp), use_time_bins=False))
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                res = run_prep(cfg)
            assert res.ltcube_manifest is not None
            self.assertEqual(res.ltcube_manifest.summary["mode"], "single")
            self.assertEqual([c[0] for c in calls], ["gtselect", "gtmktime", "gtltcube"])
            loaded = load_prepared_target(cfg.output_dir, "T1", require_ltcube=True)
            self.assertIsNotNone(loaded.ltcube)
            self.assertEqual(loaded.ltcube_time_bins, {})

        # 4) Time-binned ltcube: dry-run, partial failure, recovery, reuse, prune, unmerged
        with tempfile.TemporaryDirectory() as tmp:
            ext_calls: list[tuple[str, dict[str, Any]]] = []
            lt_calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(
                _setup_workspace(Path(tmp), n_weeks=3, week_days=10.0, time_bin_days=15.0)
            )
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(ext_calls)):
                staged = stage_inputs(cfg)
                run_extract(cfg, stage_manifest=staged)

            lt_mpath = ltcube_manifest_path_for(cfg.output_dir)
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(lt_calls)):
                dry_lt = run_ltcube(cfg, stage_manifest=staged, dry_run=True)
                assert dry_lt is not None
                self.assertEqual(dry_lt.steps["time_bin:t000"].status, "dry_run")
                self.assertEqual(dry_lt.steps["time_bin:t001"].status, "dry_run")
                self.assertEqual(dry_lt.steps["merge_ltcube"].status, "dry_run")
                self.assertEqual(lt_calls, [])
                self.assertFalse(lt_mpath.exists())

            with (
                mock.patch(
                    "fermi_tools.gt.run_gt",
                    side_effect=_make_fake_run_gt(lt_calls, fail_on={("gtltcube", "t001")}),
                ),
                self.assertRaisesRegex(RuntimeError, "t001"),
            ):
                run_ltcube(cfg, stage_manifest=staged)
            with self.assertRaises(ManifestNotReadyError):
                Manifest.load(lt_mpath, workspace=cfg.output_dir, require_ready=True)

            lt_calls.clear()
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(lt_calls)):
                lt_m = run_ltcube(cfg, stage_manifest=staged)
                assert lt_m is not None
                self.assertEqual(lt_m.steps["time_bin:t000"].status, "reused")
                self.assertEqual(lt_m.steps["time_bin:t001"].status, "completed")
                self.assertEqual(lt_m.steps["merge_ltcube"].status, "completed")
                self.assertEqual(
                    [c.program for c in lt_m.steps["time_bin:t001"].commands],
                    ["gtselect", "gtltcube"],
                )
                self.assertEqual([c[0] for c in lt_calls], ["gtselect", "gtltcube", "gtltsum"])

                lt_calls.clear()
                lt_m2 = run_ltcube(cfg, stage_manifest=staged)
                assert lt_m2 is not None
                self.assertEqual(lt_m2.steps["merge_ltcube"].status, "reused")
                self.assertEqual(lt_calls, [])

                loaded = load_prepared_target(cfg.output_dir, "T1", require_ltcube=True)
                self.assertIsNotNone(loaded.ltcube)
                self.assertEqual(sorted(loaded.ltcube_time_bins.keys()), ["t000", "t001"])

                # Switch to 1 bin -> prunes stale t001 and copies instead of gtltsum
                cfg_single_bin = replace(
                    cfg, ltcube=replace(cfg.ltcube, time_bin_days=40.0)
                )
                lt_m3 = run_ltcube(cfg_single_bin, stage_manifest=staged)
                assert lt_m3 is not None
                self.assertEqual(lt_m3.summary["n_time_bins"], 1)
                self.assertEqual([c[0] for c in lt_calls], ["gtselect", "gtltcube"])
                pruned = Manifest.load(lt_mpath, workspace=cfg.output_dir, require_ready=True)
                self.assertEqual(set(pruned.steps.keys()), {"time_bin:t000", "merge_ltcube"})

                # Unmerged time bins
                lt_calls.clear()
                cfg_unmerged = replace(
                    cfg_single_bin, ltcube=replace(cfg_single_bin.ltcube, merge_time_bins=False)
                )
                lt_m4 = run_ltcube(cfg_unmerged, stage_manifest=staged)
                assert lt_m4 is not None
                self.assertNotIn("full_ltcube", lt_m4.products)
                self.assertEqual(set(lt_m4.steps.keys()), {"time_bin:t000"})

    def test_resolve_gti_evfile_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(_setup_workspace(Path(tmp)))
            staged = stage_inputs(cfg)

            with self.assertRaisesRegex(RuntimeError, "No compatible completed target extraction"):
                resolve_gti_evfile(cfg, staged)

            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                run_extract(cfg, stage_manifest=staged)
            tid, evfile = resolve_gti_evfile(cfg, staged)
            self.assertEqual(tid, "T1")
            self.assertTrue(evfile.is_file())

            cfg_bad = replace(
                cfg, selection=replace(cfg.selection, gtmktime_filter="DATA_QUAL>0")
            )
            with self.assertRaisesRegex(RuntimeError, "gtmktime_filter"):
                resolve_gti_evfile(cfg_bad, staged)

    def test_cli_all_dry_run_run_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg_path = _setup_workspace(Path(tmp), n_weeks=2, week_days=10.0, time_bin_days=10.0)

            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(["prep", "all", "-c", str(cfg_path), "--dry-run"])
                self.assertEqual(rc, 0)
                self.assertEqual(calls, [])
                self.assertIn("[DRY-RUN]", buf.getvalue())

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc = cli.main(["prep", "all", "-c", str(cfg_path)])
                self.assertEqual(rc, 0)
                self.assertGreater(len(calls), 0)

                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    rc = cli.main(["prep", "check", "-c", str(cfg_path)])
                self.assertEqual(rc, 0)
                out = buf3.getvalue()
                self.assertIn("Stage manifest: completed", out)
                self.assertIn("extract=completed (n_events=777)", out)
                self.assertIn("bins=2/2", out)

                # Corrupting stage manifest must make `prep check` return nonzero
                cfg = load_config(cfg_path)
                stage_manifest_path_for(cfg.output_dir).write_text("{corrupt", encoding="utf-8")
                buf4 = io.StringIO()
                with contextlib.redirect_stdout(buf4):
                    rc_bad = cli.main(["prep", "check", "-c", str(cfg_path)])
                self.assertEqual(rc_bad, 1)
                self.assertIn("corrupt", buf4.getvalue())

            # Missing config file produces clean stderr error and exit code 1
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_err = cli.main(["prep", "check", "-c", "/nonexistent/prep.toml"])
            self.assertEqual(rc_err, 1)
            self.assertIn("[ERROR]", err_buf.getvalue())

    def test_review_hardening_dry_run_loader_compat_mutated_files_and_self_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[tuple[str, dict[str, Any]]] = []
            cfg = load_config(_setup_workspace(root, use_time_bins=False))

            # 1) Fresh Python-API run_prep(dry_run=True) does not crash when ltcube needs GTI
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                dry = run_prep(cfg, dry_run=True)
                self.assertIsNone(dry.ltcube_manifest)
                self.assertEqual(calls, [])

                # Run fresh pipeline
                res = run_prep(cfg)
                self.assertIsNotNone(res.ltcube_manifest)

                # 2) Mutating event file on disk is rejected by both resolve_gti_evfile and loader
                ev_path = res.extract_manifests["T1"].resolve_path(
                    res.extract_manifests["T1"].products["evfile"]
                )
                ev_path.write_bytes(b"TAMPERED")
                with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                    resolve_gti_evfile(cfg, res.stage_manifest)
                with self.assertRaisesRegex(RuntimeError, "output integrity"):
                    load_prepared_target(cfg.output_dir, "T1")

                # Re-extract with changed zmax -> incompatible with old ltcube in loader
                cfg_zmax = replace(cfg, selection=replace(cfg.selection, zmax_deg=100.0))
                run_extract(cfg_zmax, stage_manifest=res.stage_manifest, force=True)
                with self.assertRaisesRegex(ValueError, "Incompatible ltcube zmax_deg"):
                    load_prepared_target(cfg.output_dir, "T1")

        # 3) Mutating an external reused ltcube is caught by load_prepared_target
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = 240000000.0
            t1 = t0 + 30.0 * SECONDS_PER_DAY
            ext_lt = _write_real_ltcube_fits(root / "ext_lt.fits", tstart=t0, tstop=t1)
            calls = []
            cfg = load_config(_setup_workspace(root, reuse_file=ext_lt))
            with mock.patch("fermi_tools.gt.run_gt", side_effect=_make_fake_run_gt(calls)):
                run_prep(cfg)
            ext_lt.write_bytes(b"MUTATED_EXTERNAL_LTCUBE")
            with self.assertRaisesRegex(RuntimeError, "Reused ltcube file no longer matches"):
                load_prepared_target(cfg.output_dir, "T1")

        # 4) copy_spacecraft=True when spacecraft_file is already in <output_dir>/prep/
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config(_setup_workspace(root, copy_spacecraft=True))
            staged_sc = cfg.output_dir / "prep" / "lat_spacecraft_merged.fits"
            staged_sc.parent.mkdir(parents=True, exist_ok=True)
            staged_sc.write_bytes(b"ALREADY_IN_PREP")
            cfg_self = replace(cfg, data=replace(cfg.data, spacecraft_file=staged_sc))
            m = stage_inputs(cfg_self)
            self.assertEqual(m.status, "completed")
            self.assertFalse(m.summary["spacecraft_copied"])

    def test_parallel_pool_execution_with_two_workers(self) -> None:
        from fermi_tools.parallel import run_parallel

        jobs = [
            ("a", pow, (2, 8), {}),
            ("b", pow, (3, 4), {}),
            ("c", pow, (5, 3), {}),
        ]
        results, errors = run_parallel(jobs, workers=2)
        self.assertEqual(errors, {})
        self.assertEqual(results, {"a": 256, "b": 81, "c": 125})


if __name__ == "__main__":
    unittest.main()
