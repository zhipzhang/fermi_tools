"""Fermi-LAT data preparation pipeline tracked per layer with ``trackyou``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trackyou import Manifest

from .config import (
    DataConfig,
    LtcubeConfig,
    PrepConfig,
    ResolvedTarget,
    RuntimeConfig,
    SelectionConfig,
    TargetSpec,
    apply_cli_overrides,
    load_config,
)
from .contracts import (
    CONTRACT_SCHEMA_VERSION,
    ltcube_contract_path_for,
    read_ltcube_contract,
    read_target_contract,
    target_contract_path_for,
)
from .extract import extract_manifest_path_for, extract_target, run_extract, target_dir_for
from .loader import (
    DATA_DIRS_ENV_VAR,
    PreparedSelection,
    PreparedTarget,
    load_prepared_target,
)
from .ltcube import (
    TimeBin,
    inspect_ltcube_header,
    ltcube_dir_for,
    ltcube_manifest_path_for,
    plan_time_bins,
    resolve_gti_evfile,
    run_ltcube,
    verify_reused_ltcube,
)
from .stage import (
    WeeklyFile,
    find_weekly_gaps,
    prep_dir_for,
    resolve_time_window,
    scan_weekly_files,
    stage_inputs,
    stage_manifest_path_for,
)


@dataclass(frozen=True)
class PrepResult:
    """Combined manifests returned by :func:`run_prep`."""

    stage_manifest: Manifest
    extract_manifests: dict[str, Manifest]
    ltcube_manifest: Manifest | None


def run_prep(
    config: PrepConfig,
    *,
    target_ids: Sequence[str] | None = None,
    gti_target_id: str | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> PrepResult:
    """Run the full ``prep`` pipeline: ``stage_inputs`` -> ``extract`` -> ``ltcube``."""
    staged = stage_inputs(config, dry_run=dry_run, force=force)
    extracted = run_extract(
        config,
        target_ids=target_ids,
        stage_manifest=staged,
        dry_run=dry_run,
        force=force,
    )
    if dry_run:
        try:
            lt_manifest = run_ltcube(
                config,
                gti_target_id=gti_target_id,
                stage_manifest=staged,
                dry_run=True,
                force=force,
            )
        except RuntimeError:
            lt_manifest = None
    else:
        lt_manifest = run_ltcube(
            config,
            gti_target_id=gti_target_id,
            stage_manifest=staged,
            dry_run=False,
            force=force,
        )
    return PrepResult(
        stage_manifest=staged,
        extract_manifests=extracted,
        ltcube_manifest=lt_manifest,
    )


__all__ = [
    "CONTRACT_SCHEMA_VERSION",
    "DATA_DIRS_ENV_VAR",
    "DataConfig",
    "LtcubeConfig",
    "PrepConfig",
    "PrepResult",
    "PreparedSelection",
    "PreparedTarget",
    "ResolvedTarget",
    "RuntimeConfig",
    "SelectionConfig",
    "TargetSpec",
    "TimeBin",
    "WeeklyFile",
    "apply_cli_overrides",
    "extract_manifest_path_for",
    "extract_target",
    "find_weekly_gaps",
    "inspect_ltcube_header",
    "load_config",
    "load_prepared_target",
    "ltcube_contract_path_for",
    "ltcube_dir_for",
    "ltcube_manifest_path_for",
    "plan_time_bins",
    "prep_dir_for",
    "read_ltcube_contract",
    "read_target_contract",
    "resolve_gti_evfile",
    "resolve_time_window",
    "run_extract",
    "run_ltcube",
    "run_prep",
    "scan_weekly_files",
    "stage_inputs",
    "stage_manifest_path_for",
    "target_contract_path_for",
    "target_dir_for",
    "verify_reused_ltcube",
]
