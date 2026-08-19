#!/usr/bin/env python3
"""Build a strict 12-task by layouts-0/1 Pi0.5 evaluation manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


SCHEMA = "robodojo-pi05-12x2-eval-v1"
IDENTITY_SCHEMA = "robodojo-pi05-12x2-identity-v1"
BASE_TASKS = (
    "arrange_largest_number", "fold_clothes", "hang_mugs", "make_toast",
    "pack_objects_into_box", "pour_liquid_into_cup", "push_T",
    "sort_nesting_dolls_by_size", "stack_blocks", "stack_bowls",
    "store_laptop_and_headphones", "sweep_blocks",
)
CAMPAIGN_ID = re.compile(r"^[A-Za-z0-9._-]+$")


class ManifestError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ManifestError(f"expected JSON object: {path}")
    return document


def _hash(value: object, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ManifestError(f"invalid {label}")
    return value


def _tasks(template: dict[str, Any]) -> list[dict[str, Any]]:
    rows = template.get("tasks")
    if not isinstance(rows, list) or [row.get("task_id") for row in rows] != list(BASE_TASKS):
        raise ManifestError("template task order is not the exact 12-task base registry")
    normalized = []
    for row in rows:
        horizon = row.get("execution_horizon")
        if horizon not in {3, 5, 10}:
            raise ManifestError("template execution horizon is invalid")
        normalized.append({"task_id": row["task_id"], "execution_horizon": horizon})
    return normalized


def build_manifest(
    template_path: Path,
    checkpoint_identity_path: Path,
    *,
    campaign_id: str,
    checkpoint_root: str,
    checkpoint_step: int,
    asset_id: str,
    remote_identity_path: Path | None,
    evaluation_only_exception_required: bool = False,
) -> dict[str, Any]:
    if not CAMPAIGN_ID.fullmatch(campaign_id) or checkpoint_step < 0 or not asset_id:
        raise ManifestError("invalid campaign/checkpoint identity")
    template = _read(template_path)
    checkpoint_identity = _read(checkpoint_identity_path)
    tasks = _tasks(template)
    checkpoint_realpath = f"{checkpoint_root.rstrip('/')}/{checkpoint_step}"
    if checkpoint_identity.get("checkpoint_realpath") != checkpoint_realpath:
        raise ManifestError("checkpoint identity realpath mismatch")
    params = checkpoint_identity.get("params_tree")
    if not isinstance(params, dict):
        raise ManifestError("checkpoint params identity is missing")
    params_sha = _hash(params.get("sha256"), "checkpoint params hash")
    norm_sha = _hash(checkpoint_identity.get("norm_stats_sha256"), "checkpoint norm hash")
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "campaign_id": campaign_id,
        "checkpoint": {"root": checkpoint_root, "step": checkpoint_step, "asset_id": asset_id},
        "seed": 0,
        "tasks": tasks,
        "layout_ids": [0, 1],
        "trace_identity_required": True,
        "evaluation_authorization": {
            "mode": (
                "manifest_bound_offline_fail_exception"
                if evaluation_only_exception_required
                else "standard"
            ),
            "exception_required": evaluation_only_exception_required,
        },
        "hard_boundaries": {
            "lane": "official_base_only",
            "random_evaluated": False,
            "training_allowed": False,
            "agent_allowed": False,
            "rl_allowed": False,
            "production_mutation_allowed": False,
        },
        "limits": {
            "max_wallclock_seconds": 32400,
            "max_attempts_per_episode": 2,
            "min_free_bytes": 8589934592,
        },
        "candidate_provenance": {
            "template_sha256": sha256(template_path),
            "checkpoint_identity_sha256": sha256(checkpoint_identity_path),
            "checkpoint_params_file_count": params.get("file_count"),
            "checkpoint_params_size_bytes": params.get("size_bytes"),
        },
    }
    if remote_identity_path is None:
        manifest["identities"] = {
            "identity_document_sha256": "0" * 64,
            "params_tree_sha256": params_sha,
            "norm_stats_sha256": norm_sha,
            "policy_files_sha256": "0" * 64,
            "driver_files_sha256": "0" * 64,
            "layout_assets_sha256": {},
        }
        manifest["manifest_status"] = "DRAFT_REMOTE_IDENTITY_REQUIRED"
        return manifest

    remote = _read(remote_identity_path)
    if remote.get("schema") != IDENTITY_SCHEMA or remote.get("checkpoint_realpath") != checkpoint_realpath:
        raise ManifestError("remote identity schema or checkpoint mismatch")
    remote_params = remote.get("params_tree")
    remote_norm = remote.get("norm_stats")
    if not isinstance(remote_params, dict) or not isinstance(remote_norm, dict):
        raise ManifestError("remote checkpoint identity is incomplete")
    if remote_params.get("sha256") != params_sha or remote_norm.get("sha256") != norm_sha:
        raise ManifestError("remote params or norm differs from checkpoint evidence")
    layouts = remote.get("layout_assets")
    expected_layouts = {f"{task}:{layout}" for task in BASE_TASKS for layout in (0, 1)}
    if not isinstance(layouts, dict) or set(layouts) != expected_layouts:
        raise ManifestError("remote layout identity set is not exactly 12x2")
    manifest["identities"] = {
        "identity_document_sha256": sha256(remote_identity_path),
        "params_tree_sha256": params_sha,
        "norm_stats_sha256": norm_sha,
        "policy_files_sha256": _hash(remote.get("policy_manifest_sha256"), "remote policy hash"),
        "driver_files_sha256": _hash(remote.get("driver_manifest_sha256"), "remote driver hash"),
        "layout_assets_sha256": {
            key: _hash(row.get("sha256") if isinstance(row, dict) else None, f"layout {key}")
            for key, row in layouts.items()
        },
    }
    manifest["candidate_provenance"]["remote_identity_sha256"] = sha256(remote_identity_path)
    manifest["manifest_status"] = "READY_FOR_STRICT_12X2"
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("template", type=Path)
    parser.add_argument("checkpoint_identity", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--remote-identity", type=Path)
    parser.add_argument("--require-evaluation-only-exception", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ManifestError(f"refusing to overwrite manifest: {args.output}")
    document = build_manifest(
        args.template, args.checkpoint_identity, campaign_id=args.campaign_id,
        checkpoint_root=args.checkpoint_root, checkpoint_step=args.checkpoint_step,
        asset_id=args.asset_id, remote_identity_path=args.remote_identity,
        evaluation_only_exception_required=args.require_evaluation_only_exception,
    )
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "status": document["manifest_status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
