#!/usr/bin/env python3
"""Fail-closed reducer for a strict 12-task by layouts-0/1 campaign."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any


BASE_TASKS = (
    "arrange_largest_number", "fold_clothes", "hang_mugs", "make_toast",
    "pack_objects_into_box", "pour_liquid_into_cup", "push_T",
    "sort_nesting_dolls_by_size", "stack_blocks", "stack_bowls",
    "store_laptop_and_headphones", "sweep_blocks",
)


class CampaignError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validator():
    path = Path(__file__).with_name("validate_pi05_12x10_episode.py")
    spec = importlib.util.spec_from_file_location("pi05_strict_episode", path)
    if spec is None or spec.loader is None:
        raise CampaignError("cannot load strict episode validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator_module = _validator()


def load_manifest(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "robodojo-pi05-12x2-eval-v1" or document.get("manifest_status") != "READY_FOR_STRICT_12X2":
        raise CampaignError("unexpected 12x2 manifest schema or status")
    tasks = document.get("tasks")
    if not isinstance(tasks, list) or [row.get("task_id") for row in tasks] != list(BASE_TASKS):
        raise CampaignError("manifest must contain the exact ordered 12 base tasks")
    if any(row.get("execution_horizon") not in {3, 5, 10} for row in tasks):
        raise CampaignError("manifest execution horizons drifted")
    if document.get("layout_ids") != [0, 1]:
        raise CampaignError("manifest layouts must be exactly [0, 1]")
    if document.get("hard_boundaries") != {
        "lane": "official_base_only", "random_evaluated": False, "training_allowed": False,
        "agent_allowed": False, "rl_allowed": False, "production_mutation_allowed": False,
    }:
        raise CampaignError("manifest hard boundaries drifted")
    if document.get("limits") != {"max_wallclock_seconds": 32400, "max_attempts_per_episode": 2, "min_free_bytes": 8589934592}:
        raise CampaignError("manifest cost limits drifted")
    identities = document.get("identities")
    required = {"identity_document_sha256", "params_tree_sha256", "norm_stats_sha256", "policy_files_sha256", "driver_files_sha256", "layout_assets_sha256"}
    if not isinstance(identities, dict) or set(identities) != required:
        raise CampaignError("manifest identities are incomplete")
    layout_hashes = identities["layout_assets_sha256"]
    expected = {f"{task}:{layout}" for task in BASE_TASKS for layout in (0, 1)}
    if not isinstance(layout_hashes, dict) or set(layout_hashes) != expected:
        raise CampaignError("manifest does not bind exactly 24 layout assets")
    return document


def _ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CampaignError("missing attempt ledger")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CampaignError(f"invalid attempt ledger line {line_number}") from exc
        if not isinstance(row, dict) or row.get("schema") != "robodojo-pi05-attempt-ledger-v1":
            raise CampaignError(f"invalid attempt ledger row {line_number}")
        rows.append(row)
    return rows


def _reject_extra_strict_episodes(root: Path) -> None:
    for strict in root.glob("*/layout_*/strict_episode.json"):
        task = strict.parents[1].name
        try:
            layout = int(strict.parent.name.removeprefix("layout_"))
        except ValueError as exc:
            raise CampaignError(f"malformed strict episode path: {strict}") from exc
        if task not in BASE_TASKS or layout not in {0, 1}:
            raise CampaignError(f"out-of-contract strict episode: {task}/{layout}")


def _promoted(root: Path, manifest_path: Path, ledger: list[dict[str, Any]], task: str, layout: int) -> dict[str, Any] | None:
    promoted = root / task / f"layout_{layout}" / "strict_episode.json"
    if not promoted.is_file():
        return None
    row = json.loads(promoted.read_text(encoding="utf-8"))
    attempt_text = row.get("attempt_dir")
    if not isinstance(attempt_text, str):
        raise CampaignError(f"strict episode attempt directory missing: {task}/{layout}")
    attempt = Path(attempt_text).resolve(strict=True)
    if attempt.parent != promoted.parent.resolve(strict=True) or not attempt.name.startswith("attempt_"):
        raise CampaignError(f"strict episode attempt directory escapes layout: {task}/{layout}")
    attempt_id = int(attempt.name.removeprefix("attempt_"))
    attempt_evidence = attempt / "strict_episode.json"
    if not attempt_evidence.is_file() or sha256(attempt_evidence) != sha256(promoted):
        raise CampaignError(f"promoted strict episode differs from attempt: {task}/{layout}")
    matches = [
        item for item in ledger
        if item.get("task") == task and item.get("layout_id") == layout and item.get("attempt") == attempt_id
        and item.get("strict_accepted") is True and item.get("attempt_dir") == str(attempt)
        and item.get("promoted_strict_episode_sha256") == sha256(promoted)
    ]
    if len(matches) != 1:
        raise CampaignError(f"strict episode ledger binding is not unique: {task}/{layout}")
    try:
        validator_module.validate_episode(attempt, manifest_path, task, layout)
    except Exception as exc:  # Validator errors are evidence failures at this boundary.
        raise CampaignError(f"strict episode revalidation failed: {task}/{layout}: {exc}") from exc
    if sha256(attempt_evidence) != sha256(promoted):
        raise CampaignError(f"strict episode changed during revalidation: {task}/{layout}")
    return row


def reduce_campaign(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    _reject_extra_strict_episodes(root)
    ledger = _ledger(root / "ledger.jsonl")
    identities = manifest["identities"]
    episodes = []
    for task_row in manifest["tasks"]:
        task = task_row["task_id"]
        for layout in (0, 1):
            promoted = _promoted(root, manifest_path, ledger, task, layout)
            if promoted is None:
                continue
            if (
                promoted.get("schema") != "robodojo-pi05-strict-episode-v1" or promoted.get("completed") is not True
                or promoted.get("task") != task or promoted.get("layout_id") != layout
                or promoted.get("execution_horizon") != task_row["execution_horizon"]
            ):
                raise CampaignError(f"strict episode identity/horizon mismatch: {task}/{layout}")
            for evidence_key, manifest_key in (
                ("params_tree_sha256", "params_tree_sha256"), ("norm_stats_sha256", "norm_stats_sha256"),
                ("policy_manifest_sha256", "policy_files_sha256"), ("driver_manifest_sha256", "driver_files_sha256"),
                ("identity_document_sha256", "identity_document_sha256"),
            ):
                if promoted.get(evidence_key) != identities[manifest_key]:
                    raise CampaignError(f"strict episode {evidence_key} mismatch: {task}/{layout}")
            if promoted.get("manifest_sha256") != sha256(manifest_path) or promoted.get("seed") != manifest["seed"]:
                raise CampaignError(f"strict episode manifest/seed mismatch: {task}/{layout}")
            if promoted.get("layout_asset_sha256") != identities["layout_assets_sha256"][f"{task}:{layout}"]:
                raise CampaignError(f"strict episode layout asset mismatch: {task}/{layout}")
            success, score = promoted.get("success"), promoted.get("score")
            if not isinstance(success, bool) or isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                raise CampaignError(f"strict episode success/score is invalid: {task}/{layout}")
            episodes.append({
                "task": task, "layout_id": layout, "success": success, "score": float(score),
                "execution_horizon": task_row["execution_horizon"], "accepted_sha256": sha256(root / task / f"layout_{layout}" / "strict_episode.json"),
            })
    order = [(row["task"], row["layout_id"]) for row in episodes]
    task_summaries = []
    for task in BASE_TASKS:
        rows = [row for row in episodes if row["task"] == task]
        task_summaries.append({"task": task, "episode_count": len(rows), "success_count": sum(row["success"] for row in rows), "mean_score": sum(row["score"] for row in rows) / 2})
    complete = len(episodes) == 24
    success_count = sum(row["success"] for row in episodes)
    score_sum = sum(row["score"] for row in episodes)
    return {
        "schema": "robodojo-pi05-12x2-eval-result-v1", "campaign_complete": len(episodes) == 24,
        "strict_episode_count": len(episodes), "manifest_sha256": sha256(manifest_path), "checkpoint": manifest["checkpoint"],
        "evaluation_identity": {"seed": manifest["seed"], "norm_stats_sha256": identities["norm_stats_sha256"], "policy_files_sha256": identities["policy_files_sha256"], "driver_files_sha256": identities["driver_files_sha256"], "layout_assets_sha256": identities["layout_assets_sha256"], "task_layout_order_sha256": hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()},
        "all_24": {"layout_ids": [0, 1], "expected_episode_count": 24, "episode_count": len(episodes), "complete": complete, "success_count": success_count, "success_rate": success_count / len(episodes) if episodes else None, "mean_score": score_sum / len(episodes) if episodes else None},
        "tasks": task_summaries, "episodes": episodes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_root", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    result = reduce_campaign(args.campaign_root, args.manifest)
    output = args.campaign_root / "campaign_summary.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["all_24"], indent=2, sort_keys=True))
    return 0 if result["campaign_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
