#!/usr/bin/env python3
"""Validate one immutable Pi0.5 task/layout episode, including actual action delivery."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


class EpisodeError(RuntimeError):
    pass


TRACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_lines(path: Path) -> list[dict]:
    if not path.is_file():
        raise EpisodeError(f"missing {path.name}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EpisodeError(f"invalid {path.name}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise EpisodeError(f"non-object {path.name}:{line_number}")
        rows.append(row)
    if not rows:
        raise EpisodeError(f"empty {path.name}")
    return rows


def validate_episode(run: Path, manifest_path: Path, task: str, layout_id: int) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_rows = [row for row in manifest["tasks"] if row["task_id"] == task]
    if len(task_rows) != 1 or layout_id not in manifest["layout_ids"]:
        raise EpisodeError("task/layout is outside manifest")
    horizon = task_rows[0]["execution_horizon"]

    if (run / "driver.exit").read_text(encoding="utf-8").strip() != "0":
        raise EpisodeError("driver exit is nonzero")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    summary_rows = summary.get("results")
    if not isinstance(summary_rows, list) or len(summary_rows) != 1:
        raise EpisodeError("summary must contain exactly one row")
    summary_row = summary_rows[0]
    if summary_row.get("task") != task or summary_row.get("status") != "PASS" or str(summary_row.get("exit_code")) != "0":
        raise EpisodeError("summary process identity/status mismatch")
    trace_identity = None
    if manifest.get("trace_identity_required") is True:
        run_id = summary.get("run_id")
        if not isinstance(run_id, str) or not TRACE_ID_PATTERN.fullmatch(run_id):
            raise EpisodeError("summary run identity is missing or invalid")
        trace_identity = {"run_id": run_id, "task_id": task, "layout_id": layout_id}

    result_path = run / "official_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    source_result = Path(summary_row.get("result_path", ""))
    if not source_result.is_file() or sha256(source_result) != sha256(result_path):
        raise EpisodeError("summary result path does not match recovered official result")
    details = result.get("details")
    if not isinstance(details, dict) or len(details) != 1:
        raise EpisodeError("official result must contain exactly one detail")
    detail = next(iter(details.values()))
    if not isinstance(detail, dict) or detail.get("layout_id") != layout_id:
        raise EpisodeError("embedded layout identity mismatch")
    success, score = detail.get("success"), detail.get("score")
    if not isinstance(success, bool):
        raise EpisodeError("official success is not boolean")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
        raise EpisodeError("official score is outside [0,1]")
    if result.get("eval_time") != 1:
        raise EpisodeError("official eval_time must be exactly one")
    if result.get("success_rate") != float(success):
        raise EpisodeError("official success_rate disagrees with detail")
    top_score = result.get("score")
    if (
        isinstance(top_score, bool)
        or not isinstance(top_score, (int, float))
        or not math.isfinite(float(top_score))
        or not math.isclose(float(top_score), float(score) * 100.0, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise EpisodeError("official top-level score disagrees with detail")

    sync = json.loads((run / "usd_sync_evidence.json").read_text(encoding="utf-8"))
    if sync.get("schema") != "robodojo-memory-state-usd-sync-v1" or sync.get("setting") != "/physics/updateToUsd":
        raise EpisodeError("USD-sync identity mismatch")
    if not isinstance(sync.get("before"), bool) or sync.get("after") is not True or sync.get("use_fabric") is not False:
        raise EpisodeError("USD-sync was not proven active")

    model_rows = json_lines(run / "action_trace.jsonl")
    execution_rows = json_lines(run / "execution_trace.jsonl")
    by_chunk: dict[int, list[dict]] = {}
    for row in execution_rows:
        if trace_identity is not None and any(row.get(key) != value for key, value in trace_identity.items()):
            raise EpisodeError("execution trace episode identity mismatch")
        chunk = row.get("chunk_index")
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 0:
            raise EpisodeError("invalid execution chunk index")
        by_chunk.setdefault(chunk, []).append(row)
    if sorted(by_chunk) != list(range(len(model_rows))):
        raise EpisodeError("model/execution chunk indices do not match")
    for chunk, model_row in enumerate(model_rows):
        if trace_identity is not None and any(model_row.get(key) != value for key, value in trace_identity.items()):
            raise EpisodeError(f"model trace episode identity mismatch at chunk {chunk}")
        if model_row.get("trace_index") != chunk or model_row.get("env_idx") != 0:
            raise EpisodeError(f"model trace identity mismatch at chunk {chunk}")
        expected = model_row.get("executed_actions")
        if model_row.get("configured_execution_horizon") != horizon or model_row.get("executed_action_count") != horizon:
            raise EpisodeError(f"model prefix horizon mismatch at chunk {chunk}")
        if model_row.get("safety_passed") is not True or not isinstance(expected, list) or len(expected) != horizon:
            raise EpisodeError(f"model prefix safety/completeness mismatch at chunk {chunk}")
        actual_rows = sorted(by_chunk[chunk], key=lambda row: row.get("action_index", -1))
        if not 1 <= len(actual_rows) <= horizon:
            raise EpisodeError(f"actual prefix length mismatch at chunk {chunk}")
        if chunk + 1 < len(model_rows) and len(actual_rows) != horizon:
            raise EpisodeError(f"non-final chunk was only partially executed: {chunk}")
        if [row.get("action_index") for row in actual_rows] != list(range(len(actual_rows))):
            raise EpisodeError(f"actual action indices mismatch at chunk {chunk}")
        if any(row.get("env_idx") != 0 for row in actual_rows):
            raise EpisodeError(f"execution environment identity mismatch at chunk {chunk}")
        actual = np.asarray([row.get("action") for row in actual_rows], dtype=np.float32)
        planned = np.asarray(expected[: len(actual_rows)], dtype=np.float32)
        if actual.shape != (len(actual_rows), 14) or planned.shape != actual.shape or not np.isfinite(actual).all():
            raise EpisodeError(f"invalid actual/planned action shape at chunk {chunk}")
        if not np.array_equal(actual, planned):
            raise EpisodeError(f"actual actions differ from model prefix at chunk {chunk}")

    identities = manifest.get("identities", {})
    required = (
        "identity_document_sha256", "params_tree_sha256", "norm_stats_sha256",
        "policy_files_sha256", "driver_files_sha256", "layout_assets_sha256",
    )
    if any(not identities.get(key) for key in required):
        raise EpisodeError("manifest identity hashes are incomplete")
    policy_hash = sha256(run / "policy.sha256")
    if policy_hash != identities["policy_files_sha256"]:
        raise EpisodeError("policy identity hash mismatch")
    driver_hash = sha256(run / "driver.sha256")
    if driver_hash != identities["driver_files_sha256"]:
        raise EpisodeError("driver identity hash mismatch")
    layout_key = f"{task}:{layout_id}"
    if layout_key not in identities["layout_assets_sha256"]:
        raise EpisodeError("layout identity is absent from manifest")
    checkpoint = Path(manifest["checkpoint"]["root"]) / str(manifest["checkpoint"]["step"])
    norm = checkpoint / "assets" / manifest["checkpoint"]["asset_id"] / "norm_stats.json"
    if sha256(norm) != identities["norm_stats_sha256"]:
        raise EpisodeError("normalization identity hash mismatch")
    layout = Path("/root/gpufree-data/work/robodojo_l40/code/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0") / f"{task}_{layout_id}.json"
    if sha256(layout) != identities["layout_assets_sha256"][layout_key]:
        raise EpisodeError("layout asset hash mismatch")

    evidence = {
        "schema": "robodojo-pi05-strict-episode-v1",
        "completed": True,
        "task": task,
        "layout_id": layout_id,
        "trace_identity": trace_identity,
        "seed": manifest["seed"],
        "attempt_dir": str(run.resolve(strict=True)),
        "execution_horizon": horizon,
        "success": success,
        "score": float(score),
        "model_chunk_count": len(model_rows),
        "executed_action_count": len(execution_rows),
        "manifest_sha256": sha256(manifest_path),
        "summary_sha256": sha256(run / "summary.json"),
        "official_result_sha256": sha256(result_path),
        "action_trace_sha256": sha256(run / "action_trace.jsonl"),
        "execution_trace_sha256": sha256(run / "execution_trace.jsonl"),
        "usd_sync_evidence_sha256": sha256(run / "usd_sync_evidence.json"),
        "params_tree_sha256": identities["params_tree_sha256"],
        "norm_stats_sha256": identities["norm_stats_sha256"],
        "policy_manifest_sha256": policy_hash,
        "driver_manifest_sha256": driver_hash,
        "identity_document_sha256": identities["identity_document_sha256"],
        "layout_asset_sha256": identities["layout_assets_sha256"][layout_key],
    }
    (run / "strict_episode.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--layout-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(validate_episode(args.run_dir, args.manifest, args.task, args.layout_id), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
