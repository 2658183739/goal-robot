#!/usr/bin/env python3
"""Compare two fixed-sample offline reports using official task identities."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA = "robodojo-official-sft-offline-by-task-v1"


def _load(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping) or value.get("schema") != "robodojo-pi05-fixed-sample-offline-v1":
        raise ValueError(f"offline report schema mismatch: {path}")
    return value


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def build_comparison(
    dataset_root: Path,
    repo_id: str,
    base_report: Mapping[str, Any],
    trained_report: Mapping[str, Any],
) -> dict[str, Any]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import pyarrow.parquet as parquet

    base_identity = base_report.get("sample_identity")
    trained_identity = trained_report.get("sample_identity")
    if base_identity != trained_identity or not isinstance(base_identity, list) or len(base_identity) != 24:
        raise ValueError("base and trained reports must share the exact fixed 24-sample identity")
    base_rows = base_report.get("rows")
    trained_rows = trained_report.get("rows")
    if not isinstance(base_rows, list) or not isinstance(trained_rows, list) or len(base_rows) != len(trained_rows):
        raise ValueError("offline report rows are missing or mismatched")

    dataset = LeRobotDataset(repo_id, root=dataset_root, video_backend="pyav")
    task_indices = np.asarray(dataset.hf_dataset["task_index"], dtype=np.int64)
    tasks_table = parquet.read_table(dataset_root / "meta/tasks.parquet").to_pydict()
    task_text_column = "task" if "task" in tasks_table else "__index_level_0__"
    if task_text_column not in tasks_table:
        raise ValueError("tasks.parquet is missing its task text column")
    task_map = {
        int(task_index): str(task)
        for task_index, task in zip(tasks_table["task_index"], tasks_table[task_text_column])
    }

    rows: list[dict[str, Any]] = []
    by_task: dict[tuple[int, str], list[dict[str, float]]] = defaultdict(list)
    for identity, base, trained in zip(base_identity, base_rows, trained_rows):
        dataset_index = int(identity["dataset_index"])
        if int(base["dataset_index"]) != dataset_index or int(trained["dataset_index"]) != dataset_index:
            raise ValueError("offline row order does not match sample identity")
        task_index = int(task_indices[dataset_index])
        task = task_map.get(task_index)
        if task is None:
            raise ValueError(f"task index {task_index} is absent from tasks.parquet")
        base_rmse = float(base["model_rmse"])
        trained_rmse = float(trained["model_rmse"])
        hold_rmse = float(trained["hold_rmse"])
        row = {
            "dataset_index": dataset_index,
            "episode": int(identity["episode"]),
            "frame": int(identity["frame"]),
            "task_index": task_index,
            "task": task,
            "base_rmse": base_rmse,
            "trained_rmse": trained_rmse,
            "hold_rmse": hold_rmse,
            "trained_minus_base_rmse": trained_rmse - base_rmse,
            "trained_minus_hold_rmse": trained_rmse - hold_rmse,
            "base_first_action_rmse": float(base["first_action_rmse"]),
            "trained_first_action_rmse": float(trained["first_action_rmse"]),
        }
        rows.append(row)
        by_task[(task_index, task)].append(row)

    tasks = []
    for (task_index, task), task_rows in sorted(by_task.items()):
        base_rmse = _mean([row["base_rmse"] for row in task_rows])
        trained_rmse = _mean([row["trained_rmse"] for row in task_rows])
        hold_rmse = _mean([row["hold_rmse"] for row in task_rows])
        tasks.append(
            {
                "task_index": task_index,
                "task": task,
                "samples": len(task_rows),
                "base_rmse_mean": base_rmse,
                "trained_rmse_mean": trained_rmse,
                "hold_rmse_mean": hold_rmse,
                "trained_minus_base_rmse": trained_rmse - base_rmse,
                "trained_minus_hold_rmse": trained_rmse - hold_rmse,
                "trained_better_than_base": trained_rmse < base_rmse,
                "trained_better_than_hold": trained_rmse < hold_rmse,
            }
        )

    base_summary = base_report["summary"]
    trained_summary = trained_report["summary"]
    return {
        "schema": SCHEMA,
        "dataset_root": str(dataset_root.resolve()),
        "repo_id": repo_id,
        "sample_identity_sha256": trained_summary["sample_identity_sha256"],
        "samples": len(rows),
        "tasks": tasks,
        "task_count": len(tasks),
        "overall": {
            "base_rmse_mean": base_summary["model_rmse_mean"],
            "trained_rmse_mean": trained_summary["model_rmse_mean"],
            "hold_rmse_mean": trained_summary["hold_rmse_mean"],
            "trained_minus_base_rmse": trained_summary["model_rmse_mean"] - base_summary["model_rmse_mean"],
            "trained_minus_hold_rmse": trained_summary["model_rmse_mean"] - trained_summary["hold_rmse_mean"],
            "trained_better_than_base": trained_summary["model_rmse_mean"] < base_summary["model_rmse_mean"],
            "trained_better_than_hold": trained_summary["model_rmse_mean"] < trained_summary["hold_rmse_mean"],
        },
        "rows": rows,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--trained-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    document = build_comparison(
        args.dataset_root,
        args.repo_id,
        _load(args.base_report),
        _load(args.trained_report),
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"overall": document["overall"], "tasks": document["tasks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
