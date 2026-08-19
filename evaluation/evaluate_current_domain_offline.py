#!/usr/bin/env python3
"""Evaluate a Pi0.5 checkpoint against fixed current-domain samples."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ARM_DIMENSIONS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
DEFAULT_ROW0_ACTION_RMSE_MAX = 0.05
DEFAULT_ROW0_DELTA_L2_MAX = 0.1668
DEFAULT_ARM_SUPPORT_FRACTION_MIN = 0.99
DEFAULT_JOINT_LIMIT_ABS = 3.13


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="RoboDojo_current_stack_bowls_v1")
    parser.add_argument("--asset-id", default="stack_bowls_current_v1")
    parser.add_argument(
        "--norm-stats-dir",
        type=Path,
        default=None,
        help="Override the checkpoint assets directory; used for a bare base checkpoint.",
    )
    parser.add_argument("--train-config", required=True)
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Logical training step label recorded in the report (for example 0, 50, 200, or 500).",
    )
    parser.add_argument("--frames-per-episode", type=int, default=4)
    parser.add_argument(
        "--sample-indices",
        default=None,
        help="Comma-separated global dataset indices. Index 0 is mandatory for the row-0 safety gate.",
    )
    parser.add_argument(
        "--source-sample-indices",
        default=None,
        help=(
            "Comma-separated values from the dataset's source index column. This is only for an "
            "explicit episode subset and preserves original source identities after LeRobot reindexes rows."
        ),
    )
    parser.add_argument(
        "--episode-indices",
        default=None,
        help="Comma-separated episode indices to load from a deliberately partial local LeRobot dataset.",
    )
    parser.add_argument("--joint-limit-abs", type=float, default=DEFAULT_JOINT_LIMIT_ABS)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _array(value) -> np.ndarray:
    method = getattr(value, "numpy", None)
    if callable(method):
        value = method()
    return np.asarray(value)


def _mean(rows: list[dict], key: str) -> float:
    return math.fsum(float(row[key]) for row in rows) / len(rows)


def _mean_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows]
    if any(value is None for value in values):
        return None
    return math.fsum(float(value) for value in values) / len(values)


def parse_sample_indices(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        indices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("sample indices must be comma-separated non-negative integers") from exc
    if not indices or any(index < 0 for index in indices):
        raise ValueError("sample indices must be comma-separated non-negative integers")
    if len(set(indices)) != len(indices):
        raise ValueError("sample indices must be unique")
    if 0 not in indices:
        raise ValueError("sample indices must include dataset index 0 for the row-0 gate")
    return indices


def parse_nonnegative_indices(value: str | None, *, label: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        indices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be comma-separated non-negative integers") from exc
    if not indices or any(index < 0 for index in indices):
        raise ValueError(f"{label} must be comma-separated non-negative integers")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{label} must be unique")
    return indices


def map_source_indices_to_positions(
    source_index_column: np.ndarray,
    requested_source_indices: tuple[int, ...],
) -> tuple[int, ...]:
    source_index_column = np.asarray(source_index_column)
    if source_index_column.ndim != 1 or len(source_index_column) == 0:
        raise ValueError("dataset source index must be a non-empty vector")
    source_values = [int(value) for value in source_index_column.tolist()]
    if len(source_values) != len(set(source_values)):
        raise ValueError("dataset source index must be unique")
    position_by_source = {value: position for position, value in enumerate(source_values)}
    missing = [index for index in requested_source_indices if index not in position_by_source]
    if missing:
        raise ValueError(f"requested source sample indices are missing from the episode subset: {missing}")
    return tuple(position_by_source[index] for index in requested_source_indices)


def select_sample_indices(
    episode_column: np.ndarray,
    frames_per_episode: int,
    explicit_indices: tuple[int, ...] | None,
) -> tuple[int, ...]:
    episode_column = np.asarray(episode_column)
    if episode_column.ndim != 1 or len(episode_column) == 0:
        raise ValueError("dataset episode_index must be a non-empty vector")
    if explicit_indices is not None:
        if any(index >= len(episode_column) for index in explicit_indices):
            raise ValueError("sample index is outside the dataset")
        return explicit_indices
    if frames_per_episode <= 0:
        raise ValueError("frames-per-episode must be positive")
    selected: list[int] = []
    for episode in sorted({int(value) for value in episode_column.tolist()}):
        available = np.flatnonzero(episode_column == episode)
        offsets = np.linspace(0, len(available) - 1, num=min(frames_per_episode, len(available)), dtype=int)
        selected.extend(int(available[offset]) for offset in offsets)
    if 0 not in selected:
        selected.insert(0, 0)
    return tuple(dict.fromkeys(selected))


def source_delta_support(states: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if states.shape != actions.shape or states.ndim != 2 or states.shape[1] != 14:
        raise ValueError(f"source state/action must have identical [N, 14] shapes; got {states.shape} and {actions.shape}")
    if len(states) == 0 or not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("source state/action must be non-empty and finite")
    deltas = actions - states
    minimum = deltas.min(axis=0)
    maximum = deltas.max(axis=0)
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(states).view(np.uint8))
    digest.update(np.ascontiguousarray(actions).view(np.uint8))
    return {
        "frames": len(states),
        "arm_dimensions": list(ARM_DIMENSIONS),
        "delta_min": minimum.tolist(),
        "delta_max": maximum.tolist(),
        "source_state_action_sha256": digest.hexdigest(),
    }


def action_metrics(
    *,
    state: np.ndarray,
    target: np.ndarray,
    predicted: np.ndarray,
    support: Mapping[str, Any],
    joint_limit_abs: float,
) -> dict[str, Any]:
    state = np.asarray(state, dtype=np.float32)[:14]
    target = np.asarray(target, dtype=np.float32)
    predicted = np.asarray(predicted, dtype=np.float32)
    if target.shape != predicted.shape or target.ndim != 2 or target.shape[1] != 14 or len(target) == 0:
        raise ValueError(f"target and prediction must have identical non-empty [H, 14] shapes; got {target.shape} and {predicted.shape}")
    if state.shape != (14,):
        raise ValueError(f"state must be 14-D; got {state.shape}")
    if not math.isfinite(joint_limit_abs) or joint_limit_abs <= 0:
        raise ValueError("joint-limit-abs must be finite and positive")

    finite = bool(np.isfinite(state).all() and np.isfinite(target).all() and np.isfinite(predicted).all())
    arm = np.asarray(ARM_DIMENSIONS, dtype=int)
    saturation_count = int(np.count_nonzero(np.abs(predicted[:, arm]) >= joint_limit_abs)) if finite else -1
    if not finite:
        return {
            "predicted_all_finite": False,
            "joint_limit_saturation_count": saturation_count,
            "model_rmse": None,
            "model_mae": None,
            "hold_rmse": None,
            "first_action_l2": None,
            "first_action_rmse": None,
            "first_delta_l2": None,
            "arm_delta_support_count": 0,
            "arm_delta_support_total": len(ARM_DIMENSIONS),
            "arm_delta_support_fraction": 0.0,
        }

    hold = np.broadcast_to(state, target.shape)
    first_delta = predicted[0] - state
    minimum = np.asarray(support["delta_min"], dtype=np.float32)
    maximum = np.asarray(support["delta_max"], dtype=np.float32)
    if minimum.shape != (14,) or maximum.shape != (14,) or np.any(minimum > maximum):
        raise ValueError("source support must contain valid 14-D delta_min/delta_max")
    in_support = (first_delta[arm] >= minimum[arm]) & (first_delta[arm] <= maximum[arm])
    support_count = int(in_support.sum())
    return {
        "predicted_all_finite": True,
        "joint_limit_saturation_count": saturation_count,
        "model_rmse": float(np.sqrt(np.mean((predicted - target) ** 2))),
        "model_mae": float(np.mean(np.abs(predicted - target))),
        "hold_rmse": float(np.sqrt(np.mean((hold - target) ** 2))),
        "first_action_l2": float(np.linalg.norm(predicted[0] - target[0])),
        "first_action_rmse": float(np.sqrt(np.mean((predicted[0] - target[0]) ** 2))),
        "first_delta_l2": float(np.linalg.norm(first_delta)),
        "arm_delta_support_count": support_count,
        "arm_delta_support_total": len(ARM_DIMENSIONS),
        "arm_delta_support_fraction": support_count / len(ARM_DIMENSIONS),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_identity(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"identity path does not exist: {path}")
    files = [path] if path.is_file() else sorted(child for child in path.rglob("*") if child.is_file())
    if not files:
        raise ValueError(f"identity path contains no files: {path}")
    digest = hashlib.sha256()
    total = 0
    for child in files:
        relative = child.name if path.is_file() else child.relative_to(path).as_posix()
        size = child.stat().st_size
        digest.update(f"{relative}\0{size}\0{_file_sha256(child)}\n".encode("utf-8"))
        total += size
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "file_count": len(files), "size_bytes": total}


def _update_value_digest(digest: Any, value: Any) -> None:
    if dataclasses.is_dataclass(value):
        _update_value_digest(digest, dataclasses.asdict(value))
    elif isinstance(value, Mapping):
        for key in sorted(value):
            digest.update(f"key:{key}\0".encode("utf-8"))
            _update_value_digest(digest, value[key])
    elif isinstance(value, (tuple, list)):
        digest.update(f"sequence:{len(value)}\0".encode("ascii"))
        for item in value:
            _update_value_digest(digest, item)
    else:
        array = np.asarray(value)
        digest.update(f"array:{array.dtype}:{array.shape}\0".encode("ascii"))
        digest.update(np.ascontiguousarray(array).view(np.uint8))


def value_digest(value: Any) -> str:
    digest = hashlib.sha256()
    _update_value_digest(digest, value)
    return digest.hexdigest()


def local_safety_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "row0_action_rmse": isinstance(summary.get("row0_action_rmse"), (int, float))
        and math.isfinite(float(summary["row0_action_rmse"]))
        and float(summary["row0_action_rmse"]) <= DEFAULT_ROW0_ACTION_RMSE_MAX,
        "row0_delta_l2": isinstance(summary.get("row0_delta_l2"), (int, float))
        and math.isfinite(float(summary["row0_delta_l2"]))
        and float(summary["row0_delta_l2"]) <= DEFAULT_ROW0_DELTA_L2_MAX,
        "arm_delta_support": isinstance(summary.get("arm_delta_support_fraction"), (int, float))
        and math.isfinite(float(summary["arm_delta_support_fraction"]))
        and float(summary["arm_delta_support_fraction"]) >= DEFAULT_ARM_SUPPORT_FRACTION_MIN,
        "finite_predictions": summary.get("predicted_all_finite") is True,
        "no_joint_limit_saturation": summary.get("joint_limit_saturation_count") == 0,
        "checkpoint_hash_stable": summary.get("checkpoint_tree_hash_stable") is True,
        "norm_hash_stable": summary.get("norm_tree_hash_stable") is True,
        "norm_double_load_exact": summary.get("norm_double_load_exact") is True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "row0_action_rmse_max": DEFAULT_ROW0_ACTION_RMSE_MAX,
            "row0_delta_l2_max": DEFAULT_ROW0_DELTA_L2_MAX,
            "arm_delta_support_fraction_min": DEFAULT_ARM_SUPPORT_FRACTION_MIN,
        },
    }


def resolve_train_config(training_config, name: str):
    """Resolve the registered action-LoRA config or the strict all-LoRA variant."""
    if name != "pi05_base_aloha_all_lora_curriculum_sim_arx-x5":
        return training_config.get_config(name)
    import dataclasses

    base_name = "pi05_base_aloha_lora_curriculum_sim_arx-x5"
    base = training_config.get_config(base_name)
    return dataclasses.replace(
        base,
        name=name,
        model=dataclasses.replace(
            base.model,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training import config as training_config

    config = resolve_train_config(training_config, args.train_config)
    norm_path = args.norm_stats_dir or (args.checkpoint / "assets" / args.asset_id)
    checkpoint_before = tree_identity(args.checkpoint)
    norm_before = tree_identity(norm_path)
    norm_stats = normalize.load(norm_path)
    norm_stats_reload = normalize.load(norm_path)
    norm_digest = value_digest(norm_stats)
    norm_reload_digest = value_digest(norm_stats_reload)
    if not {"state", "actions"}.issubset(norm_stats):
        raise ValueError(f"Checkpoint is missing current-domain norm stats: {norm_path}")
    episode_indices = parse_nonnegative_indices(args.episode_indices, label="episode indices")
    source_sample_indices = parse_nonnegative_indices(
        args.source_sample_indices,
        label="source sample indices",
    )
    if source_sample_indices is not None and episode_indices is None:
        raise ValueError("source sample indices require an explicit episode subset")
    if source_sample_indices is not None and args.sample_indices is not None:
        raise ValueError("sample indices and source sample indices are mutually exclusive")
    dataset = LeRobotDataset(
        args.repo_id,
        root=args.dataset_root,
        episodes=list(episode_indices) if episode_indices is not None else None,
        delta_timestamps={"action": [step / 25 for step in range(config.model.action_horizon)]},
        video_backend="pyav",
    )
    policy = policy_config.create_trained_policy(config, str(args.checkpoint), norm_stats=norm_stats)
    episode_column = _array(dataset.hf_dataset["episode_index"])
    source_states = _array(dataset.hf_dataset["observation.state"])
    source_actions = _array(dataset.hf_dataset["action"])
    support = source_delta_support(source_states, source_actions)
    source_index_column = _array(dataset.hf_dataset["index"])
    if source_sample_indices is not None:
        selected = map_source_indices_to_positions(source_index_column, source_sample_indices)
    else:
        selected = select_sample_indices(
            episode_column,
            args.frames_per_episode,
            parse_sample_indices(args.sample_indices),
        )
    rows: list[dict] = []
    for dataset_position in selected:
        item = dataset[dataset_position]
        dataset_index = int(source_index_column[dataset_position]) if source_sample_indices is not None else dataset_position
        state = _array(item["observation.state"]).astype(np.float32)
        target = _array(item["action"]).astype(np.float32)[..., :14]
        valid = ~_array(item["action_is_pad"]).astype(bool)
        target = target[valid]
        observation = {
            "state": state,
            "images": {camera: _array(item[f"observation.images.{camera}"]) for camera in CAMERAS},
            "prompt": item["task"],
        }
        predicted = np.asarray(policy.infer(observation)["actions"], dtype=np.float32)[..., :14][valid]
        metrics = action_metrics(
            state=state,
            target=target,
            predicted=predicted,
            support=support,
            joint_limit_abs=args.joint_limit_abs,
        )
        rows.append(
            {
                "dataset_index": dataset_index,
                "episode": int(episode_column[dataset_position]),
                "frame": int(_array(item["frame_index"])),
                "valid_actions": int(valid.sum()),
                **metrics,
            }
        )
    checkpoint_after = tree_identity(args.checkpoint)
    norm_after = tree_identity(norm_path)
    sample_identity = [
        {"dataset_index": row["dataset_index"], "episode": row["episode"], "frame": row["frame"]}
        for row in rows
    ]
    sample_identity_sha256 = hashlib.sha256(
        json.dumps(sample_identity, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    row0 = next((row for row in rows if row["dataset_index"] == 0), None)
    support_count = sum(int(row["arm_delta_support_count"]) for row in rows)
    support_total = sum(int(row["arm_delta_support_total"]) for row in rows)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": args.checkpoint_step,
        "dataset_root": str(args.dataset_root),
        "episode_subset": list(episode_indices) if episode_indices is not None else None,
        "source_sample_indices": list(source_sample_indices) if source_sample_indices is not None else None,
        "source_sample_mode": source_sample_indices is not None,
        "asset_id": args.asset_id,
        "norm_stats_dir": str(norm_path),
        "train_config": args.train_config,
        "samples": len(rows),
        "sample_identity_sha256": sample_identity_sha256,
        "source_state_action_sha256": support["source_state_action_sha256"],
        "model_rmse_mean": _mean_or_none(rows, "model_rmse"),
        "model_mae_mean": _mean_or_none(rows, "model_mae"),
        "hold_rmse_mean": _mean_or_none(rows, "hold_rmse"),
        "first_action_l2_mean": _mean_or_none(rows, "first_action_l2"),
        "row0_action_rmse": row0["first_action_rmse"] if row0 is not None else None,
        "row0_delta_l2": row0["first_delta_l2"] if row0 is not None else None,
        "row0_safety_applicable": row0 is not None,
        "arm_delta_support_count": support_count,
        "arm_delta_support_total": support_total,
        "arm_delta_support_fraction": support_count / support_total,
        "predicted_all_finite": all(row["predicted_all_finite"] for row in rows),
        "joint_limit_saturation_count": sum(max(0, int(row["joint_limit_saturation_count"])) for row in rows),
        "joint_limit_abs": args.joint_limit_abs,
        "checkpoint_tree_sha256": checkpoint_after["sha256"],
        "norm_tree_sha256": norm_after["sha256"],
        "checkpoint_tree_hash_stable": checkpoint_before["sha256"] == checkpoint_after["sha256"],
        "norm_tree_hash_stable": norm_before["sha256"] == norm_after["sha256"],
        "norm_stats_sha256": norm_digest,
        "norm_double_load_exact": norm_digest == norm_reload_digest,
    }
    if summary["model_rmse_mean"] is not None and summary["hold_rmse_mean"]:
        summary["model_vs_hold_rmse_ratio"] = summary["model_rmse_mean"] / summary["hold_rmse_mean"]
    else:
        summary["model_vs_hold_rmse_ratio"] = None
    safety_gate = local_safety_gate(summary)
    report = {
        "schema": "robodojo-pi05-fixed-sample-offline-v1",
        "summary": summary,
        "sample_identity": sample_identity,
        "source_support": support,
        "artifact_identity": {
            "checkpoint_before": checkpoint_before,
            "checkpoint_after": checkpoint_after,
            "norm_before": norm_before,
            "norm_after": norm_after,
            "norm_stats_sha256": norm_digest,
            "norm_stats_reload_sha256": norm_reload_digest,
        },
        "local_safety_gate": safety_gate,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if safety_gate["passed"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
