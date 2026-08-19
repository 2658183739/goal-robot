#!/usr/bin/env python3
"""Run OpenPI training with a deterministic task-level two-source sampler.

The wrapper keeps the upstream OpenPI tree unchanged.  It replaces only the
data-loader factory for this process, selecting the official task episodes and
optionally reserving an exact per-batch quota for one qualified current-domain
dataset.  ``--audit-only`` proves the dataset and sampler contract without
decoding video or initializing a model.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


SCHEMA = "robodojo-pi05-weighted-multisource-audit-v1"
FORBIDDEN_PATH_TOKENS = ("/mnt/f", "f:\\", ".production")


class WeightedLoaderError(RuntimeError):
    pass


class SourceQuotaSampler:
    """Yield deterministic replacement samples with an exact batch quota."""

    def __init__(
        self,
        *,
        official_size: int,
        current_size: int,
        batch_size: int,
        current_per_batch: int,
        num_samples: int,
        seed: int,
        current_batch_period: int = 1,
    ) -> None:
        if official_size <= 0 or current_size < 0:
            raise WeightedLoaderError("source sizes must be positive/non-negative")
        if batch_size <= 0 or not 0 <= current_per_batch < batch_size:
            raise WeightedLoaderError("current_per_batch must be in [0, batch_size)")
        if current_per_batch and current_size == 0:
            raise WeightedLoaderError("a current-domain quota requires a current dataset")
        if current_batch_period <= 0:
            raise WeightedLoaderError("current_batch_period must be positive")
        if num_samples <= 0 or num_samples % batch_size:
            raise WeightedLoaderError("num_samples must be a positive multiple of batch_size")
        self.official_size = official_size
        self.current_size = current_size
        self.batch_size = batch_size
        self.current_per_batch = current_per_batch
        self.current_batch_period = current_batch_period
        self.num_samples = num_samples
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        for batch_index in range(self.num_samples // self.batch_size):
            current_per_batch = (
                self.current_per_batch if batch_index % self.current_batch_period == 0 else 0
            )
            official_per_batch = self.batch_size - current_per_batch
            batch = rng.integers(0, self.official_size, size=official_per_batch).tolist()
            if current_per_batch:
                current = rng.integers(0, self.current_size, size=current_per_batch)
                batch.extend((self.official_size + current).tolist())
            rng.shuffle(batch)
            yield from (int(index) for index in batch)


def _safe_path(value: str, label: str) -> Path:
    path = Path(value).resolve()
    rendered = str(path).replace("\\", "/").lower()
    if any(token in rendered for token in FORBIDDEN_PATH_TOKENS):
        raise WeightedLoaderError(f"{label} violates path policy: {path}")
    if path.is_symlink() or not path.is_dir():
        raise WeightedLoaderError(f"{label} must be an existing non-symlink directory: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_file_hash(path: Path, expected: str, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise WeightedLoaderError(f"{label} is missing or symlinked: {path}")
    actual = _sha256(path)
    if actual != expected:
        raise WeightedLoaderError(f"{label} SHA-256 drifted: {actual} != {expected}")
    return {"path": str(path), "sha256": actual, "size_bytes": path.stat().st_size}


def _tree_identity(root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    size_bytes = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise WeightedLoaderError(f"dataset tree contains a symlink: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest.update(f"{relative}\0{size}\0{_sha256(path)}\n".encode("utf-8"))
        count += 1
        size_bytes += size
    if count == 0:
        raise WeightedLoaderError(f"dataset tree is empty: {root}")
    return {"path": str(root), "sha256": digest.hexdigest(), "file_count": count, "size_bytes": size_bytes}


def _task_values(dataset: Any) -> set[int]:
    while not hasattr(dataset, "hf_dataset") and hasattr(dataset, "_dataset"):
        dataset = dataset._dataset
    if not hasattr(dataset, "hf_dataset"):
        raise WeightedLoaderError("dataset wrapper does not expose a LeRobot hf_dataset")
    values = dataset.hf_dataset.unique("task_index")
    return {int(value) for value in values}


def _episode_values(dataset: Any) -> set[int]:
    while not hasattr(dataset, "hf_dataset") and hasattr(dataset, "_dataset"):
        dataset = dataset._dataset
    if not hasattr(dataset, "hf_dataset"):
        raise WeightedLoaderError("dataset wrapper does not expose a LeRobot hf_dataset")
    values = dataset.hf_dataset.unique("episode_index")
    return {int(value) for value in values}


def _sampler_audit(sampler: SourceQuotaSampler, official_size: int) -> dict[str, Any]:
    indices = list(iter(sampler))
    official = sum(index < official_size for index in indices)
    current = len(indices) - official
    digest = hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()
    return {
        "samples": len(indices),
        "batches": len(indices) // sampler.batch_size,
        "official_samples": official,
        "current_domain_samples": current,
        "current_domain_fraction": current / len(indices),
        "index_sequence_sha256": digest,
        "minimum_index": min(indices),
        "maximum_index": max(indices),
    }


@dataclasses.dataclass(frozen=True)
class RuntimeArguments:
    official_repo_id: str
    official_root: Path
    official_episodes: tuple[int, ...]
    official_task_index: int
    official_task_count: int
    official_frames: int
    official_info_sha256: str
    current_repo_id: str | None
    current_root: Path | None
    current_frames: int
    current_episodes: tuple[int, ...]
    current_tree_sha256: str | None
    batch_size: int
    current_per_batch: int
    current_batch_period: int
    sampler_samples: int
    seed: int
    audit_output: Path


def _load_sources(args: RuntimeArguments, action_horizon: int, video_backend: str):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from openpi import transforms
    from openpi.training import data_loader

    official_meta = LeRobotDatasetMetadata(args.official_repo_id, root=args.official_root)
    official = LeRobotDataset(
        args.official_repo_id,
        root=args.official_root,
        episodes=list(args.official_episodes),
        delta_timestamps={"action": [step / official_meta.fps for step in range(action_horizon)]},
        video_backend=video_backend,
    )
    if len(official) != args.official_frames:
        raise WeightedLoaderError(f"official task frame count drifted: {len(official)} != {args.official_frames}")
    official_tasks = _task_values(official)
    if args.official_task_index >= 0 and official_tasks != {args.official_task_index}:
        raise WeightedLoaderError("official episode selection is not the requested task")
    if args.official_task_index < 0 and len(official_tasks) != args.official_task_count:
        raise WeightedLoaderError("official all-task selection cardinality drifted")
    if _episode_values(official) != set(args.official_episodes):
        raise WeightedLoaderError("official episode selection identity drifted")
    official = data_loader.TransformedDataset(official, [transforms.PromptFromLeRobotTask(official_meta.tasks)])

    current = None
    current_meta = None
    if args.current_per_batch:
        if args.current_root is None or args.current_repo_id is None:
            raise WeightedLoaderError("mixed sampling requires current repo/root")
        current_meta = LeRobotDatasetMetadata(args.current_repo_id, root=args.current_root)
        current = LeRobotDataset(
            args.current_repo_id,
            root=args.current_root,
            episodes=list(args.current_episodes),
            delta_timestamps={"action": [step / current_meta.fps for step in range(action_horizon)]},
            video_backend=video_backend,
        )
        if (
            len(current) != args.current_frames
            or _task_values(current) != {0}
            or _episode_values(current) != set(args.current_episodes)
        ):
            raise WeightedLoaderError("current-domain episode selection identity drifted")
        current = data_loader.TransformedDataset(current, [transforms.PromptFromLeRobotTask(current_meta.tasks)])
    return official, current


def _build_runtime_loader(config: Any, args: RuntimeArguments, **kwargs: Any):
    import jax
    import torch
    from openpi.training import data_loader

    data_config = config.data.create(config.assets_dirs, config.model)
    official, current = _load_sources(args, config.model.action_horizon, data_config.video_backend)
    official = data_loader.transform_dataset(official, data_config, skip_norm_stats=kwargs.get("skip_norm_stats", False))
    sources = [official]
    current_size = 0
    if current is not None:
        current = data_loader.transform_dataset(current, data_config, skip_norm_stats=kwargs.get("skip_norm_stats", False))
        sources.append(current)
        current_size = len(current)
    dataset = torch.utils.data.ConcatDataset(sources)
    local_batch_size = args.batch_size // jax.process_count()
    if local_batch_size != args.batch_size:
        raise WeightedLoaderError("multi-process weighted sampling is not supported")
    sampler = SourceQuotaSampler(
        official_size=len(official),
        current_size=current_size,
        batch_size=args.batch_size,
        current_per_batch=args.current_per_batch,
        current_batch_period=args.current_batch_period,
        num_samples=args.sampler_samples,
        seed=args.seed,
    )
    loader = data_loader.TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=kwargs.get("sharding"),
        sampler=sampler,
        num_batches=kwargs.get("num_batches"),
        num_workers=config.num_workers,
        seed=args.seed,
        framework=kwargs.get("framework", "jax"),
    )
    return data_loader.DataLoaderImpl(data_config, loader)


def _prepare(args: RuntimeArguments, action_horizon: int, video_backend: str) -> dict[str, Any]:
    official, current = _load_sources(args, action_horizon, video_backend)
    official_size = len(official)
    current_size = 0 if current is None else len(current)
    sampler = SourceQuotaSampler(
        official_size=official_size,
        current_size=current_size,
        batch_size=args.batch_size,
        current_per_batch=args.current_per_batch,
        current_batch_period=args.current_batch_period,
        num_samples=args.sampler_samples,
        seed=args.seed,
    )
    official_info = _require_file_hash(
        args.official_root / "meta" / "info.json", args.official_info_sha256, "official info.json"
    )
    current_identity = None
    if args.current_per_batch:
        assert args.current_root is not None and args.current_tree_sha256 is not None
        current_identity = _tree_identity(args.current_root)
        if current_identity["sha256"] != args.current_tree_sha256:
            raise WeightedLoaderError("current-domain dataset tree identity drifted")
    return {
        "schema": SCHEMA,
        "status": "PASS",
        "training_authorized": False,
        "variant": "official_plus_current_domain" if args.current_per_batch else "official_only",
        "official": {
            "repo_id": args.official_repo_id,
            "episodes": list(args.official_episodes),
            "task_index": args.official_task_index,
            "task_count": len(_task_values(official)),
            "frames": official_size,
            "info": official_info,
        },
        "current_domain": None if current is None else {
            "repo_id": args.current_repo_id,
            "frames": current_size,
            "episodes": list(args.current_episodes),
            "tree_identity": current_identity,
            "in_sample_diagnostic_only": True,
        },
        "sampler": {
            "batch_size": args.batch_size,
            "current_per_batch": args.current_per_batch,
            "current_batch_period": args.current_batch_period,
            "nominal_current_fraction": (
                args.current_per_batch / (args.batch_size * args.current_batch_period)
            ),
            "seed": args.seed,
            **_sampler_audit(sampler, official_size),
        },
    }


def _parse(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-repo-id", required=True)
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--official-episode-start", type=int, required=True)
    parser.add_argument("--official-episode-stop", type=int, required=True)
    parser.add_argument("--official-task-index", type=int, required=True)
    parser.add_argument("--official-task-count", type=int, default=1)
    parser.add_argument("--official-frames", type=int, required=True)
    parser.add_argument("--official-info-sha256", required=True)
    parser.add_argument("--current-repo-id")
    parser.add_argument("--current-root")
    parser.add_argument("--current-frames", type=int, default=0)
    parser.add_argument("--current-episode-stop", type=int, default=1)
    parser.add_argument("--current-tree-sha256")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--current-per-batch", type=int, default=0)
    parser.add_argument("--current-batch-period", type=int, default=1)
    parser.add_argument("--sampler-samples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--authorize-training", action="store_true")
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        raise WeightedLoaderError("wrapper and OpenPI arguments must be separated by a literal --")
    separator = raw.index("--")
    parsed = parser.parse_args(raw[:separator])
    train_args = raw[separator + 1 :]
    return parsed, train_args


def _persisted_training_authorization(*, audit_only: bool, authorize_training: bool) -> bool:
    if audit_only and authorize_training:
        raise WeightedLoaderError("--audit-only and --authorize-training are mutually exclusive")
    return authorize_training


def main(argv: Sequence[str] | None = None) -> int:
    parsed, train_args = _parse(argv)
    official_root = _safe_path(parsed.official_root, "official root")
    current_root = _safe_path(parsed.current_root, "current root") if parsed.current_root else None
    episodes = tuple(range(parsed.official_episode_start, parsed.official_episode_stop))
    if not episodes:
        raise WeightedLoaderError("official episode range is empty")
    current_episodes = tuple(range(parsed.current_episode_stop))
    if parsed.current_per_batch and not current_episodes:
        raise WeightedLoaderError("mixed sampling requires at least one current-domain episode")
    runtime = RuntimeArguments(
        official_repo_id=parsed.official_repo_id,
        official_root=official_root,
        official_episodes=episodes,
        official_task_index=parsed.official_task_index,
        official_task_count=parsed.official_task_count,
        official_frames=parsed.official_frames,
        official_info_sha256=parsed.official_info_sha256,
        current_repo_id=parsed.current_repo_id,
        current_root=current_root,
        current_frames=parsed.current_frames,
        current_episodes=current_episodes,
        current_tree_sha256=parsed.current_tree_sha256,
        batch_size=parsed.batch_size,
        current_per_batch=parsed.current_per_batch,
        current_batch_period=parsed.current_batch_period,
        sampler_samples=parsed.sampler_samples,
        seed=parsed.seed,
        audit_output=parsed.audit_output.resolve(),
    )
    if not train_args:
        raise WeightedLoaderError("an OpenPI train config is required after wrapper arguments")
    from openpi.training import config as training_config
    from openpi.training import data_loader

    sys.argv = [sys.argv[0], *train_args]
    config = training_config.cli()
    if config.batch_size != runtime.batch_size:
        raise WeightedLoaderError(f"wrapper/config batch size mismatch: {runtime.batch_size} != {config.batch_size}")
    data_config = config.data.create(config.assets_dirs, config.model)
    report = _prepare(runtime, config.model.action_horizon, data_config.video_backend)
    report["training_authorized"] = _persisted_training_authorization(
        audit_only=parsed.audit_only,
        authorize_training=parsed.authorize_training,
    )
    runtime.audit_output.parent.mkdir(parents=True, exist_ok=True)
    if runtime.audit_output.exists():
        raise WeightedLoaderError(f"refusing to overwrite audit: {runtime.audit_output}")
    runtime.audit_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if parsed.audit_only:
        return 0
    if not parsed.authorize_training:
        raise WeightedLoaderError("training requires explicit --authorize-training after a separate audit-only pass")
    data_loader.create_data_loader = lambda active_config, **kwargs: _build_runtime_loader(active_config, runtime, **kwargs)
    openpi_root = Path(os.environ.get("OPENPI_ROOT", Path.cwd())).resolve()
    train_path = openpi_root / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("robodojo_weighted_openpi_train", train_path)
    if spec is None or spec.loader is None:
        raise WeightedLoaderError(f"cannot load upstream train module: {train_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
