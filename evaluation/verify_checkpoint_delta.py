#!/usr/bin/env python3
"""Fail-closed checkpoint comparison for a strict action-expert LoRA run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np


LORA_PATH = re.compile(r".*llm.*_1.*lora.*", re.IGNORECASE)


def flatten_params(tree: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        path = prefix + (str(key),)
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, path))
        else:
            flat["/".join(path)] = np.asarray(value)
    return flat


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _equal_after_runtime_dtype_cast(reference: np.ndarray, observed: np.ndarray) -> bool:
    if reference.shape != observed.shape:
        return False
    cast_reference = reference.astype(observed.dtype, copy=False)
    return np.array_equal(cast_reference, observed, equal_nan=True)


def analyze_params(base: Mapping[str, Any], trained: Mapping[str, Any]) -> dict[str, Any]:
    base_flat = flatten_params(base)
    trained_flat = flatten_params(trained)
    base_non_lora = {path for path in base_flat if "lora" not in path.lower()}
    trained_non_lora = {path for path in trained_flat if "lora" not in path.lower()}
    missing = sorted(base_non_lora - trained_non_lora)
    unexpected = sorted(trained_non_lora - base_non_lora)
    if missing or unexpected:
        raise ValueError(
            "Frozen parameter tree mismatch: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )

    mutated = [
        path
        for path in sorted(base_non_lora)
        if not _equal_after_runtime_dtype_cast(base_flat[path], trained_flat[path])
    ]
    if mutated:
        raise ValueError(f"Frozen parameter values changed: {mutated[:5]}")

    lora_paths = sorted(path for path in trained_flat if "lora" in path.lower())
    if not lora_paths:
        raise ValueError("Trained checkpoint contains no LoRA parameters")
    outside_action_expert = [path for path in lora_paths if LORA_PATH.fullmatch(path) is None]
    if outside_action_expert:
        raise ValueError(f"LoRA parameter is outside the action expert: {outside_action_expert[:5]}")

    nonfinite = [path for path in lora_paths if not np.isfinite(trained_flat[path]).all()]
    if nonfinite:
        raise ValueError(f"LoRA parameter contains non-finite values: {nonfinite[:5]}")
    nonzero = [path for path in lora_paths if np.any(trained_flat[path] != 0)]
    if not nonzero:
        raise ValueError("All LoRA parameters are zero; no learned adapter signal is present")

    return {
        "frozen_parameter_count": len(base_non_lora),
        "frozen_exact_after_runtime_dtype_cast": True,
        "lora_parameter_count": len(lora_paths),
        "lora_nonzero_parameter_count": len(nonzero),
        "lora_parameter_paths": lora_paths,
        "lora_parameter_digests": {
            path: _array_digest(trained_flat[path]) for path in lora_paths
        },
    }


def _reload_matches(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    first_flat = flatten_params(first)
    second_flat = flatten_params(second)
    return first_flat.keys() == second_flat.keys() and all(
        first_flat[path].dtype == second_flat[path].dtype
        and np.array_equal(first_flat[path], second_flat[path], equal_nan=True)
        for path in first_flat
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-params", type=Path, required=True)
    parser.add_argument("--trained-params", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from openpi.models import model as pi_model

    base = pi_model.restore_params(args.base_params, restore_type=np.ndarray)
    trained = pi_model.restore_params(args.trained_params, restore_type=np.ndarray)
    report = analyze_params(base, trained)
    trained_reload = pi_model.restore_params(args.trained_params, restore_type=np.ndarray)
    if not _reload_matches(trained, trained_reload):
        raise ValueError("Checkpoint double-restore is not bitwise identical")
    report.update(
        {
            "schema": "robodojo-pi05-checkpoint-delta-v1",
            "base_params": str(args.base_params.resolve()),
            "trained_params": str(args.trained_params.resolve()),
            "trained_double_restore_exact": True,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
