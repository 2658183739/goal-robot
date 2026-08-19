#!/usr/bin/env python3
"""CPU-only integrity check for the mixed200 Track 1 submission package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("/mnt/f", "f:", ".production", "accepted=13")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"missing required path: {path.relative_to(ROOT)}")


def main() -> int:
    manifest_path = ROOT / "release_manifest.json"
    config_path = ROOT / "config" / "mixed200_199.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if manifest.get("package_id") != "goai_mixed200_submission_20260819":
        raise SystemExit("unexpected package identity")
    if config.get("action_type") != "joint" or config.get("action_dim") != 14:
        raise SystemExit("action contract is not 14D joint")

    required = [
        ROOT / "source" / "RoboDojo" / "XPolicyLab" / "policy" / "Pi05_CurrentStack" / "setup_eval_policy_server.sh",
        ROOT / "weights" / "mixed200_199" / "checkpoint" / "199" / "params",
        ROOT / "weights" / "mixed200_199" / "checkpoint" / "199" / "_CHECKPOINT_METADATA",
        ROOT / "weights" / "mixed200_199" / "checkpoint" / "199" / "assets" / config["norm_asset_id"] / "norm_stats.json",
        ROOT / "evidence" / "mixed200_199" / "PASS.json",
        ROOT / "evaluation" / "build_pi05_12x2_manifest.py",
        ROOT / "evaluation" / "aggregate_pi05_12x2_eval.py",
    ]
    for path in required:
        require(path)

    normalized_root = str(ROOT).lower().replace("\\", "/")
    if any(token in normalized_root for token in FORBIDDEN):
        raise SystemExit("package root is on a forbidden path")

    for line in (ROOT / "MODEL_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        expected, relative = line.split(maxsplit=1)
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise SystemExit(f"hash mismatch: {relative}: {actual} != {expected}")

    print("PASS: mixed200 Track 1 package structure, action contract, and marker hashes are valid")
    print(f"root={ROOT}")
    print(f"checkpoint={config['checkpoint_path']}")
    print(f"norm_asset={config['norm_asset_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
