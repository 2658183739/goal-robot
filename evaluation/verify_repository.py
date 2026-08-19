#!/usr/bin/env python3
"""CPU-only checks for the public code repository.

The repository deliberately omits the model-weight archive. Use verify_submission.py
only after restoring that archive into a separate local package tree.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"缺少必要文件：{path.relative_to(ROOT)}")


def main() -> int:
    required = [
        ROOT / "README.md",
        ROOT / "PROJECT_ONE_PAGER.md",
        ROOT / "TECHNICAL_SOLUTION.md",
        ROOT / "TECHNICAL_REPORT.md",
        ROOT / "REPRODUCE.md",
        ROOT / "EVALUATOR_SETUP.md",
        ROOT / "config" / "mixed200_199.json",
        ROOT / "deploy" / "run_mixed200_submission_server_local.sh",
        ROOT / "source" / "RoboDojo" / "XPolicyLab" / "policy" / "Pi05_CurrentStack" / "model.py",
        ROOT / "evaluation" / "build_pi05_12x2_manifest.py",
        ROOT / "evaluation" / "aggregate_pi05_12x2_eval.py",
    ]
    for path in required:
        require(path)

    if (ROOT / "weights").exists():
        raise SystemExit("代码仓库不应包含 weights/；模型权重必须单独交付")

    config = json.loads((ROOT / "config" / "mixed200_199.json").read_text(encoding="utf-8"))
    if config.get("policy_name") != "Pi05_CurrentStack":
        raise SystemExit("策略标识不是 Pi05_CurrentStack")
    if config.get("action_type") != "joint" or config.get("action_dim") != 14:
        raise SystemExit("动作契约不是 14 维 joint")

    manifest = json.loads((ROOT / "release_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("project") != "TriView-Pi05：三视角双臂统一操作策略":
        raise SystemExit("release_manifest.json 中的项目身份不一致")

    print("PASS: 代码仓库结构、动作契约和版本标识检查通过")
    print("weights=未纳入 Git，需按 EVALUATOR_SETUP.md 单独恢复")
    print(f"project={manifest['project']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
