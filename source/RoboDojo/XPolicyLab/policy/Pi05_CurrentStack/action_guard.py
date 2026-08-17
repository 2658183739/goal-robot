"""Fail-closed validation for the ARX-X5 action prefix sent to Isaac."""

from __future__ import annotations

import numpy as np


ARM_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_INDICES = (6, 13)
ARM_LOWER = np.asarray((-10, -10, -10, -10, -10, -3.14) * 2, dtype=np.float32)
ARM_UPPER = np.asarray((10, 10, 10, 10, 10, 3.14) * 2, dtype=np.float32)


def clip_evaluator_grippers(actions) -> tuple[np.ndarray, float, float]:
    """Mirror eval_env.take_action_batch's normalized gripper clipping."""

    action_array = np.asarray(actions, dtype=np.float32).copy()
    if action_array.ndim != 2 or action_array.shape[0] < 1 or action_array.shape[1] < 14:
        raise ValueError(f"expected non-empty action chunk [T, >=14], got {action_array.shape}")
    raw_grippers = action_array[:, GRIPPER_INDICES]
    raw_min = float(np.min(raw_grippers))
    raw_max = float(np.max(raw_grippers))
    action_array[:, GRIPPER_INDICES] = np.clip(raw_grippers, 0.0, 1.0)
    return action_array, raw_min, raw_max


def validate_executed_prefix(actions, state, horizon: int, *, arm_delta_limit: float = 0.35):
    """Validate exactly the prefix configured for execution before returning it."""

    action_array = np.asarray(actions, dtype=np.float32)
    state_array = np.asarray(state, dtype=np.float32).reshape(-1)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not 1 <= horizon <= 50:
        raise ValueError("execution horizon must be an integer in [1, 50]")
    if action_array.ndim != 2 or action_array.shape[0] < horizon or action_array.shape[1] < 14:
        raise RuntimeError(
            f"SAFETY_ABORT: expected at least [{horizon},14] actions, got {action_array.shape}"
        )
    if state_array.shape[0] < 14:
        raise RuntimeError(f"SAFETY_ABORT: expected state [>=14], got {state_array.shape}")
    prefix = action_array[:horizon, :14]
    if not np.isfinite(prefix).all() or not np.isfinite(state_array[:14]).all():
        raise RuntimeError("SAFETY_ABORT: action prefix or state contains NaN/Inf")

    arm_targets = prefix[:, ARM_INDICES]
    lower_violation = float(np.max(ARM_LOWER - arm_targets))
    upper_violation = float(np.max(arm_targets - ARM_UPPER))
    previous = np.concatenate((state_array[list(ARM_INDICES)][None, :], arm_targets[:-1]), axis=0)
    arm_delta_max = float(np.max(np.abs(arm_targets - previous)))
    gripper_min = float(np.min(prefix[:, GRIPPER_INDICES]))
    gripper_max = float(np.max(prefix[:, GRIPPER_INDICES]))
    if (
        lower_violation > 0.0
        or upper_violation > 0.0
        or arm_delta_max > arm_delta_limit
        or gripper_min < 0.0
        or gripper_max > 1.0
    ):
        raise RuntimeError(
            "SAFETY_ABORT: executed prefix outside limits: "
            f"lower_violation={lower_violation}, upper_violation={upper_violation}, "
            f"arm_step_delta={arm_delta_max}, gripper=[{gripper_min},{gripper_max}]"
        )
    return {
        "passed": True,
        "executed_action_count": int(prefix.shape[0]),
        "arm_abs_max": float(np.max(np.abs(arm_targets))),
        "arm_delta_max": arm_delta_max,
        "gripper_min": gripper_min,
        "gripper_max": gripper_max,
    }
