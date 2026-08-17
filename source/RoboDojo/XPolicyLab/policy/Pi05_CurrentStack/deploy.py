import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state


_TRACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def _trace_identity() -> dict[str, Any]:
    raw = {
        "run_id": os.environ.get("PI05_TRACE_RUN_ID"),
        "task_id": os.environ.get("PI05_TRACE_TASK_ID"),
        "layout_id": os.environ.get("PI05_TRACE_LAYOUT_ID"),
    }
    if not any(value is not None for value in raw.values()):
        return {}
    if any(value is None or value == "" for value in raw.values()):
        raise RuntimeError("PI05 trace identity must provide run, task and layout together")
    if not _TRACE_ID_PATTERN.fullmatch(raw["run_id"]) or not _TRACE_ID_PATTERN.fullmatch(raw["task_id"]):
        raise RuntimeError("PI05 trace run/task identity is invalid")
    try:
        layout_id = int(raw["layout_id"])
    except ValueError as exc:
        raise RuntimeError("PI05 trace layout identity is invalid") from exc
    if str(layout_id) != raw["layout_id"] or layout_id < 0:
        raise RuntimeError("PI05 trace layout identity is invalid")
    return {"run_id": raw["run_id"], "task_id": raw["task_id"], "layout_id": layout_id}


def _action_execution_horizon(action_chunk_length):
    configured = int(os.environ.get("PI05_ACTION_EXEC_HORIZON", "0"))
    if configured < 0:
        raise ValueError("PI05_ACTION_EXEC_HORIZON must be non-negative")
    return action_chunk_length if configured == 0 else min(configured, action_chunk_length)


def _pack_executed_action(action: Mapping[str, Any]) -> np.ndarray:
    """Convert the evaluator command to canonical ARX-X5 joint-order 14D."""

    packed = pack_robot_state(
        {"state": dict(action)},
        "joint",
        get_robot_action_dim_info("arx_x5"),
        source_type="obs",
    )
    value = np.asarray(packed, dtype=np.float32)
    if value.shape != (14,) or not np.isfinite(value).all():
        raise RuntimeError(f"executed command must be finite 14D, got {value.shape}")
    value[[6, 13]] = np.clip(value[[6, 13]], 0.0, 1.0)
    return value


def _record_executed_action(*, chunk_index, action_index, env_idx, action):
    """Record only commands successfully handed to the task environment."""

    trace_path = os.environ.get("PI05_EXECUTION_TRACE_PATH")
    if not trace_path:
        return
    path = Path(trace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **_trace_identity(),
        "chunk_index": int(chunk_index),
        "action_index": int(action_index),
        "env_idx": int(env_idx),
        "action": _pack_executed_action(action).tolist(),
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def eval_one_episode(TASK_ENV, model_client):

    model_client.call(func_name="reset") # reset policy
    chunk_index = 0

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        obs = TASK_ENV.get_obs() # Get Observation
        model_client.call(func_name="update_obs", obs=obs)  # Update Observation
        actions = model_client.call(func_name="get_action") # Get Action according to observation chunk

        execution_horizon = _action_execution_horizon(len(actions))
        for action_idx, action in enumerate(actions[:execution_horizon]):
            TASK_ENV.take_action(action)
            _record_executed_action(
                chunk_index=chunk_index,
                action_index=action_idx,
                env_idx=0,
                action=action,
            )

            if TASK_ENV.is_episode_end() or action_idx + 1 == execution_horizon:
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
        chunk_index += 1

def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")
    chunk_index = 0

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        env_idx_list = TASK_ENV.get_running_env_idx_list() # Get Running Environment Index List
        obs_list = TASK_ENV.get_obs_batch(env_idx_list) # Get Observation
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)  # Get Action according to observation chunk

        chunk_size = _action_execution_horizon(len(actions[0]))
        for action_idx in range(chunk_size): # Iterate over the action chunk
            current_action_list = [env_actions[action_idx] for env_actions in actions] # Get the current action list
            TASK_ENV.take_action_batch(current_action_list, env_idx_list) # Take the action
            for env_idx, action in zip(env_idx_list, current_action_list, strict=True):
                _record_executed_action(
                    chunk_index=chunk_index,
                    action_index=action_idx,
                    env_idx=env_idx,
                    action=action,
                )

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size: # Check whether the episode ends
                break

            running = set(TASK_ENV.get_running_env_idx_list()) # Get the running environment index list
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running] # Get the active batch index

            actions = [actions[i] for i in active_batch_idx] # Get the active action list
            env_idx_list = [env_idx_list[i] for i in active_batch_idx] # Get the active environment index list
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)) # Update the observation
        chunk_index += 1
