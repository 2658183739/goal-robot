"""Run mandatory visual Agent planning before every unified pi0.5 action chunk."""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

from XPolicyLab.policy.Pi05_CurrentStack.deploy import _record_executed_action
from XPolicyLab.policy.Pi05_MemoryStateAuditUsdSync.deploy import (
    _enable_physx_to_usd_sync,
    _write_sync_evidence,
)
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state

from experiments.current_domain_pi05.agent_pi05_harness.collection import (
    CompactPairedEpisodeCollector,
    DirectAgentEpisodeCollector,
)
from experiments.current_domain_pi05.agent_pi05_harness.runtime import (
    AgentChunkPlanner,
    run_agent_supervised_episode,
)


def _state_encoder(observation: Mapping[str, Any]) -> np.ndarray:
    value = pack_robot_state(
        observation,
        "joint",
        get_robot_action_dim_info("arx_x5"),
        source_type="obs",
    )
    state = np.asarray(value, dtype=np.float32).reshape(-1)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise RuntimeError(f"B-v2 state must be finite 14D, got {state.shape}")
    return state


def _run(task_env: Any, model_client: Any) -> None:
    if int(getattr(task_env, "num_envs", 1)) != 1:
        raise RuntimeError("B-v2 Agent collection is strictly serial and requires num_envs=1")
    sync = _enable_physx_to_usd_sync(task_env)
    if sync.get("after") is not True:
        raise RuntimeError("B-v2 Agent collection requires verified PhysX-to-USD RGB sync")
    _write_sync_evidence(sync)
    planner = AgentChunkPlanner.from_env()
    collection_required = os.environ.get("BV2_COLLECTION_REQUIRED", "").strip().lower() == "required"
    evaluation_required = os.environ.get("BV2_EVALUATION_REQUIRED", "").strip().lower() == "required"
    if collection_required == evaluation_required:
        raise RuntimeError("select exactly one B-v2 collection or holdout execution mode")
    collector = (
        CompactPairedEpisodeCollector.from_env(task_env, state_encoder=_state_encoder)
        if collection_required
        else DirectAgentEpisodeCollector(task_env)
    )
    result = run_agent_supervised_episode(
        task_env,
        model_client,
        planner,
        collector,
        state_encoder=_state_encoder,
        record_executed_action=_record_executed_action,
    )
    if result.get("agent_used_before_every_semantic_chunk") is not True:
        raise RuntimeError("Agent supervision cardinality gate failed")


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    _run(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    _run(TASK_ENV, model_client)
