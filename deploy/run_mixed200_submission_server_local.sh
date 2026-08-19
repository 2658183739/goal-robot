#!/usr/bin/env bash
set -Eeuo pipefail

[[ $# -eq 1 && "$1" == "--foreground" ]] || {
  echo "usage: $0 --foreground" >&2
  exit 2
}

local_root="${GOAI_MIXED200_LOCAL_ROOT:-${HOME}/goai_mixed200_submission}"
robodojo_root="${local_root}/source/RoboDojo"
checkpoint_root="${local_root}/weights/mixed200_199/checkpoint"
checkpoint="${checkpoint_root}/199"
policy="${robodojo_root}/XPolicyLab/policy/Pi05_CurrentStack"
policy_env="${robodojo_root}/XPolicyLab/policy/Pi_05/openpi"
asset_id=official1200_current5_mix_officialnorm_v1
port="${GOAI_POLICY_INTERNAL_PORT:-6000}"
log_dir="${local_root}/logs"
export PATH="${HOME}/miniforge3/bin:${PATH}"

for path in "${local_root}" "${robodojo_root}" "${checkpoint}"; do
  lowered="$(printf '%s' "${path}" | tr '[:upper:]' '[:lower:]' | tr '\\' '/')"
  [[ "${lowered}" != *'/mnt/f'* && "${lowered}" != f:* && \
     "${lowered}" != *'.production'* && "${lowered}" != *'accepted=13'* ]] || exit 3
done

[[ "${port}" =~ ^[0-9]+$ && "${port}" -ge 1 && "${port}" -le 65535 ]] || exit 4
[[ -d "${checkpoint}/params" ]] || { echo "missing mixed200 checkpoint params" >&2; exit 5; }
[[ -f "${checkpoint}/assets/${asset_id}/norm_stats.json" ]] || { echo "missing mixed200 norm stats" >&2; exit 5; }
[[ -x "${policy}/setup_eval_policy_server.sh" ]] || { echo "missing Pi05_CurrentStack launcher" >&2; exit 5; }
[[ -x "${policy_env}/.venv/bin/python" ]] || { echo "missing OpenPI environment; run setup_mixed200_local_env.sh" >&2; exit 5; }

mkdir -p "${log_dir}"
cd "${robodojo_root}"
export PI05_TRAIN_CONFIG_NAME=pi05_base_aloha_lora_curriculum_sim_arx-x5
export PI05_CHECKPOINT_NUM=199
export PI05_EXPECTED_CHECKPOINT_REALPATH="${checkpoint}"
export PI05_ASSET_ID="${asset_id}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

exec bash "${policy}/setup_eval_policy_server.sh" \
  RoboDojo stack_bowls "${checkpoint_root}" arx_x5 joint 0 0 \
  "${policy_env}" "${port}" 0.0.0.0 \
  >"${log_dir}/policy_server.log" 2>&1
