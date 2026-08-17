#!/bin/bash
set -euo pipefail
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.20}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
env_gpu_id=$8
policy_uv_env=${9:-uv}
eval_env_conda_env=${10}
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${script_dir}/../.." && pwd)"
port=$(bash "${xpl_root}/utils/get_free_port.sh")
cleanup() {
  [[ -z "${server_pid:-}" ]] || kill -TERM -- "-${server_pid}" 2>/dev/null || true
}
trap cleanup EXIT
setsid bash "${script_dir}/setup_eval_policy_server.sh" \
  "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" \
  "${seed}" "${policy_gpu_id}" "${policy_uv_env}" "${port}" localhost &
server_pid=$!
bash "${xpl_root}/utils/wait_for_policy_server.sh" localhost "${port}" "${server_pid}" "Policy server" 1200
bash "${script_dir}/setup_eval_env_client.sh" \
  "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" \
  "${seed}" "${env_gpu_id}" "${eval_env_conda_env}" \
  "ckpt_name=${ckpt_name},action_type=${action_type}" "${port}" localhost
