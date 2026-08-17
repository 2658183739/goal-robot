#!/bin/bash
set -euo pipefail
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_uv_env=${8:-uv}
port=$9
host=${10:-localhost}
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${script_dir}/../.." && pwd)"
bench_root="$(cd "${xpl_root}/.." && pwd)"
policy_name="$(basename "${script_dir}")"
yaml="${script_dir}/deploy.yml"
action_dim=$(bash "${xpl_root}/utils/get_action_dim.sh" "${bench_root}" "${env_cfg_type}")
conda_base="$(conda info --base)"
source "${conda_base}/etc/profile.d/conda.sh"
if [[ "${policy_uv_env}" == uv ]]; then
  policy_uv_env="$("${conda_base}/bin/python" - "${yaml}" "${script_dir}" <<'PY'
from pathlib import Path
import sys, yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
path = Path(cfg["policy_uv_env_path"]).expanduser()
print((Path(sys.argv[2]) / path).resolve() if not path.is_absolute() else path)
PY
)"
fi
source "${policy_uv_env}/.venv/bin/activate"
overrides=(
  port="${port}" host="${host}" bench_name="${bench_name}" task_name="${task_name}"
  ckpt_name="${ckpt_name}" env_cfg_type="${env_cfg_type}" seed="${seed}"
  policy_name="${policy_name}" action_type="${action_type}" action_dim="${action_dim}"
)
[[ -z "${PI05_TRAIN_CONFIG_NAME:-}" ]] || overrides+=(train_config_name="${PI05_TRAIN_CONFIG_NAME}")
[[ -z "${PI05_CHECKPOINT_NUM:-}" ]] || overrides+=(checkpoint_num="${PI05_CHECKPOINT_NUM}")
[[ -z "${PI05_ASSET_ID:-}" ]] || overrides+=(repo_id="${PI05_ASSET_ID}")
exec env PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning \
  PYTHONPATH="${bench_root}:${policy_uv_env}/src" CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
  python "${xpl_root}/setup_policy_server.py" --config_path "${yaml}" --overrides "${overrides[@]}"
