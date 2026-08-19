#!/usr/bin/env bash
set -Eeuo pipefail

local_root="${GOAI_MIXED200_LOCAL_ROOT:-${HOME}/goai_mixed200_submission}"
project="${local_root}/source/RoboDojo/XPolicyLab/policy/Pi_05/openpi"
log_dir="${local_root}/logs"
uv_bin="${HOME}/miniforge3/bin/uv"

mkdir -p "${log_dir}"
trap 'code=$?; printf "%s\n" "${code}" >"${log_dir}/uv_sync.exit"; exit "${code}"' EXIT
rm -f "${log_dir}/uv_sync.exit"

[[ -x "${uv_bin}" && -f "${project}/uv.lock" ]] || exit 5
cd "${project}"
"${uv_bin}" sync --frozen --group lerobot
"${uv_bin}" pip install --python "${project}/.venv/bin/python" \
  h5py==3.14.0 \
  msgpack-numpy==0.4.8
