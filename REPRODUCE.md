# 环境复现与本地演示

## 1. 运行条件

- Linux 或 WSL2；模型推理需要 NVIDIA GPU。
- Python 3.11 和 `uv`，也可使用兼容的 Python 环境管理工具。
- 正式任务评测需要组委会提供的 RoboDojo / X-Eval 运行环境与仿真资源。
- 不需要公网 IP、网络隧道、API 密钥或独立云服务器。

## 2. 目录要求

请保持下列目录关系不变：

```text
<repository_root>/
  source/RoboDojo/XPolicyLab/
  config/mixed200_199.json
  deploy/run_mixed200_submission_server_local.sh
  evaluation/verify_repository.py
```

Git 仓库不包含模型权重。建议直接把代码仓库作为本地运行根目录，将权重归档解压到仓库根目录，形成 `weights/mixed200_199/checkpoint/199/`；同时保留 `params/`、`_CHECKPOINT_METADATA` 和归一化统计文件。

## 3. CPU 侧预检

```bash
cd <repository_root>
python3 evaluation/verify_repository.py
```

该命令核对公开仓库的源码结构、14 维关节动作配置、版本标识和必要文件，不需要权重，不会启动训练、Isaac 仿真或策略服务。

## 4. 安装环境并启动服务

```bash
export GOAI_MIXED200_LOCAL_ROOT="<repository_root>"
bash <repository_root>/deploy/setup_mixed200_local_env.sh
bash <repository_root>/deploy/run_mixed200_submission_server_local.sh --foreground
```

启动脚本从 `GOAI_MIXED200_LOCAL_ROOT` 读取权重和源码，默认监听 `0.0.0.0:6000`，本机评测器应连接 `ws://127.0.0.1:6000`。为便于观察异常，演示期间建议保持服务在前台运行；日志写入运行根目录的 `logs/policy_server.log`。

提交包本身不会把端口映射到公网。在实验室局域网、共享主机或云主机上运行时，应额外配置防火墙，只允许评测端访问该端口。

## 5. 接入官方评测

任务清单、布局、环境重置和成功判定应使用组委会官方评测器。每个用例都需要保留官方 `_result.json`，并同时保存与该次轨迹绑定的严格评测证据。外层脚本返回 0 只能说明脚本正常退出，不能直接视为任务成功。

`evaluation/` 下的脚本用于预检、清单生成、单条记录校验和结果汇总，不替代组委会评测器。

## 6. 常见问题

- 出现 `missing mixed200 checkpoint params`：检查 `GOAI_MIXED200_LOCAL_ROOT` 是否指向已恢复模型权重的运行根目录，并确认 `weights/mixed200_199/checkpoint/199/params/` 完整存在。
- 出现 `missing OpenPI environment`：重新运行 `<repository_root>/deploy/setup_mixed200_local_env.sh`。
- 端口被占用：设置 `GOAI_POLICY_INTERNAL_PORT` 为其他本地端口，并让评测器连接同一端口。
- 服务可启动但无法完成任务：先检查官方结果文件、轨迹证据和策略日志，不要仅依据进程状态判断模型效果。
- 路径保护报错：不要将提交包指向 `/mnt/f`、`.production` 或包含 `accepted=13` 的路径。
