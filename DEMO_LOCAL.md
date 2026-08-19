# 本地演示说明

TriView-Pi05 的赛题一演示不依赖公网服务器。策略服务、官方评测器和项目展示页可以在同一台机器上运行；模型权重通过独立归档恢复。

## 1. 启动策略服务

```bash
export GOAI_MIXED200_LOCAL_ROOT="<repository_root>"
bash <repository_root>/deploy/setup_mixed200_local_env.sh
bash <repository_root>/deploy/run_mixed200_submission_server_local.sh --foreground
```

本机推理地址为 `ws://127.0.0.1:6000`，运行日志位于 `logs/policy_server.log`。任务成功与否由官方评测器判定，项目展示页和服务日志均不能替代官方结果。

## 2. 打开项目展示页

另开一个终端，在提交包根目录执行：

```bash
python3 -m http.server 8766 --directory demo
```

浏览器访问 `http://127.0.0.1:8766/`。该页面用于现场介绍模型版本、接口和验证范围，不会连接公网，也不会生成或改写评测成绩。

## 3. 演示前检查

- 先运行 `python3 evaluation/verify_repository.py`，确认公开仓库结构和配置完整。
- 按 `EVALUATOR_SETUP.md` 恢复权重并完成 SHA-256 校验。
- 确认 NVIDIA GPU、OpenPI 环境和官方 RoboDojo / X-Eval 资源可用。
- 确认评测器连接的端口与 `GOAI_POLICY_INTERNAL_PORT` 一致。
- 保存官方 `_result.json` 和对应轨迹证据，不以页面状态或进程退出码代替任务结果。

启动脚本监听 `0.0.0.0:6000`。在共享网络环境中演示时，应通过防火墙限制端口访问，避免无关主机连接策略服务。
