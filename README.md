# TriView-Pi05：三视角双臂统一操作策略

TriView-Pi05 面向初赛赛题一“通用双臂协作操作能力测试”。策略将头部、左腕和右腕三路图像与机器人状态送入 Pi0.5，输出 ARX-X5 双臂的 14 维关节动作。仓库提供评测所需的策略适配、配置、部署脚本和复现工具；模型权重单独交付，不把大文件和训练数据塞进 Git 历史。

策略以本地 WebSocket 服务提供推理，评测器和策略服务可以在同一台机器上运行，不依赖公网服务器、隧道或访问凭据。

## 作品信息

| 项目 | 内容 |
| --- | --- |
| 项目名称 | TriView-Pi05：三视角双臂统一操作策略 |
| 参赛单位 | 北京交通大学 |
| 参赛身份 | 硕士 |
| 评审版本 | 初赛 · 第 1 次 |
| 参赛赛题 | 赛题一：通用双臂协作操作能力测试 |
| 代码仓库 | https://github.com/2658183739/goal-robot |

个人姓名、联系邮箱和演示材料按报名平台的提交信息填写。

## 仓库内容

- `source/RoboDojo/`：Pi05 双臂策略、三视角观测适配、WebSocket 协议和 OpenPI 源码快照。
- `config/mixed200_199.json`：提交模型、动作空间和运行参数。
- `deploy/`：环境安装、策略服务启动脚本及 systemd 模板。
- `evaluation/`：仓库自检、权重校验、评测清单和结果汇总工具。
- `evidence/`、`data_manifest/`：训练和制品的轻量审计信息，不含原始数据。
- `PROJECT_ONE_PAGER.md`、`TECHNICAL_SOLUTION.md`、`TECHNICAL_REPORT.md`、`REPRODUCE.md`：项目材料和复现说明。

模型归档 `goai_mixed200_weights_step199.tar` 不在 Git 中，恢复目录和哈希要求见 `EVALUATOR_SETUP.md`。

## CPU 侧自检

```bash
python3 evaluation/verify_repository.py
```

自检只检查源码结构、配置和版本标识，不启动训练、Isaac 或策略服务。恢复权重后，再按 `EVALUATOR_SETUP.md` 执行完整制品校验。

## 本地启动

```bash
export GOAI_MIXED200_LOCAL_ROOT="<repository_root>"
bash <repository_root>/deploy/setup_mixed200_local_env.sh
bash <repository_root>/deploy/run_mixed200_submission_server_local.sh --foreground
```

服务默认监听 `0.0.0.0:6000`，本机评测器连接 `ws://127.0.0.1:6000`。共享网络环境中请由部署方限制端口访问范围；运行日志写入运行根目录的 `logs/policy_server.log`。

## 模型与内部核对

- 基座：官方 Pi0.5 step 59999 full。
- 提交权重：mixed200 `checkpoint/199`，训练记录 200 个优化器步。
- 动作空间：ARX-X5 双臂 14 维 `joint`。
- 归一化统计 SHA-256：`ad7dea3e3d2bcdb348945fe03422ab1adccd03baf67318b1a1d153dfe8694db5`。
- 权重归档 SHA-256：`8bdbe1512751979ca6f3b763d756e29cf7d7f5840d4144db55c5f220a5db6e1d`。

固定 `layout0/seed0` 的内部核对结果是 2/12 成功、平均分 `0.2541666667`。这只是版本和运行链路核对，不是官方成绩；正式结论以官方 `_result.json` 及对应轨迹证据为准。
