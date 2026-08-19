# 代码仓库整理说明

本仓库就是 `https://github.com/2658183739/goal-robot` 的赛题一提交内容。仓库包括三视角观测适配、Pi05 双臂策略、OpenPI 源码快照、部署脚本、评测辅助工具、固定配置、训练与制品证据，以及项目和技术文档；不包含访问凭据、密钥、模型权重、原始训练数据或公网隧道配置。

模型权重通过独立归档 `goai_mixed200_weights_step199.tar` 交付，SHA-256 为 `8bdbe1512751979ca6f3b763d756e29cf7d7f5840d4144db55c5f220a5db6e1d`。权重不是 Git 历史的一部分。

## 推送前检查

1. 核对 `README.md`、`PROJECT_ONE_PAGER.md` 和 `release_manifest.json` 中的项目、单位和仓库信息。
2. 核对 OpenPI、Gemma 及其他上游组件的许可证与归属要求，并补充组委会要求的声明。
3. 执行 `python3 evaluation/verify_repository.py`，确认公开仓库结构与版本标识无缺失。
4. 确认 Git 提交中不包含 `weights/`、私钥、密码、令牌、原始数据或本地日志。
5. 权重恢复后，再按 `EVALUATOR_SETUP.md` 执行完整模型和证据校验。

公开仓库不承担模型下载功能，也不提供任何第三方分享链接；权重应按组委会认可的安全渠道交付，并核验 `MODEL_SHA256SUMS`。
