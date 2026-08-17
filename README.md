# GOAI 2026 双臂赛题代码提交

本仓库用于组委会后台代码评测，替代此前无法从评测环境访问的公网 Policy Server URL。它包含策略服务、部署脚本、配置和有限的验证摘要；不是官方成绩包，也不包含完整模型权重、数据集或仿真 Assets。

## 作品身份

- 项目名称：Pi05 GOAI B-v2 Unified Policy
- 赛道：双臂赛题 / 自主跟随机式（以官方报名选择为准）
- 策略：Pi_05，joint action，14 维动作输出
- 提交方式：组委会后台从本仓库拉取并评测

## 目录

- `TECHNICAL_SOLUTION.md`：附录 A 技术方案与 Demo 说明
- `PROJECT_ONE_PAGER.md`：附录 B 项目一页纸
- `REPRODUCE.md`：部署、复现和端点说明
- `EVALUATOR_SETUP.md`：组委会后台评测的模型交付、启动和验收步骤
- `EVIDENCE_STATUS.md`：证据、指标和限制的逐项状态
- `release_manifest.json`：首版包身份、来源和哈希说明
- `source/`：不含权重的策略服务相关源码快照
- `deploy/`：脱敏后的部署模板
- `evidence/`：小型摘要和验证记录，不含完整 checkpoint

## 重要限制

1. 官方评测成绩尚未回传，任何本地指标都不能当作官方排名。
2. 完整 checkpoint 约 5.3 GB，留在本地部署环境，不随本仓库上传。组委会如需运行，应联系参赛者按其指定的安全渠道交付，并核验 `evidence/training_summary.json` 中的 SHA-256。
3. RoboDojo/X-Eval Assets 与训练数据不随仓库上传；评测环境需自行提供合法、兼容的版本。
4. 早期公网 relay 地址已经失效，未作为本仓库的评测入口或运行依赖保留。
5. 第三方模型、代码、数据和依赖的许可证/归属需要在最终提交前按上游条款补齐。

## 模型交付

完整 VLA checkpoint 不会上传到 GitHub。参赛者将通过回复组委会邮件提供百度网盘分享链接、提取码和模型完整性清单；下载后请按 `EVALUATOR_SETUP.md` 的固定目录解压并完成哈希校验，再启动策略服务。
