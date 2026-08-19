# 评测方部署说明：TriView-Pi05 赛题一

本仓库包含 TriView-Pi05 的双臂策略代码、运行配置和官方动作接口辅助工具。完整 mixed200 `checkpoint/199` 通过独立模型归档交付，由组委会在官方评测环境中加载并评测；不要求参赛方提供公网服务器或网络隧道。

## 交付物分工

| 内容 | 交付渠道 | 说明 |
| --- | --- | --- |
| 策略代码、配置、部署脚本、评测工具、项目材料 | GitHub：`https://github.com/2658183739/goal-robot` | 直接克隆仓库 |
| mixed200 `checkpoint/199` 模型权重 | 百度网盘 | 只下载 `goai_mixed200_weights_step199.tar`；提取码不写入公开仓库，由参赛者单独提供 |
| 原始训练数据、Isaac Assets、训练日志和环境缓存 | 不交付 | 不属于赛题一代码/权重交付内容 |

模型归档约 5.47 GB（约 5.10 GiB）。百度网盘分享地址为：

`https://pan.baidu.com/s/1edoQilBJVT4irQu4oVX5eA`

SHA-256 为：

```text
8bdbe1512751979ca6f3b763d756e29cf7d7f5840d4144db55c5f220a5db6e1d
```

不要用其他检查点替换该归档。代码仓库中的 `MODEL_SHA256SUMS`、`config/mixed200_199.json` 和本文件共同定义本次提交的模型身份。

## 目录结构

```text
<repository_root>/
  source/RoboDojo/XPolicyLab/
  config/mixed200_199.json
  deploy/run_mixed200_submission_server_local.sh
```

模型归档解压到运行根目录后，应采用完整 Orbax 目录结构：`weights/mixed200_199/checkpoint/199/` 下的 `params/`、`_CHECKPOINT_METADATA` 和归一化统计文件必须作为一个整体保留，不要只复制单个权重分片。

## CPU 侧预检

```bash
python3 evaluation/verify_repository.py
```

该命令只核对公开代码仓库，不启动 GPU 推理、训练或 Isaac 仿真。恢复权重后的完整检查命令见下方。

## 从下载到官方评测

以下命令假设仓库目录为 `<repository_root>`，模型归档已下载到该目录：

```bash
cd <repository_root>

# 1. 先核对百度网盘下载的归档，哈希不一致时停止
sha256sum goai_mixed200_weights_step199.tar

# 2. 解压到仓库根目录；归档内部已包含 weights/mixed200_199/...
tar -xf goai_mixed200_weights_step199.tar -C .

# 3. 同时核对归档、检查点元数据和归一化统计
sha256sum -c MODEL_SHA256SUMS
test -d weights/mixed200_199/checkpoint/199/params
test -f weights/mixed200_199/checkpoint/199/_CHECKPOINT_METADATA
test -f weights/mixed200_199/checkpoint/199/assets/official1200_current5_mix_officialnorm_v1/norm_stats.json

# 4. 做不启动 GPU 的仓库自检
python3 evaluation/verify_repository.py

# 5. 评测方在官方评测环境中加载以下固定身份
#    policy_name: Pi05_CurrentStack
#    checkpoint: weights/mixed200_199/checkpoint/199
#    config: config/mixed200_199.json
#    action_type: joint, action_dim: 14, env_cfg_type: arx_x5
```

正式评测请使用组委会提供的官方 evaluator/runner，直接加载上述 checkpoint 和仓库中的 `Pi05_CurrentStack` 适配层，再按官方任务清单运行。任务、布局、seed 和成功判定由官方评测器控制。仓库内的本地 WebSocket 启动脚本仅用于兼容性自测，不是本次提交的公网服务要求。

## 本地兼容性自测（可选）

```bash
export GOAI_MIXED200_LOCAL_ROOT="<repository_root>"
bash <repository_root>/deploy/setup_mixed200_local_env.sh
bash <repository_root>/deploy/run_mixed200_submission_server_local.sh --foreground
```

如果评测方需要验证协议适配，可在本地环境启动策略服务；这一步不是官方评测的必要条件，也不需要对外暴露端口。

## 权重与完整校验

```bash
cp /path/to/goai_mixed200_weights_step199.tar <repository_root>/
tar -xf <repository_root>/goai_mixed200_weights_step199.tar -C <repository_root>
sha256sum -c <repository_root>/MODEL_SHA256SUMS
test -d <repository_root>/weights/mixed200_199/checkpoint/199/params
test -f <repository_root>/weights/mixed200_199/checkpoint/199/assets/official1200_current5_mix_officialnorm_v1/norm_stats.json
```

权重归档 SHA-256：`8bdbe1512751979ca6f3b763d756e29cf7d7f5840d4144db55c5f220a5db6e1d`。未通过哈希校验时，不应继续评测，也不应使用其他检查点替代。

任务、布局、环境重置和成功判定均由官方评测器控制。每个用例应同时生成官方 `_result.json` 和与轨迹绑定的严格评测证据；不能仅凭策略服务或外层脚本正常退出判定任务成功。

## 评测完成后的记录

请保留以下信息，便于复核：

1. 评测时使用的 GitHub commit SHA。
2. 权重归档 SHA-256，以及解压后 `_CHECKPOINT_METADATA` 和 `norm_stats.json` 的校验结果。
3. 官方评测器生成的每个 `_result.json` 和对应的严格轨迹证据。
4. 使用的任务、布局、seed、checkpoint 路径和评测器版本。

外层评测脚本退出码为 0 只能说明脚本正常结束，不能单独作为任务成功依据。

## 提交信息

项目名称为 TriView-Pi05，参赛单位为北京交通大学，代码仓库为 `https://github.com/2658183739/goal-robot`。个人姓名、邮箱和演示材料以比赛提交表单为准。本仓库不包含账号凭据、API 密钥或公网转发地址。
