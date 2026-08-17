# 组委会后台评测交付说明

本仓库是策略服务源码与评测说明；完整 VLA checkpoint 通过参赛者邮件中的百度网盘链接另行交付。不要从 GitHub、镜像站或第三方链接下载替代权重。

## 交付物

| 名称 | 交付位置 | 用途 |
|---|---|---|
| 代码仓库 | `https://github.com/2658183739/goal-robot` | 策略服务、协议、部署脚本与配置 |
| `goai_bv2_model_step599.tar` | 参赛者邮件中的百度网盘分享链接 | 完整 Pi_05 step 599 checkpoint |
| `MODEL_SHA256SUMS` | 本仓库根目录（也可随模型包提供副本） | 模型包及关键文件的 SHA-256 |

模型分享链接和提取码应以参赛者邮件为准；模型文件不写入公开仓库，避免模型被非评测用途下载。仓库中的 `MODEL_SHA256SUMS` 固定了可接受模型包的 SHA-256。

## 模型包目录契约

模型包解压到 `${GOAI_BV2_LOCAL_ROOT}` 后，目录必须如下。`params/` 是推理所需的 VLA 参数树；请保留 `assets/.../norm_stats.json` 和 checkpoint 元数据，不要只复制几个大分片。

```text
${GOAI_BV2_LOCAL_ROOT}/
  campaign/training/full/checkpoint/599/
    _CHECKPOINT_METADATA
    params/
    assets/official1200_current5_mix_officialnorm_v1/norm_stats.json
```

当前模型为 Pi_05 `full step 599`、`goai12_unified`、14 维 joint action。参数数据约 5.3 GB；模型包不应包含账户凭据、API key、私钥、训练原始数据或 RoboDojo Assets。

## 后台评测准备

以下命令在 Linux GPU 评测机执行。需要 NVIDIA GPU、兼容的 CUDA/JAX/OpenPI 环境，以及组委会合法提供的 RoboDojo/X-Eval Assets。

```bash
git clone https://github.com/2658183739/goal-robot.git goai_bv2_submission
cd goai_bv2_submission

export GOAI_BV2_LOCAL_ROOT="$PWD/runtime"
mkdir -p "$GOAI_BV2_LOCAL_ROOT/code"
ln -s "$PWD/source/RoboDojo" "$GOAI_BV2_LOCAL_ROOT/code/RoboDojo"

# 从百度网盘下载并在此处解压模型包。
tar -xf /path/to/goai_bv2_model_step599.tar -C "$GOAI_BV2_LOCAL_ROOT"

# 仅在收到参赛者提供的清单后执行；不接受未校验的模型包。
sha256sum -c /path/to/MODEL_SHA256SUMS

test -d "$GOAI_BV2_LOCAL_ROOT/campaign/training/full/checkpoint/599/params"
test -f "$GOAI_BV2_LOCAL_ROOT/campaign/training/full/checkpoint/599/assets/official1200_current5_mix_officialnorm_v1/norm_stats.json"
```

`MODEL_SHA256SUMS` 必须由参赛者在模型包生成后计算；未提供或校验失败时应停止评测并联系参赛者，不能使用不同 checkpoint 替代。

## 服务启动

```bash
cd goai_bv2_submission
export GOAI_POLICY_INTERNAL_PORT=6000
./deploy/setup_goai_bv2_local_env.sh
./deploy/run_goai_bv2_submission_server_local.sh --foreground
```

启动脚本会检查 checkpoint `599`、归一化统计文件、OpenPI 环境和 14D joint action 配置。正常启动后，策略服务监听 `0.0.0.0:6000`。评测客户端应按本仓库 `source/RoboDojo/XPolicyLab/client_server/ws/protocol/` 的二进制 WebSocket 协议发送 `HELLO`、`RESET`、`PREPARE_CASE`、`INFER`、`TRIAL_END` 与 `HEARTBEAT`。

## 验收顺序

1. 记录 `nvidia-smi`、代码 commit、模型包 SHA-256 与 checkpoint 路径。
2. 完成一次 `HELLO -> HELLO_ACK`，并确认返回 `ok: true`。
3. 用评测器的真实观测完成一次受控 `INFER`，验证返回动作形状为 `(50, 14)` 且所有值有限。
4. 再执行组委会指定的 X-Eval 测试。只有评测器结果中的成功字段和分数才构成官方成绩。

本说明不声明任务已成功。仓库中的 quick12 仅为 preliminary 记录，不替代官方评测。
