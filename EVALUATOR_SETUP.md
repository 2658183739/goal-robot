# 评测方部署说明：TriView-Pi05 赛题一

本仓库可部署在组委会评测后端或本地审查机器上，包含 TriView-Pi05 的双臂策略代码、运行配置和官方动作接口辅助工具。完整 mixed200 `checkpoint/199` 通过独立模型归档交付；策略服务与评测器可以在同一台机器上运行，不需要参赛方提供公网服务器或网络隧道。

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

## 启动策略服务

```bash
export GOAI_MIXED200_LOCAL_ROOT="<repository_root>"
bash <repository_root>/deploy/setup_mixed200_local_env.sh
bash <repository_root>/deploy/run_mixed200_submission_server_local.sh --foreground
```

完整模型恢复后，本机默认连接地址为 `ws://127.0.0.1:6000`。启动脚本监听 `0.0.0.0:6000`，如部署环境与其他主机共享网络，请限制该端口的访问范围。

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

## 提交信息

项目名称为 TriView-Pi05，参赛单位为北京交通大学，代码仓库为 `https://github.com/2658183739/goal-robot`。个人姓名、邮箱和演示材料以比赛提交表单为准。本仓库不包含账号凭据、API 密钥或公网转发地址。
