# 复现与部署说明

## 运行环境

- Windows + WSL2 distro：`Ubuntu-24.04-Robotics`
- GPU：NVIDIA RTX 5060 Ti 16GB
- 本地 checkpoint：B-v2 full step 599（约 5.3GB 参数树，未随本包复制）
- 内部 WebSocket：`ws://0.0.0.0:6000`
- 动作类型：`joint`
- 动作维度：14

## 目录约定

```text
<local_root>/
  code/RoboDojo/XPolicyLab/
  campaign/training/full/checkpoint/599/
  logs/policy_server.log
```

启动脚本使用环境变量 `GOAI_BV2_LOCAL_ROOT`，并在启动前拒绝 `/mnt/f`、`.production` 和 `accepted=13` 路径。脚本会检查 checkpoint params、归一化统计文件和 OpenPI Python 环境。

## 组委会后台评测

本仓库不要求访问参赛者电脑或任何公网隧道。组委会可将代码放入其已配置的 RoboDojo/X-Eval 环境，按下列顺序启动本地策略服务；完整 checkpoint、Assets 和环境镜像需由组委会与参赛者另行核验、交付。

## 服务顺序

1. 启动策略服务，确认 `0.0.0.0:6000` LISTEN。
2. 使用评测环境的官方协议客户端完成 HELLO，再执行一次受控 INFER 烟测。
3. 评测期间保持策略服务与评测客户端运行；无需启动第三方公网 relay。

## 复现命令模板

```bash
export GOAI_BV2_LOCAL_ROOT="$HOME/goai_bv2_submission"
export GOAI_POLICY_INTERNAL_PORT=6000
./run_goai_bv2_submission_server_local.sh --foreground
```

命令模板不包含账号密码、私钥、API key 或第三方 token。请在目标环境中按组委会要求填入合法路径和依赖版本。早期 `bore.pub` 和 Cloudflare Quick Tunnel 地址已失效，故不包含在本仓库的部署流程中。
