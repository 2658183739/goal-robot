# 附录 A：技术方案与 Demo 说明（首版）

## 1. 任务定义

本项目面向 GOAI 2026 双臂具身任务，目标是从多相机视觉和机器人状态观测生成连续的双臂关节动作，使策略在 X-Eval 仿真任务中完成指定操作。当前公开 Demo 绑定 `stack_bowls`，使用 14 维 joint action；正式评测任务和结果以组委会平台为准。

输入包括三路同步 RGB：`cam_head`、`cam_left_wrist`、`cam_right_wrist`，以及 14 维机器人状态。输出为连续 14 维 joint action，服务端不接受语言模型直接输出电机动作或控制指令。

## 2. 系统架构

```text
三路同步 RGB + 14D robot state
              |
              v
       Pi_05 observation adapter
              |
              v
 Pi05 base checkpoint (step 199) + goai12_unified adapter
              |
              v
      joint action head (14D)
              |
              v
 WebSocket policy server (local ws) -> X-Eval evaluator
```

服务端采用请求级协议封装：HELLO/RESET/PREPARE_CASE/INFER/TRIAL_END/HEARTBEAT。模型调用在服务端串行化，防止同一 checkpoint 的状态更新交错。

## 3. 关键算法与模型

- 基座：Pi_05/OpenPI 兼容策略服务，固定基座 checkpoint step 199。
- 适配器：`goai12_unified`，单适配器绑定；最终部署 checkpoint 为 full step 599。
- 监督数据：2400 个 B-v2 训练窗口，覆盖 12 个任务；三路同步 RGB 观测计数为 2400。
- 动作：连续 joint action，14 维；不把失败动作作为正向 SFT，不使用标准文本 DPO。
- 后训练状态：记录中 `awr_applied=false`，没有获授权的 RL 阶段；首版不声称 AWR/RL 提升。

## 4. 部署与复现

部署要求和启动参数见 `REPRODUCE.md`。本地服务默认监听 `0.0.0.0:6000`，使用 checkpoint `training/full/checkpoint/599`，归一化资产为 `official1200_current5_mix_officialnorm_v1`。

本仓库用于组委会后台代码评测。策略服务默认监听 `0.0.0.0:6000`，由组委会评测环境的官方协议客户端直接连接；不依赖参赛者电脑、第三方公网 relay 或临时隧道。

## 5. 评测与验证

已完成的本地验证：

- checkpoint 目录、归一化资产、参数树和部署入口存在并通过启动前检查。
- 曾对本地策略服务完成官方协议 HELLO 与受控 INFER 烟测，返回 50 个动作，形状为 `(50, 14)`，数值有限。
- 该历史烟测不代表当前公网服务可达，也不代表官方任务成功。

本地 preliminary quick12（layout 6）记录：12 个任务、2 次成功、mean score `0.2083333333`；基线 mean score `0.2041666667`，delta `+0.0041666667`，success delta `0`。该样本明确标记为 preliminary，不能外推到完整 48-case holdout，也不能替代官方成绩。

## 6. 开源与依赖披露

首版包包含策略服务协议、部署脚本和相关源码快照，不包含基础模型权重、私钥、API key 或第三方账号凭据。Pi_05/OpenPI、仿真平台和数据资产的上游许可证、版权归属、商业 API 使用边界需按组委会最终模板补充；本项目不把第三方闭源服务包装为自研核心算法。

## 7. Demo 运行边界

首版 Demo 以可运行策略端点为主，真实线下机器人演示和组委会官方成绩尚未在本材料中声明。任何正式现场演示应重新验证设备安全、动作限幅、网络断线恢复和模型 checkpoint 身份。
