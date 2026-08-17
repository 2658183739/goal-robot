# 证据与声明边界

## 已验证

- B-v2 full 训练摘要：2400 个训练窗口，12 个任务，状态 `PASS`。
- 部署 checkpoint：full step 599；单适配器 `goai12_unified`。
- 14D joint action 服务启动前检查通过。
- 本地策略服务的官方协议 HELLO 握手曾通过；该结果不代表当前公网可访问性。
- 一次外网推理烟测返回 50 个动作，形状 `(50, 14)`，数值有限。

## Preliminary / 未充分证明

- layout 6 quick12：12 episodes，2 successes，mean score `0.2083333333`。
- 相对 B baseline：mean delta `+0.0041666667`，success delta `0`。
- 该结果不是完整 48-case holdout，也不是官方评测成绩；不能据此声称行为提升。

## 待补材料

- 官方评测结果邮件和最终成绩。
- 团队、成员、单位、联系邮箱、GitHub 仓库链接。
- Pi_05/OpenPI、仿真平台、数据和商业 API 的许可证及归属文本。
- 完整 checkpoint 的官方交付方式、哈希和运行镜像。

## 风险

- 早期公网 relay 已不可作为评测入口；本次改为交付代码供组委会在后台环境运行。
- 本仓库不含权重、Assets 或数据，因此单独克隆不能直接完成模型推理；必须配套已核验的 checkpoint 和兼容环境。
