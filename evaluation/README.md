# 评测辅助工具

本目录中的脚本用于代码仓库预检、模型制品校验、严格评测清单生成、单条证据校验和结果汇总，不替代组委会官方 RoboDojo / X-Eval 评测器。

- `verify_repository.py`：不需要权重，仅使用 CPU 检查公开代码仓库结构、配置和版本标识。
- `verify_submission.py`：在恢复完整权重的本地运行树中检查模型制品、配置和关键文件哈希。
- `build_pi05_12x2_manifest.py`：在官方运行环境中生成 12 个任务、2 个布局的严格评测清单。
- `aggregate_pi05_12x2_eval.py`：汇总官方结果文件和与轨迹绑定的严格评测证据。
- `validate_pi05_12x10_episode.py`：校验单次严格评测记录的完整性与身份绑定。
- `evaluate_current_domain_offline.py`：在匹配的数据与运行环境中执行离线动作误差评估。
- `compare_official_sft_offline_by_task.py`：按任务比较离线动作指标，需要评测方提供对应数据路径。
- `verify_checkpoint_delta.py`：核对检查点参数变化证据，不修改模型权重。

每个任务的成功判定必须同时具备官方 `_result.json` 和对应轨迹证据。外层脚本退出码为 0 只表示流程正常结束，不能直接视为任务成功。
