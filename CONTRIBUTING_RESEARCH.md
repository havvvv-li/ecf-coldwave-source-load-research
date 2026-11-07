# 科研协作规范

实验入口放 experiments/<topic>，协议、源码和测试以相对路径相连。记录 experiment_id、protocol_version、source_commit、data_manifest_id、dataset_hash、split_manifest_hash、scaler_hash、config_hash、seed、checkpoint_hash、generation_manifest_hash、forecast_config_hash、output_hash、authorization_id、execution_timestamp、status。状态使用 DRAFT、READY_FOR_REVIEW、JOINTLY_ACCEPTED、FROZEN、SUPERSEDED、ABORTED。
提交前核对 SHA256 和上传清单。日志只保留脱敏证据。变更同步更新决策、工作状态与变更日志。按 docs/protocol/src/test/results/handoff/audit 分提交。正式授权和 Test 边界由研究者确认。
