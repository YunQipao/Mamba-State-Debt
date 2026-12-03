# State-Debt / configs

本阶段占位目录。尚未编写实验代码、创建可运行配置或产生新结果；仅经用户批准后填充。独立项目使用独立实验 ID、环境锁、数据指纹，不写回原始 mamba。

## 后续配置字段合同（描述性，不是可执行配置）
- experiment_id: SD-阶段-日期-run；model_id/revision/tokenizer_revision；env lock；device/driver/dtype/backend；seed/dataset_split/doc_hash。
- schedule: prefix_len/gap_len/post_len; layer/head mask 原始 ID、合法 group；policy、checkpoint_epoch、log source、conv policy、replay_window、budget、risk threshold；oracle_flag。
- evaluation: first_affected_position、horizon、max_trace_bytes、warmup/repeats、accuracy tolerance；固定 threshold_version、calibration/validation/test fingerprints。
- 后续配置文件只在用户批准后创建。缺失值不能默认为已验证，full/narrow/oracle 分别记录。
