# State-Debt / results

本阶段占位目录。尚未编写实验代码、创建可运行配置或产生新结果；仅经用户批准后填充。独立项目使用独立实验 ID、环境锁、数据指纹，不写回原始 mamba。

后续每个 run 独立目录含 manifest、config snapshot、environment、raw、metrics、failures；建议 raw 表主键 experiment_id/model_revision/doc_id/seed/layer/head/schedule/strategy/timestep。字段：status/error、trajectory_type(F/L/A)、cache_epoch、conv_error、state_error_local/upstream/total、NLL(clean/strategy)、KL、label position、actual bytes/log bytes、projection/conv/scan/replay/switch GPU time、peak allocation；oracle 与 deployable 分开。失败、未运行、无数据标记分开。只追加；历史 raw 在原 mamba，不在此复制。最终 aggregate 必须可追溯 raw IDs。
