# 查询仍处于缩减宽度时的记忆表现

固定同一实际输入；查询本身也变换到Reduced State，因此不是“恢复后相同当前宽度”的主历史效应。Full为始终完整路径。只列共同数值接受族，方向prefix未运行、方向gap仍BLOCKED，拒绝数量见主报告。全词表准确率、答案NLL和正确−反事实logit差均由封存主聚合导出，不增加主假设。Dormant/Oracle/历史日志成本不能省略。

|任务/写入位置|策略|族|状态|准确率/Full|答案ΔNLL|logit差变化|
|---|---|---:|---|---|---:|---:|
|color/prefix|decay_dormant|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|50/118 vs 87/118|0.540278|-0.783100|
|color/prefix|freeze_dormant|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|50/118 vs 87/118|0.540279|-0.783100|
|color/prefix|full_gap_recompute|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|52/118 vs 87/118|0.537122|-0.781555|
|color/prefix|gap_writes_only_oracle|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|50/118 vs 87/118|0.540279|-0.783100|
|color/prefix|local_exact|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|50/118 vs 87/118|0.540279|-0.783100|
|color/prefix|partial32_zero_start|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|2/118 vs 87/118|2.699302|-1.227439|
|color/prefix|zero_natural|59|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|50/118 vs 87/118|0.540279|-0.783100|
|color/gap|decay_dormant|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|73/120 vs 93/120|0.470363|-0.791730|
|color/gap|freeze_dormant|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|73/120 vs 93/120|0.470363|-0.791731|
|color/gap|full_gap_recompute|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|61/120 vs 93/120|0.553468|-0.828379|
|color/gap|gap_writes_only_oracle|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|73/120 vs 93/120|0.470363|-0.791730|
|color/gap|local_exact|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|73/120 vs 93/120|0.470363|-0.791731|
|color/gap|partial32_zero_start|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|1/120 vs 93/120|2.742718|-1.294752|
|color/gap|zero_natural|60|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|73/120 vs 93/120|0.470363|-0.791731|
|color/both|decay_dormant|64|PASS|74/128 vs 110/128|0.516755|-1.102251|
|color/both|freeze_dormant|64|PASS|74/128 vs 110/128|0.516756|-1.102251|
|color/both|full_gap_recompute|64|PASS|71/128 vs 110/128|0.503962|-1.100861|
|color/both|gap_writes_only_oracle|64|PASS|74/128 vs 110/128|0.516755|-1.102252|
|color/both|local_exact|64|PASS|74/128 vs 110/128|0.516756|-1.102252|
|color/both|partial32_zero_start|64|PASS|1/128 vs 110/128|2.993733|-1.975003|
|color/both|zero_natural|64|PASS|74/128 vs 110/128|0.516756|-1.102252|
|digit/prefix|decay_dormant|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.503379|-0.790794|
|digit/prefix|freeze_dormant|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.503379|-0.790793|
|digit/prefix|full_gap_recompute|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.489142|-0.773308|
|digit/prefix|gap_writes_only_oracle|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.503379|-0.790794|
|digit/prefix|local_exact|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.503378|-0.790793|
|digit/prefix|partial32_zero_start|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|0/98 vs 87/98|4.178909|-1.282107|
|digit/prefix|zero_natural|49|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|57/98 vs 87/98|0.503379|-0.790794|
|digit/gap|decay_dormant|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|79/108 vs 98/108|0.437074|-0.782435|
|digit/gap|freeze_dormant|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|79/108 vs 98/108|0.437074|-0.782436|
|digit/gap|full_gap_recompute|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|66/108 vs 98/108|0.481206|-0.812314|
|digit/gap|gap_writes_only_oracle|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|79/108 vs 98/108|0.437073|-0.782436|
|digit/gap|local_exact|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|79/108 vs 98/108|0.437074|-0.782436|
|digit/gap|partial32_zero_start|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|0/108 vs 98/108|4.254107|-1.407754|
|digit/gap|zero_natural|54|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|79/108 vs 98/108|0.437073|-0.782435|
|digit/both|decay_dormant|64|PASS|94/128 vs 118/128|0.409085|-1.091984|
|digit/both|freeze_dormant|64|PASS|94/128 vs 118/128|0.409085|-1.091983|
|digit/both|full_gap_recompute|64|PASS|87/128 vs 118/128|0.419770|-1.068828|
|digit/both|gap_writes_only_oracle|64|PASS|94/128 vs 118/128|0.409085|-1.091984|
|digit/both|local_exact|64|PASS|94/128 vs 118/128|0.409085|-1.091985|
|digit/both|partial32_zero_start|64|PASS|0/128 vs 118/128|4.519773|-2.226420|
|digit/both|zero_natural|64|PASS|94/128 vs 118/128|0.409084|-1.091982|
|direction/gap|decay_dormant|46|BLOCKED|37/92 vs 66/92|0.271943|-0.505829|
|direction/gap|freeze_dormant|46|BLOCKED|37/92 vs 66/92|0.271943|-0.505829|
|direction/gap|full_gap_recompute|46|BLOCKED|36/92 vs 66/92|0.282232|-0.509597|
|direction/gap|gap_writes_only_oracle|46|BLOCKED|37/92 vs 66/92|0.271943|-0.505829|
|direction/gap|local_exact|46|BLOCKED|37/92 vs 66/92|0.271943|-0.505829|
|direction/gap|partial32_zero_start|46|BLOCKED|0/92 vs 66/92|4.473256|-0.820644|
|direction/gap|zero_natural|46|BLOCKED|37/92 vs 66/92|0.271943|-0.505828|
|direction/both|decay_dormant|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|58/116 vs 94/116|0.361651|-0.695288|
|direction/both|freeze_dormant|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|58/116 vs 94/116|0.361651|-0.695288|
|direction/both|full_gap_recompute|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|56/116 vs 94/116|0.358456|-0.697360|
|direction/both|gap_writes_only_oracle|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|58/116 vs 94/116|0.361651|-0.695288|
|direction/both|local_exact|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|58/116 vs 94/116|0.361651|-0.695288|
|direction/both|partial32_zero_start|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|0/116 vs 94/116|4.653698|-1.220216|
|direction/both|zero_natural|58|CONDITIONAL_ON_NUMERIC_ACCEPTANCE|58/116 vs 94/116|0.361651|-0.695287|
