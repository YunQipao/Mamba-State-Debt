# 数值、数据与来源验收

全部新数值在实际A100原生CUDA/Triton路径执行；没有用CPU或历史重算替代原生Step。FP32 atol=.002/rtol=.0002/relative-L2≤2e-5，梯度atol=.0002/rtol=.001/relative-L2≤.0002未放宽。继承已审核fp64_cumsum补丁与IEEE，未改安装库/旧仓库。

共享B1静态176项通过，含100% Full同步重排、物理prefix/逐步缓存、branch隔离及错误out索引负例。10个正式性能配置的整请求Graph/Eager与最终全部缓存通过；Shared各batch/宽度另与独立Native物理子模型核查128全prefill＋32步及全部cache。旧缓存污染/遗漏Conv负例由已验收历史门禁继承，不伪称本轮全部重复。

本轮新计时入口的Graph刷新地址问题在计时前修正；临时Prefill复制到图绑定cache，完整请求核验防止读旧状态。没有使用失效Graph路径的数据作为性能结果。

## BF16

|batch|宽度|128步门禁|首个logits失败步|
|---:|---:|---|---|
|1|1.0000|True|None|
|1|0.8333|False|2|
|1|0.5000|False|9|
|16|1.0000|True|None|
|16|0.8333|False|1|
|16|0.5000|False|1|

Full2/2通过，窄4/4失败；以前4步连续化控制不能外推长轨迹。未报告BF16窄性能。B16初版误用batch1 Session.feed而停止，修正接口后只补未完成B16，B1原数据保留。

## 跨块梯度

|截断层数|比较|通过/总梯度项|最大relative-L2|
|---:|---|---:|---:|
|1|one|4/4|6.6e-08|
|1|three|4/4|4.84e-07|
|1|native_vs_full_chain_fp64|4/4|5.22e-07|
|2|one|8/8|1.61e-07|
|2|three|8/8|7.33e-07|
|2|native_vs_full_chain_fp64|8/8|7.66e-07|
|4|one|16/16|1.69e-07|
|4|three|16/16|7.64e-07|

新浅层129输入检查通过，不替代旧完整24层257输入94/96失败。长度/adjoint/模型条件不同，不据此断言错误仅由深度造成，也不认定SSD初态backward有bug。动态训练保持BLOCKED；六静态训练用原生完整scan及实际权重局部FP64 VJP/LoRA合并门禁，不使用in-place推理cache反向。

## 数据、失败与来源

新28确认文档/128族/64 LAMBADA，训练/校准/验证/确认精确隔离。独立解析历史839文档指纹/8488实体键，全部角色/历史精确交集0；原fact offset在重编码后不用于真实距离，以独立distances表为准。不宣称排除近重复、词汇模板共享或预训练污染。

Null原仅1族不足，在确认前补全16探索族：Full68.75/68.75/62.5%，Null25/28.125/28.125%，三个条件均满足预设能力差值。没有按确认更换任务。

CPU汇总v1因wiki/trajectory相同ID索引冲突失败；v2增加task键，保留v1并用5项统计正负回归。Mac原4项及新增后的5项普通统计测试均通过，但模型元数据wrapper缺transformers；服务器前瞻CPU回执通过，未安装修改Mac系统环境。

来源核验状态=PASS，核验50个完整/partial目录。完整源文件从各原Git对象重建，对配置、实际执行库、权重/输入、结果seal逐项SHA；partial只做完整性复核，不补造原始Git或完成seal。详见私有integrity-v2.json与failure-ledger-v2。

科研失败保留：Random1数值拒绝、新Anchor语言恶化、所有窄模型未达Full联合质量、强记忆混合后主指标无结构增量、BF16窄/完整跨块梯度未解决。没有重复旧大规模H1/H2确认。
