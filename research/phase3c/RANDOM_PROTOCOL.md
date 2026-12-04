# 既有分配试跑的缺失Random对照

不重复Phase4R已验收的七策略。继承同12篇旧输入、prefix512/gap128/post32、同每层head预算，新增seed734219的一套固定Random head映射。复用原驱动的分区、Dormant布局、评分与Full参考；保留独立封存Full参考以核验和旧记录逐文档一致。代码由已锁定`research-redesign/src/allocation_pilot.py`派生，仅替换策略生成与来源文件。全部旧数据，前4探索后8内部检查；单随机映射不能代表Random分布，不能宣称新确认。对比旧结果前要求input哈希、预算、Full逐token NLL与原门槛一致，不成立则停止跨运行比较。
