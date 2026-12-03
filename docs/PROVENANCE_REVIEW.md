# 来源记录复核与证据等级

## 历史记录不追溯伪造

28份旧记录的Git commit为空、dirty=False无效：tar保留macOS UID导致Git拒绝，旧记录器忽略返回码。原JSON没有回填。29份记录可逐源码SHA与兼容commit匹配，配置对象hash有效，但这只证明可归属源码，**不证明原运行HEAD/dirty、全部脚本/配置、执行环境或逐次模型加载**。旧Triton记录误取`pytorch-triton`分布，不能当实际import的Triton版本；MatMamba旧LAMBADA也缺逐行消费token hash。

原始未清理Git历史、公开历史映射和阶段1快照保留在private。新公开历史只清理了未发布旧脚本中的服务器路径，没有修改旧研究仓库、没有push或force push。兼容source commit是复现入口，不是补造的原HEAD。

历史数字仍按其来源限制保存；不为了补一个不可能追溯的HEAD重复全部可信实验。新独立数值/梯度/记忆证据必须采用完整prospective记录。

## 当前prospective记录

`review_provenance.capture`在模型执行前读取真实HEAD，逐一比较Git对象与所有关键src/tests/scripts/configs/docs，发现未跟踪/未提交关键文件即停；不以忽略输出目录的“看起来干净”替代源码核查。

记录包括：

- 配置对象、配置文件、实际argv、执行resume选项；另设排除调度标志的固定protocol hash，避免以虚假resume=False掩盖实际重启。
- 全部关键文件SHA；包分布版本与真正加载的Torch/Triton版本分别记录。
- 实际Mamba关键源码、Torch/Triton入口源码与版本、conv CUDA二进制及forward函数绑定；未逐一哈希libtorch/所有编译器与驱动so，不宣传为全容器或可信执行证明；CPU数据审查明确不查询CUDA，不伪装模型实验。
- 消费的冻结token输入/manifest/selection、新校准及其证明、模型配置与权重、tokenizer文件的实际SHA。
- 每条预测原子落盘，再生成完整JSONL、summary与seal；中断只补缺失样例，相同HEAD/源码/输入/协议才允许续跑。

`verify_review_run.py`使用**该次记录的commit**重建已跟踪的配置/代码；不能拿后来修改的checkout文件误判旧run。外部数据、模型与tokenizer则需对实际文件核对。seal要求完整文件集合，无漏列或额外结果文件，并验证生成器输出文件SHA。

## 已知标签问题与适用边界

`review-model-v1`旧provenance环境profile字段误标official，但它原始记录的active bindings明确为补丁三函数，且关键代码、库、模型、输入和seal完整。原件不改，复核以原始绑定识别实际fp64_cumsum；新记录直接派生effective profile，并另存declared environment，避免二者混淆。

算子审计是同进程多profile对照，入口绑定快照只代表入口；每条case的profile和已提交的绑定切换代码共同说明执行路径。不能把入口official字段误读为所有case都是official。完整模型与正式质量单profile运行必须有一致的实际绑定。

这些是可审查的运行来源与完整性记录，不是可信执行硬件或对任意恶意环境的证明。它们不替代数值oracle、数据语义检查、负对照及方法边界说明。最终报告会区分“来源对象/文件校验通过”和“某个科学指标通过”，不将文件完整性当成模型正确性的证据。

最终CPU审计另记录审计器当前Git、脚本及metadata helper SHA、实际Python版本；独立统计审计还记录NumPy版本/入口SHA。它们只证明本次新审计执行，不追溯补写原实验来源。公开安全审计不保存可能含私有参数的完整argv，只记录规则数量与经核对的审计源码。
