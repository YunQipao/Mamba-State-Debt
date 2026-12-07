"""Report all separately registered memory-path extension contrasts, including counterexamples."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=ROOT/'results/phase3h/path-analysis-v1/analysis.json';a=json.loads(p.read_text());lines=['# 独立记忆路径扩展：任务依赖与反例','','本扩展在主NLP结果之后、全新64族预测之前单独前瞻登记；不是原主检验的重标记，不用于重选Head/基。三任务均完整64/64族，384个实际输入；Full未筛选能力颜色92/128、数字112/128、方向74/128。所有Native及same-local门禁通过。全词表准确率，两个标签交换版本为一个统计单位。','','42个相对Full槽位/指标、18个路径准确率主对比在本扩展内分别校正；不与自然语言主族合并FWER，也不是静态非劣性确认。','','|任务|路径|恢复策略|正确/128|答案ΔNLL|准确率差pp与同时区间|logit差变化|','|---|---|---|---:|---:|---|---:|']
 for r in a['cells']:
  e=r['delta_accuracy'];lines.append(f"|{r['task']}|{r['case']}|{r['strategy']}|{r['correct']}|{r['delta_answer_nll']['mean']:.5f}|{100*e['mean']:+.2f} [{100*e['ci'][0]:+.2f},{100*e['ci'][1]:+.2f}]|{r['delta_logit_margin']['mean']:.5f}|")
 lines += ['','|任务|预定对比|策略|准确率差pp及校正区间|','|---|---|---|---|']
 for r in a['contrasts']:
  e=r['effect'];lines.append(f"|{r['task']}|{r['contrast']}|{r['strategy']}|{100*e['mean']:+.2f} [{100*e['ci'][0]:+.2f},{100*e['ci'][1]:+.2f}]|")
 lines += ['','joint_path/gradient_path为state-only减普通Head；state_axis为state-only Joint减BASS96。相同恢复后Full宽度、固定实际Token历史。','','数字Local条件下，Joint路径保护+25.78pp、校正区间[14.84,36.72]pp，超过5pp；Gradient为+15.63pp，[2.34,30.47]pp，统计正向但没有确认下界超过5pp。颜色/方向的对应路径对比区间跨零，不能宣称跨所有记忆任务普遍受益。','','重要反例：数字Zero条件下state-only Joint比BASS低23.44pp（区间[-42.19,-4.69]pp）；方向Local则state-only Joint比BASS高23.44pp（[7.81,39.06]pp）。因此BASS96在普通语言轨迹上更小的损失，不等于所有查询记忆上都优于Head-state-only；路径保护也不等于消除局部历史信息缺失。Full反事实不是每道题的最优答案上界。','','此处Local是收费的独立局部输入重放，未实现廉价部署收益；gap期间真实NLL在私有逐行数据中完整保留，路径的总权重/缓存布局见case-contracts.json。该扩展没有370M记忆复制，不外推跨规模的通用记忆定律。','','聚合SHA256：`'+hashlib.sha256(p.read_bytes()).hexdigest()+'`。'];(ROOT/'research/phase3h/PATH_MEMORY_RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
