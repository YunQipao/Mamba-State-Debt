# 独立记忆路径扩展：任务依赖与反例

本扩展在主NLP结果之后、全新64族预测之前单独前瞻登记；不是原主检验的重标记，不用于重选Head/基。三任务均完整64/64族，384个实际输入；Full未筛选能力颜色92/128、数字112/128、方向74/128。所有Native及same-local门禁通过。全词表准确率，两个标签交换版本为一个统计单位。

42个相对Full槽位/指标、18个路径准确率主对比在本扩展内分别校正；不与自然语言主族合并FWER，也不是静态非劣性确认。

|任务|路径|恢复策略|正确/128|答案ΔNLL|准确率差pp与同时区间|logit差变化|
|---|---|---|---:|---:|---|---:|
|color|head-joint|zero_natural|77|0.82276|-11.72 [-30.47,+6.29]|-0.95710|
|color|head-joint|local_exact|112|0.04025|+15.62 [+1.56,+29.69]|-0.20536|
|color|stateonly-joint|zero_natural|74|0.74979|-14.06 [-35.19,+6.25]|-0.94876|
|color|stateonly-joint|local_exact|108|-0.08200|+12.50 [+0.78,+24.26]|0.05675|
|color|head-gradient|zero_natural|27|1.75939|-50.78 [-67.19,-34.34]|-1.23869|
|color|head-gradient|local_exact|59|0.42940|-25.78 [-43.79,-6.25]|-0.83545|
|color|stateonly-gradient|zero_natural|32|1.74780|-46.88 [-62.50,-29.69]|-1.23927|
|color|stateonly-gradient|local_exact|67|0.47625|-19.53 [-40.62,+2.38]|-0.83199|
|color|bass96|zero_natural|68|0.37887|-18.75 [-32.03,-7.03]|-0.64420|
|color|bass96|local_exact|99|-0.08015|+5.47 [-0.78,+13.32]|0.11328|
|color|coordinate96|zero_natural|59|0.47165|-25.78 [-39.84,-12.50]|-0.71165|
|color|coordinate96|local_exact|97|-0.07128|+3.91 [-3.12,+11.72]|0.10039|
|color|full-noD|zero_natural|82|0.13549|-7.81 [-17.19,+0.82]|-0.26082|
|color|full-noD|local_exact|82|0.13549|-7.81 [-17.19,+0.82]|-0.26082|
|digit|head-joint|zero_natural|60|1.01956|-40.62 [-57.81,-24.22]|-1.10223|
|digit|head-joint|local_exact|83|0.41374|-22.66 [-38.28,-6.25]|-0.46932|
|digit|stateonly-joint|zero_natural|68|0.74724|-34.38 [-52.34,-16.41]|-1.01142|
|digit|stateonly-joint|local_exact|116|0.07595|+3.12 [-7.81,+15.66]|-0.04090|
|digit|head-gradient|zero_natural|6|3.31584|-82.81 [-93.75,-70.31]|-1.37667|
|digit|head-gradient|local_exact|69|0.61147|-33.59 [-50.78,-16.41]|-0.92941|
|digit|stateonly-gradient|zero_natural|10|3.27866|-79.69 [-91.44,-66.41]|-1.37639|
|digit|stateonly-gradient|local_exact|89|0.58729|-17.97 [-32.03,-4.69]|-0.87400|
|digit|bass96|zero_natural|98|0.36043|-10.94 [-21.13,-3.12]|-0.69311|
|digit|bass96|local_exact|113|-0.05662|+0.78 [-3.91,+5.47]|0.10713|
|digit|coordinate96|zero_natural|78|0.45238|-26.56 [-39.84,-14.02]|-0.74177|
|digit|coordinate96|local_exact|113|-0.00757|+0.78 [-3.91,+5.47]|0.00971|
|digit|full-noD|zero_natural|108|0.19126|-3.12 [-10.16,+2.34]|-0.37654|
|digit|full-noD|local_exact|108|0.19126|-3.12 [-10.16,+2.34]|-0.37654|
|direction|head-joint|zero_natural|59|0.28323|-11.72 [-33.59,+10.98]|-0.40873|
|direction|head-joint|local_exact|101|0.01651|+21.09 [+3.09,+40.62]|-0.07721|
|direction|stateonly-joint|zero_natural|68|0.26009|-4.69 [-28.12,+18.75]|-0.41674|
|direction|stateonly-joint|local_exact|112|-0.07723|+29.69 [+11.72,+47.66]|0.06700|
|direction|head-gradient|zero_natural|1|3.21243|-57.03 [-73.44,-40.62]|-0.73745|
|direction|head-gradient|local_exact|48|0.41069|-20.31 [-35.98,-2.34]|-0.47256|
|direction|stateonly-gradient|zero_natural|0|3.33850|-57.81 [-73.44,-41.41]|-0.73735|
|direction|stateonly-gradient|local_exact|49|0.53034|-19.53 [-35.94,-1.56]|-0.46648|
|direction|bass96|zero_natural|52|0.25717|-17.19 [-29.69,-7.03]|-0.42842|
|direction|bass96|local_exact|82|-0.03241|+6.25 [-1.56,+14.84]|0.06418|
|direction|coordinate96|zero_natural|54|0.27466|-15.62 [-28.12,-4.69]|-0.42460|
|direction|coordinate96|local_exact|80|-0.02033|+4.69 [-4.69,+14.06]|0.00991|
|direction|full-noD|zero_natural|72|0.06180|-1.56 [-11.76,+7.85]|-0.13845|
|direction|full-noD|local_exact|72|0.06180|-1.56 [-11.76,+7.85]|-0.13845|

|任务|预定对比|策略|准确率差pp及校正区间|
|---|---|---|---|
|color|joint_path|zero_natural|-2.34 [-12.50,+7.03]|
|color|joint_path|local_exact|-3.12 [-12.50,+7.03]|
|color|gradient_path|zero_natural|+3.91 [-1.56,+10.24]|
|color|gradient_path|local_exact|+6.25 [-8.59,+19.53]|
|color|state_axis|zero_natural|+4.69 [-15.62,+25.09]|
|color|state_axis|local_exact|+7.03 [-0.78,+16.41]|
|digit|joint_path|zero_natural|+6.25 [-3.12,+15.62]|
|digit|joint_path|local_exact|+25.78 [+14.84,+36.72]|
|digit|gradient_path|zero_natural|+3.12 [+0.00,+8.59]|
|digit|gradient_path|local_exact|+15.62 [+2.34,+30.47]|
|digit|state_axis|zero_natural|-23.44 [-42.19,-4.69]|
|digit|state_axis|local_exact|+2.34 [-7.90,+14.06]|
|direction|joint_path|zero_natural|+7.03 [-2.34,+16.41]|
|direction|joint_path|local_exact|+8.59 [-1.56,+18.75]|
|direction|gradient_path|zero_natural|-0.78 [-3.91,+0.00]|
|direction|gradient_path|local_exact|+0.78 [-5.56,+7.03]|
|direction|state_axis|zero_natural|+12.50 [-7.81,+32.81]|
|direction|state_axis|local_exact|+23.44 [+7.81,+39.06]|

joint_path/gradient_path为state-only减普通Head；state_axis为state-only Joint减BASS96。相同恢复后Full宽度、固定实际Token历史。

数字Local条件下，Joint路径保护+25.78pp、校正区间[14.84,36.72]pp，超过5pp；Gradient为+15.63pp，[2.34,30.47]pp，统计正向但没有确认下界超过5pp。颜色/方向的对应路径对比区间跨零，不能宣称跨所有记忆任务普遍受益。

重要反例：数字Zero条件下state-only Joint比BASS低23.44pp（区间[-42.19,-4.69]pp）；方向Local则state-only Joint比BASS高23.44pp（[7.81,39.06]pp）。因此BASS96在普通语言轨迹上更小的损失，不等于所有查询记忆上都优于Head-state-only；路径保护也不等于消除局部历史信息缺失。Full反事实不是每道题的最优答案上界。

此处Local是收费的独立局部输入重放，未实现廉价部署收益；gap期间真实NLL在私有逐行数据中完整保留，路径的总权重/缓存布局见case-contracts.json。该扩展没有370M记忆复制，不外推跨规模的通用记忆定律。

聚合SHA256：`02c5d24bde117cbb06175aac6d9a8fd4796c1ff205547410f614b08227d98d6f`。
