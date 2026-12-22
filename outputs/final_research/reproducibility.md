# 最终研究复现

输入来自上轮 [高级研究](../advanced_forecasting_study/reproducibility.md) 及其本地缓存。以 2026 年 10 月为最后一个拟合和评价月。复现输入为本地的五份自然零面板、按时间滚动的 Ridge 样本外预测、三类既有预测缓存、完整真实榜单与门店日交易缓存。原始订单、结果和两套 11 月证据均从原路径只读。上轮的 11 月回溯验证路径仅用于最后检查，实验入口不读取 11 月实际订单。

## 运行

先按上轮说明准备项目 Python 环境。研究使用 CUDA 12.8 的 PyTorch 2.9.1 做主实验，CPU 验证用原环境。以下从仓库根目录执行。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.final_research_models stat
& $py -m src.final_research_models neural 1022200 --months 2025-01
& $py -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128 --no-deps --target data/processed/final_research/cuda_vendor
$env:PYTHONPATH = (Resolve-Path 'data/processed/final_research/cuda_vendor').Path
& $py -m src.final_research_models neural --device cuda
& $py -m src.final_research_models neural 1022200 1031200 --device cuda --width 24 --history 24 --epochs 4 --months 2025-02 2025-07 2025-11
Remove-Item Env:PYTHONPATH
& $py -m src.final_research_evaluation
& $py -m src.final_research_case_drivers
& $py -m src.final_research_artifacts
& $py -m pytest -q
```

每折在新缓存中保存配置哈希、训练月份、原始模型输出以及运行日志。正式配置宽度16、12个月输入、6轮训练，种子42。有限搜索另跑宽度24、24个月输入、4轮训练，仅验证计算与敏感性，未参与最终排名。代码实现每日交易的上月共购图及月度模型。两种设备的首折速度比较仅为实机功能验证，环境版本、热身和并行条件有差异。RSS 为进程训练前后工作集，CUDA 为 PyTorch 峰值分配，耗时含相应折的训练和预测。修复前的运行失败保留在台账。

## 统一口径

- 临界集合为预测前一月真实排名6–20。两两排序准确率为正确对占所有真实顺序可识别对的比例，预测并列计半分。双方均缺席真实榜单形成的并列对不进入分母。其余排序使用净瓶数后按商品ID确定顺序。候选或真实榜单缺失项赋两榜最大长度加1。标准 Precision@10、线性 NDCG@10、准确名次、入榜召回和出榜召回同时报告。
- Ridge 基础预测来自每月只用更早数据的滚动结果。对各 SKU 的历史全市场绝对名次误差使用半衰期6月的指数均值，至少两次已观察误差，且整体向后移一期。以当期候选中可用难度的中位数为参考，其下限为1。权重为误差均值除以参考值后开平方，再截至0.5–2。缺少两次历史误差的商品取参考值，裁剪后权重为1。按临界集合权重和归一化得到 Weighted Rank MAE，训练中在每月裁剪后除以当月平均权重。普通 Rank MAE 使用同集合等权。
- LambdaRank 对照依次为固定线性标签无权重、历史排名难度加权、前月6–20名训练权重翻倍。成对 Logistic 排序比较同月候选对等权重与数量差/难度权重。权重为 sqrt(绝对瓶数差 / max(本月配对瓶数差中位数,24) + 0.25) 乘以两项历史难度权重的几何均值，裁剪到0.25–4并除以月均值。
- DeepAR 紧凑版用 GRU 的条件高斯似然拟合 asinh 净瓶数，通过历史可观测状态进行 teacher forcing。N-HiTS 紧凑版用三种池化尺度和插值结点联合拟合未来三个监督月，评价第一个月，三个标签均需早于预测月。TFT 紧凑版包含输入变量选择、门控残差、LSTM、预测月日历、历史注意力和分位损失。GNN 使用上月两个 SKU 至少共购于两家门店的余弦连接，每节点取八个邻居，权重归一化后与自身 GRU 表征合并。移除邻居输入保持网络容量作为图结构消融。
- 结构状态空间使用局部水平、阻尼趋势、两对季节旋转状态和 Kalman 协方差更新。商品与供应商部分池化以固定特征、供应商截距、商品截距和商品对前月数量的随机斜率设计为基础，分组岭惩罚对应固定方差比的高斯收缩。州级政策实验使用相同36月窗口及日度特征，逐个加入两项已知州级变动及门店规模交互，再比较联合形式。
- 2025 固定选择和动态选择均通过已完成历史折确定模型与最强简单基准。动态回放使用最近12折、半衰期3个月，不使用目标月标签挑选。22月联合选型栏目使用同一历史集合的所有验证结果。置信区间使用10,000次配对循环双月区块重采样，正值表示相对简单基准改善。短样本和历史研究复用限制外部推广。
- 预测明细在 sku_predictions.parquet，ranking_weights.csv 给出逐月逐商品历史误差和权重。案例仅用于解释观察到的预测差异。对可在所选折精确复现的案例，case_feature_sensitivity.csv 比较单个SKU的各输入组换为当月候选中位数后的输出和名次；这是模型敏感度测试，输入组之间的派生关系可能重叠。共购、门店、价格和地理特征可描述潜在采购信号，缺少供应、促销和库存字段约束现实原因的归因。

模型原理参考 [DeepAR](https://arxiv.org/abs/1704.04110)、[N-HiTS](https://arxiv.org/abs/2201.12886) 和 [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363)。监管来源集中列在 policy_sources.csv。
