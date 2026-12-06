# 复现与明细

工作目录为仓库根。以 c20631f 的上一轮数据产物为输入。本轮代码只将中间结果写入 data/processed/adaptive_inventory_study，CSV、TXT 和图写入 outputs/adaptive_inventory_study。

环境为 Python 3.13.5、DuckDB 1.4.2、pandas 2.3.3、NumPy 2.2.6、scikit-learn 1.7.2、LightGBM 4.6.0、SciPy 1.18.1、Matplotlib 3.10.8、threadpoolctl 3.8.0。风险路径和配对区块的随机种子均为42，LightGBM沿用原模型的种子，门控岭回归为确定性拟合。先按仓库 requirements.txt 安装与生成本地历史文件。缺少上一轮数据文件时，参照 [商业价值研究运行说明](../business_value_study/reproducibility.md) 恢复。

```powershell
& .venv/Scripts/python.exe -m src.adaptive_forecasts --panel data/processed/forecast_deepening_panel.parquet --business data/processed/business_value_study --output outputs/adaptive_inventory_study --cache data/processed/adaptive_inventory_study
& .venv/Scripts/python.exe -m src.adaptive_probability
& .venv/Scripts/python.exe -m src.adaptive_inventory
& .venv/Scripts/python.exe -m src.adaptive_lead
& .venv/Scripts/python.exe -m src.adaptive_evidence
& .venv/Scripts/python.exe -m src.adaptive_results
& .venv/Scripts/python.exe -m pytest -q
```

| 文件组 | 核心输入、口径与代码 |
|---|---|
| priority_product_forecast_errors.csv、priority_product_summary.csv | adaptive_evidence.error_study 用每次预测前24个月的归档真实订单聚合计算一阶朴素误差。FVA 为当月组内相对基准绝对误差的比例改善。跨月结果以月份等权平均。真实新进、退出和突变只供事后评估。 |
| product_behavior_profiles.csv、purchase_cycle_evidence.csv、purchase_event_prediction.csv | adaptive_forecasts.profiles 使用上一轮 target_daily 和 orders_day_store、已知候选和历史排名。采购概率按过去12月有事件月数估计。周期规则基于至少四个历史事件日。已超过全部历史间隔时缺乏经验支持，周期预测回退至均值。门店覆盖波动基于最近84天有交易周，使用 g2_pack 等历史规格时沿用原构造。商品名称供展示。 |
| adaptive_model_selection.csv、adaptive_forecast_comparison.csv、adaptive_paired_comparison.csv | adaptive_forecasts.adaptive_gate 与 adaptive_results.paired_stats。组内按历史绝对瓶数尺度归一，低于1用1保证用于组合权重的尺度有定义。缺乏单品误差时回退至分型或全池误差，属于权重估计规则。逐SKU选择至少3次，收缩组先验相当于6次。2024年1—6月滚动训练仅有18—23个训练标签月，2024年7月起均24个月。模型比较采用同一候选池。区间是循环两月区块配对重采样，样本量较小。 |
| probability_baseline_comparison.csv、residual_proxy_audit.csv、probability_calibration_by_cohort.csv | adaptive_probability.run。每次使用过去12个预测起点，三个模型共享抽样索引、规模标准化和残差匹配规则，但各自使用自身样本外残差。出现在同月同款优先。同月相近平均历史绝对净量为代理，规模/行为组额外限制匹配。缺失同款且禁止代理时当次冲击为零。净量为不截断的正向预测减非负退货预测。WIS用中央50%、80%区间与中位数；分位数结果存中间 Parquet。概率按固定0.1步长分箱，Log Loss将事件概率下限截在10⁻⁶。另见原研究 probabilistic_forecast_comparison.csv，当时残差长度和区间口径不同。其原始分位数另外作为 legacy_joint 投入相同库存资本试验。 |
| inventory_monthly_paths.csv、inventory_policy_comparison.csv、inventory_price_coverage.csv | adaptive_inventory.Archive 和 path。资金参考取过去三个月的正向采购日级门店SKU汇总中正金额之和的均值，合并退货的门店日金额可能仍反映部分冲销。新增采购使用事前最近730天同箱规和同容量有效单位金额，沿用 business_data.candidate_prices。无价格的候选不购买，价格缺失与未入池分开；当月候选内所有价格和箱规在这22个月均可用。标记计价沿用最后合法可知价格。平均期初到货后与期末存量金额估计月平均占用。金额加权服务率仅适用于合法价格范围。重点商品按上月前20名，瓶数和等权服务率参考全品类正采购，另有合法范围内服务率。零提前期默认无在途、退货不回库，比较25%退货恢复及各期重启。 |
| inventory_integer_constraint_comparison.csv、inventory_capital_constraint_checks.csv | adaptive_inventory.allocate、path、settle。连续分配按目标对应线性边际收益/每瓶金额排序，等权策略的代理边际收益为目标库存量倒数，同收益按商品ID排序。分段期望配置按各分位段平均超越概率排序。整瓶或整箱用可行取整及预算余款重配，是启发式可行方案；完整整数最优性未验证。价格和按历史采购额、门店数计算的事前权重均是交易口径代理。 |
| service_capital_frontier.csv、capital_at_equal_service.csv、service_at_equal_capital.csv、inventory_path_stability.csv | adaptive_inventory.summarize 和 adaptive_results.comparisons。主基准固定额度，四个服务指标各有实测Pareto前沿。同服务所需资金为试验过的额度最低值。跨月结转情景连续运行；未打乱库存月份做显著性推断。库存资金为平均在手金额，图中线段只串接离散非支配点。 |
| lead_time_sensitivity.csv、lead_time_monthly.csv、lead_time_order_events.csv | adaptive_lead.simulate。日度先收货再下单及扣减当日真实需求。七日提前期每周订货用月初点估计按14天折算，开仓含在途。一个月提前期用下单月的预测水平代理下月水平，估计在途期间消耗；在手和在途同时占额度。月度零提前期和日度零提前期的供货量一致，平均资金按各自时间粒度估计。 |
| commercial_forecast_list_example.csv、product_case_evidence.csv、final_model_recommendations.csv | adaptive_evidence.cases。2026年10月历史演示，货量和排名列用精简日度岭回归，联合区间与概率列用日度LightGBM，示例补货列来自100%固定资本EWM Q75等权连续情景。案例的订单日期、门店和最大行证据均可回查原表。优先用业务标签判断是否需人工核查。 |

已运行测试包括未来订单注入后事前集中采购事件不变、旧数据集候选构造的既有时点测试、回测权重只使用过去误差、各模型当月候选池一致、资本和整箱约束、数量守恒，以及11月预测、模型、已有数据六项SHA-256复核。汇总见 november_freeze_verification.csv。
