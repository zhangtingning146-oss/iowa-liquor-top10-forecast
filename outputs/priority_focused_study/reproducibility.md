# 重点商品专项研究复现说明

本轮基于 e0082a0，从仓库根目录运行。研究时钟核对为北京时间2026年12月7日01:07，结果只用订单覆盖截至2026年10月31日的归档，滚动起点最晚为2026年10月。11月冻结产物仅用于读哈希，12月正式预测需要另行确认。

运行环境为此前仓库 .venv，Python 3.13.5，pandas 2.3.3，NumPy 2.2.6，LightGBM 4.6.0，scikit-learn 1.7.2，DuckDB 1.4.2，Matplotlib 3.10.8，重采样和树模型种子42。使用仓库 requirements.txt。已有数据和上轮样本外缓存的重现方法见 [上一轮运行说明](../adaptive_inventory_study/reproducibility.md)。

```powershell
& .venv/Scripts/python.exe -m src.priority_focused_models
& .venv/Scripts/python.exe -m src.priority_focused_report
& .venv/Scripts/python.exe -m pytest -q
```

| 主题 | 输入、定义及输出 |
|---|---|
| 候选范围 | priority_focused_data.load 读取 data/processed/forecast_deepening_panel.parquet、business_value_study/fine.parquet、target_daily.parquet、prices.parquet，按起点从 full_category_item_ranks.csv 截断过去名次。原池由上轮六个月活跃规则产生。pools 只使用事前名次、采购和门店信号。各小池另以全品类历史真实前十报告理论上限。完整明细见 candidate_pool_definitions.csv、candidate_pool_coverage.csv、candidate_pool_monthly.csv 及 candidate_pool_missed_products.csv。 |
| 训练对照 | priority_focused_models.run 复用 e0082a0 的 points.parquet 作为历史滚动基准，与新加权和专项模型匹配。上轮在 extended 特征上已测试标签权重、排序相关度以及两阶段分类重排，参考前期 forecast_deepening/objective_comparison.csv 和 two_stage_oof_cutoffs.csv。此次相关度匹配检查采用最终无未定义状态增强配方，和旧扩展特征不同。无权重增强LambdaRank同配方复现确认。 |
| 样本权重及模型 | emphasis、recipe 记录默认权重1和各倍率。训练满月后才使用实际标签。尺度取该商品起点前最多24个完整月的历史相邻月差；规模均值为近12月绝对净量。逆尺度乘数为该折正分母的中位数除以本样本正分母，并按该折乘数95分位封顶，未定义按独立单位权重处理。最后把总权重调为训练行数。标准化、编码均拟合于该训练折或专项子样本。固定36月结果在早期仅有30–35月，另表报告实际满36月的共同日期。窗口、训练样本及每折权重见 experiment_configurations.csv、training_weight_definitions.csv、training_fold_audit.csv 和 training_window_sensitivity.csv。 |
| 专项拼接 | 回归同瓶数拼接，其他候选沿用EWM。lambda 专项把所选SKU重新分配至它们原先在EWM中的位置，组外名次保持，保存 rank_score。带 restricted 前缀仅用于缩池诊断。双头路由用历史排名分配模型，无强制前五成员。预测模型在封闭的22个月执行。完整组别排序和命中明细见 monthly_experiment_metrics.csv、top20_predictions.csv、priority_specialist_comparison.csv。完整候选排序和分数在本地生成 data/processed/priority_focused_study/predictions.parquet。 |
| 误差与稳健性 | priority_focused_metrics.error_metrics 分三种相对比例，输出每月、池化及商品历史尺度结果。各商品月相对FVA只在基准误差大于零时定义，极小非零误差导致该均值敏感。两月循环区块采用4,000次、同月配对；另报告逐月及逐SKU剔除、两处绝对影响最大商品月同时剔除。重采样自身不能把探索结果转成验证结果。输出 priority_error_robustness.csv、priority_monthly_paired_comparison.csv、leave_one_month_out_sensitivity.csv、priority_leave_sku_out.csv 和 commercial_priority_metrics.csv。 |
| 榜单替换 | priority_replacements.pair_examples 从三个现有同瓶数模型均值前20里选最多8个基础榜外挑战者，对基础榜第6–10名形成固定候选配对。阈值为三模型平均预测差除以被替换商品 EWM 量（分母至少24）超过0.12；一致规则需三个模型同向且超过0.06；不确定性规则以过去一年真实样本外绝对误差合成的尺度为分母且超过0.5，该尺度不代表标准误。配对分类器用过去12个月的历史样本外配对，按预期净命中超过0.15入选。第5个上限涵盖所有五个可替换位置。替换后维持其余槽位。完整重排对照见 ranking_model_comparison.csv。替换交易证据见 ranking_replacement_evidence.csv。 |
| 冻结与案例 | priority_focused_report.verify_artifacts 检查候选、时序、单位、真实全榜和替换明细。六项冻结哈希从原 manifest 实算写入 november_freeze_verification.csv。case_evidence 保留事前门店、价格和订单历史与事后事件。表内模型分数前缀 score_lambda 以名次评价，其余指定回归模型为实际瓶数单位。 |

候选池覆盖和临界商品月度误差图分别为 candidate_coverage_frontier.png 和 boundary_monthly_fva.png。主研究结论集中在 SUMMARY.txt，推荐与对照的用途记录于 final_model_recommendations.csv。
