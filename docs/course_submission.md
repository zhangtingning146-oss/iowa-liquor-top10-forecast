# 课程提交复现与证据索引

实证基线为 `d6a7c05`。课程正式成果由原始事前龙舌兰榜单、六章 PDF 和可运行的代码包构成。代码包从此项目生成并附带精确冻结特征面板、两阶段模型、原始实际验证汇总和最终逐商品结果。

```powershell
python -m src.submission_bundle /path/to/course_code.zip
# 解压后在独立目录按包内 README 安装依赖
python -m src.submission_replay
python -m pytest -q -rs
```

| 正文内容 | 证据 |
| --- | --- |
| 交易范围和样本 | `outputs/advanced_forecasting_study/panel_provenance.csv` 和 `outputs/official_validation_2026_11/validation_manifest.json` |
| 原始事前榜单与模型配置 | `outputs/stage3/official_2026_11/manifest.json` 和同目录原始CSV |
| 原始历史基准对比 | `outputs/stage3/model_comparison.csv` 和 `monthly_metrics.csv` |
| 原始正式实际核对 | `outputs/official_validation_2026_11/prediction_vs_actual.csv` 和 `metrics.csv` |
| 原定22个月选择和概率模型 | `outputs/advanced_forecasting_study/final_22_month_model_selection.csv` 和 `probabilistic_forecast_comparison.csv` |
| 最终时序选型、置信区间和模型 | `outputs/final_research/tradeoffs_22_months.csv`、`selection_replay.csv`、`paired_block_bootstrap.csv` |
| 原始与五类回溯预测阶段 | `outputs/official_validation_2026_11` 和 `outputs/advanced_forecasting_study/retrospective_validation_2026_11` |
| 商品案例及输入敏感度 | `outputs/final_research/product_cases.csv` 和 `case_feature_sensitivity.csv` |
| 政策与文献 | `outputs/final_research/policy_sources.csv` 和 `reproducibility.md` |

独立包已在新环境进行冻结推理、冻结重训、实际榜单重新评分、原始60个历史测试折重新拟合、全部最终逐商品预测重新评分、策略重放及Bootstrap重算。容差为绝对值1e-8。保存模型与重训的最大得分误差均为4.55e-13，385款排序一致。最终重新评分覆盖2,408,094条记录和9,020个品类模型月，指标最大误差2.85e-14。独立包测试66项通过，3项依赖归档外层研究中间件的集成测试跳过。原工作区的冻结证据另行按六项校验值核对。

包内按已归档逐商品预测提供快速复现，全部原始年度交易重新下载、旧调参搜索和高级模型全量重训属于扩展运行。官方当前数据可能修订过往交易。历次原始冻结结果和验证结果保留其原始路径。
