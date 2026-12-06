# 排名评价与上一阶段更正

## 模型选择口径

| 问题 | 可核查结果 |
|---|---|
| 上一阶段 2025 年完整 12 月验证的全配置选择 | 门店覆盖 LambdaRank、扩展窗口，`lgb_rank/stores/standard/expanding`。Precision@10 0.84167，NDCG@10 0.92419。2026 年探索 0.85000、0.92192，NDCG 低于 EWM 0.92361。月度胜平负 6/0/4，配对区间含零。 |
| 上一阶段 2025 年岭回归族内部选择 | 24 月采购强度岭回归 `ridge/intensity/standard/24`，Precision@10 0.84167，NDCG@10 0.92023。2026 年探索为 0.83000、0.92006。 |
| 上一阶段 2026 年探索事后最大 NDCG | `lgb_rank/without_activity/standard/24`，Precision@10 0.86000，NDCG@10 0.93165。它不是上面两个选择。 |
| 本轮同口径专项消融 | 增强 LambdaRank 去除无定义字段与状态位后，2026 年探索为 Precision 0.86000、NDCG 约 0.93312。该值属于曝光过的探索月。 |
| 本轮正式建议 | EWM＋LambdaRank、自然零值流量岭回归、2025 年验证选出的门店覆盖 LambdaRank。尚未选择主模型。 |

数据入口为 `report_model_selection_evidence.csv`、`final_candidate_comparison.csv` 和上一阶段 `../forecast_deepening/model_selection_evidence.csv`。修正上一阶段把全配置选择和岭回归族选择混写的表述。

## 指标和数据处理

- 真实榜单使用历史全品类净瓶数、金额及商品编号的正式排序规则。A 方法的零值指零排名积分。B 方法的 N+1 指人为定义的榜外评分，以每个真实月份的榜单规模计算。两者都不创建真实历史名次。EWM 两侧采用相同 12 月窗口和三个月半衰期。
- 准确名次以十个名次为分母。第一名、前三成员、前五成员和前三准确名次另列。误差不超过 1 或 2 名按全部真实前十商品计算。漏出预测前十却仍在全候选榜单的商品使用其完整预测名次。
- 完整榜单误差的候选遗漏罚为预测候选数＋1。截断版先将该预测名次及高于 11 的预测名次封顶至 11。共同入榜 MAE 单列，按月计算后等权平均。共同数少于三时 Spearman 留空。新入榜平均位置为各有新入榜月份的平均，个别候选外商品按同一规则罚；逐商品名次见 `rank_position_evidence.csv`。
- 总命中是留榜与新入榜命中之和。留榜、新入榜及退出分母均来自全品类。没有预测新入榜商品时，预测精确率无定义。退出识别指上月前十、本月真实退出且不在本月预测前十。对上月延续的净命中增益是同月绝对席位差。
- 真实订单是原始观测。门店数、收入及市场份额属于聚合或派生值。完整月份无正向采购时，具有自然零值的数量可以记零。均值、占比或 HHI 分母不存在时，零是由指示位区分的模型状态。表中明确列出了状态与定义域内的真实零，例如定义域内有 1,993 行采购量标准差为零。核心岭回归没有均值、中位数填补。以前的冻结岭回归仍保留原来的预处理规则。transformed_state_audit.csv 记录了各折实际变换后的状态数值。以 2025-01 为例，采购强度岭回归的单店均值状态从输入 0 变换为约 −0.236，树模型直接读入 0，且两者均纳入对应状态位。
- 月度配对置信区间用 2 月循环区块、2,500 次重采样。多配置比较和 2026 年探索性质限制解释。

## 已确认课程要求与待取得材料

已复核对话中的课程说明、当前所附任务书、README、项目文档和现有附件目录。已确认使用 Iowa 官方数据，以完整品类净采购瓶数定义月度前十，用 Precision@10 和 NDCG@10 作核心指标，并依照本轮作业补充具体名次和强基准对照。当前材料没有教师发布的独立原始作业说明或评分细则。若课程提交还要求教师原文，所缺文件为教师原始任务书、评分表及交付规范，例如正文结构、篇幅、必交技术方法、评分权重。

## 复现与 12 月

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'outputs/ranking_refinement'
$p = 'data/processed/forecast_deepening_panel.parquet'
$full = 'data/processed/forecast_deepening_rankings.parquet'
& $py -m src.ranking_refinement --panel $p --rankings $full --output $r
& $py -m src.ranking_refinement_results --panel $p --output $r
& $py -m pytest -q
& $py -m src.deepening_december forecast --prepared data/processed/forecast_december_ready --config "$r/december_candidate_config.json" --candidate ewm_rank
```

上一行仅做试运行。候选切换可使用 `ridge_flow` 或 `rank_stores_expanding`。待用户确认后才调用原冻结入口。三月标准化历史排名值得保留为研究对照，现有证据不足以替换 12 月的采购量基准。完整数据只对 2025 验证、2026 年 1–10 月探索和已存档的 11 月真实榜单分别使用。本轮没有重跑任何 11 月事后模型。
