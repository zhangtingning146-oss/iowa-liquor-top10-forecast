# 12 月预测准备与复现

## 当前状态

候选清单已在[排名补充与更正](../ranking_refinement/report_corrections.md)更新。下文保存准备流程和当时的名单，后续使用 [最新配置](../ranking_refinement/december_candidate_config.json)。

Iowa 完整 11 月快照的发布时间为 **2026-12-05 18:24:01，Iowa 时间**。归档 ZIP SHA-256 与正式 11 月验证记录一致。年度文件 2,243,625 行，11 月 213,861 行、30 个订单日期。独立准备库中有 19,650 条可用训练候选行、394 款 12 月候选、0 条 12 月实际订单。保留已发布的 11 月完整结果为新增训练标签。10 月输入经过独立重建，以既有系统实验矩阵逐列核对通过。

- 月初信息口径为 2026-11-30 Iowa 当日结束。此时完整 11 月交易尚未公开，不能把当月缺失当作零采购，也不能声称已复现与历史回测相同的一步 12 月预测。
- 目前的准备库适用于 11 月数据发布后的实际执行口径。若获批准，记录真实冻结时点与 2026-11-30 的订单截止，明确 12 月已开始。宏观附表分别保存 11 月末和 12 月 6 日两个历史版本及观测月份。三个候选当前均不使用宏观指标。
- `ridge_core` 是 24 月核心采购历史模型。`ridge_intensity` 在既有 D 特征上加入采购强度与集中度。`ewm_rank` 将 24 月 D 组 LambdaRank 和指数加权平均各占 50% 进行名次平均。预设基准为 EWM、近三月均值及近六月线性加权均值。完整组件配置见 `december_candidate_config.json`。三套候选均通过 394 行试运行，没有写出预测文件或模型。
- 2026 年 1–10 月是多轮探索期。12 月评估将同时对照强基准，11 月原正式预测继续保留。

## 复现实验与准备库

从项目根目录运行。原始档案仍留在本地。若复现到新的结果目录，先创建该目录，然后复制当前 `december_candidate_config.json` 或用仓库中该文件作为配置输入。月份面板与全排名缓存保存在 `data/processed`。已有准备库如需重做，使用新目录。

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'outputs/forecast_deepening'
$old = 'data/processed/system_study_data_retry'
$actual = 'data/processed/official_actuals/20261205_200159_973780/official_export.duckdb'
$macro = 'data/processed/system_study_macro/alfred_raw'
$panel = 'data/processed/forecast_deepening_panel.parquet'
$ranks = 'data/processed/forecast_deepening_rankings.parquet'
$ready = 'data/processed/forecast_december_ready'
& $py -m src.deepening_macro --cache $macro --audited outputs/system_study_macro_review --output $r
& $py -m src.deepening_orders --archive "$old/study.duckdb" --actual $actual --features "$old/features.parquet" --output $r --cache $panel
& $py -m src.deepening_models --panel $panel --output $r --cache $ranks
& $py -m src.deepening_followup --panel $panel --output $r --rankings $ranks
& $py -m src.deepening_results --output $r --rankings $ranks
& $py -m src.deepening_december_macro --as-of 2026-12-06 --cache $macro --output $r
& $py -m src.deepening_december prepare --archive "$old/study.duckdb" --actual $actual --features $panel --market outputs/system_study/market_monthly_statistics.csv --output $ready
& $py -m pytest -q
```

在用户选择正式候选前，以下命令只用于试运行。可将候选改为其他配置键。

```powershell
& $py -m src.deepening_december forecast --prepared $ready --config "$r/december_candidate_config.json" --candidate ridge_core
```

用户确认候选后，为该命令加 `--freeze --output outputs/official_prediction_2026_12`。入口要求新目录、已提交的模型代码和有效的准备数据库哈希，并记录 Git 提交、组件配置、随机种子、发布时间、订单截止、满候选榜单、前十榜单、基准与模型文件的 SHA-256。验收时应用以下命令。程序检查官方日期覆盖、分片与年度行数、12 月日期及类别完整性，结果写入独立目录。

```powershell
& $py -m src.deepening_december validate --frozen outputs/official_prediction_2026_12 --output outputs/official_validation_2026_12
```

官方来源为 [Iowa Data Hub 2026 年交易目录](https://data.iowa.gov/catalog/dataset/1263)。11 月原始冻结预测不参与 12 月候选筛选，也没有被写入或覆盖。
