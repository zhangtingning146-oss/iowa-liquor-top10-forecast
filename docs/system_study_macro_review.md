# 宏观数据重新筛选与复现

这一轮仅追加宏观模块。第三阶段冻结预测、11 月官方验证和首次系统实验存档仍可独立重放。默认读取 2022-07 至 2026-10 的 52 个预测目标，对每个目标使用其前一个月最后一天的 ALFRED 版本。

## 数据验收

从项目根目录运行，依赖与此前系统实验相同，curl 可用。

```powershell
$r = 'outputs/system_study_macro_review'
$d = 'data/processed/system_study_data_retry'
.venv/Scripts/python.exe -m src.system_study_macro --output $r --cache data/processed/system_study_macro/alfred_raw --latest 2026-12-06 --reuse-release-checks $r --publisher-dates "$r/publisher_release_dates.csv"
.venv/Scripts/python.exe -m src.system_study_macro_experiments --data $d --macro $r --archived outputs/system_study --output $r
.venv/Scripts/python.exe -m src.system_study_macro_digest --output $r
.venv/Scripts/python.exe -m pytest -q
```

- 各指标分别判断 52 个起点。最新版观测月数只作诊断。最大合法观测月严格小于预测月。原始 ALFRED 首次可见日期和发布机构档案日分列保存。前者以当日有记录和前一日无记录为证，后者链接至发布机构档案。报告日期取已核验的较早日期，供模型使用的数值仍来自每个截止日自己的历史版本。
- 汇率取 H.10 正常发布交易日的 MXN/USD 日报价均值。月内如有应发布但在截止版本未出现的日期，就继续查找前一个完整月。联邦假日与两处可核实的 H.10 特殊日期按公告处理，不改动真实交易日的序列。覆盖日、观测日、缺少的日和用到的月份可逐起点检查。
- 以 baseline D 已存指标作对照。Ridge、LightGBM 回归、LambdaRank 仍使用同一 24 月窗口、同一批候选和同样的真实全品类排名。预处理只拟合该折训练样本。两组交互分别取宏观值乘 `log1p(容量毫升)`、乘 `asinh(最近 3 月平均瓶数 / 50)`，与之前就业单项实验口径一致。
- 对每个合格序列单独测试水平项和水平项加交互。联合测试全部水平项、全部水平项及交互，并从后者分别移除每个序列及其全部交互。单变量配对结果同时给出相对 D 的变化和交互相对水平项的变化。移除对照以完整联合组为参照，正数表示移除后指标上升。
- `macro_paired_contrasts.csv` 的区间是同月差异的 2 个月循环分块重采样，2,500 次、种子 42。12 和 10 个月的样本较短，且有多重对照，区间用于描述稳定性。2026 年为探索性比较，11 月冻结记录未用于筛选、训练或评分。
- `macro_point_in_time.csv` 保存所有候选的 520 个审核记录。Parquet 只含通过 52/52 验证的指标。原始下载缓存保存在项目本地的 `data/processed`，历史版本地址和 SHA-256 见清单。
- 既有单就业复现实验请继续使用原 `outputs/system_study/macro_point_in_time.parquet`。新宏观文件为长表，由新的增量实验入口读取。

相关数据来源：[Iowa 州失业率停摆说明](https://www.bls.gov/news.release/archives/laus_01072026.htm)，[美国劳动力调查停摆说明](https://www.bls.gov/cps/methods/2025-federal-government-shutdown-impact-cps.htm)，[CPI 停摆说明](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)，[人口普查局零售发布日期](https://www.census.gov/retail/release_schedule.html)，[美联储 H.10 发布规则](https://www.federalreserve.gov/releases/H10/)，[2021-01-20 H.10 停报](https://www.federalreserve.gov/releases/h10/20210125/)，[2021-06-18 H.10 正常报价](https://www.federalreserve.gov/releases/h10/20210621/)。
