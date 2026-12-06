# 独立系统实验复现说明

在已有项目根目录使用 Python 3.13.5。原始 2022–2026 归档 DuckDB、第三阶段面板和正式验证下载的 DuckDB 是本地输入。新建输出目录使用不同名称。运行入口不会读取当前商品目录或生成新的正式预测。

## 下载与验收

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-system-study.txt
New-Item -ItemType Directory -Path data/processed/system_study_inputs -Force
curl.exe -fL -o data/processed/system_study_inputs/ym2021.zip https://idh-be.iowa.gov/api/v1/datasets/1258/rows.csv
curl.exe -fL -o data/processed/system_study_inputs/ym2021_metadata.json https://idh-be.iowa.gov/api/v1/datasets/1258
$actual = 'data/processed/official_actuals/20261205_200159_973780/official_export.duckdb'
$data = 'data/processed/system_study_replay'
$macro = 'data/processed/system_study_macro_replay'
$result = 'outputs/system_study_replay'
.venv/Scripts/python.exe -m src.system_study_data --output $data --archive data/processed/system_study_inputs/ym2021.zip --metadata data/processed/system_study_inputs/ym2021_metadata.json --actual $actual
```

下载接口可能返回截断流或在归档后修订。比较本次存档的清单和 SHA-256。复现原数值时优先使用校验通过的本地归档 `2021_csv_retry.zip`。已验收清单的原 ZIP 有 5 个文件，末分片在多重集合对照下无新记录，保留该事实作为采集异常。最终字段使用显式分片清单和严格转换。

## 实验与检查

要复现表内同样的宏观输入，直接复制已提交的 52 行 Parquet。独立重新取得宏观数据时再运行 ALFRED 的两个 scripts。ALFRED 原始 CSV 按 vintage 缓存在本地，日期探测证据与哈希随本次实验提交。

```powershell
Copy-Item outputs/system_study/macro_point_in_time.parquet $data
.venv/Scripts/python.exe -m src.system_study_models --data $data --output $result
.venv/Scripts/python.exe -m src.system_study_checks --data $data --output $result
.venv/Scripts/python.exe -m src.system_study_selection --results $result --output $result
.venv/Scripts/python.exe -m src.system_study_imputation --data $data --output $result
.venv/Scripts/python.exe -m src.system_study_perturb --data $data --output data/processed/system_study_injection_replay --actual $actual
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.system_study_macro --output $macro
.venv/Scripts/python.exe -m src.system_study_release_dates --macro $macro
```

交易特征以归档记录的订单日期过滤。ALFRED 使用每轮前一月末 vintage 与实际观测月。首次可见日期另查前日及当日版本，历史修订通过当时的数值版本自然隔离。矩阵检查复刻旧 52 个月 Ridge 编码规则，并对新方案使用 2026-10 折的合法编码器做数值验收。避免将转换所有行误读为使用所有行拟合。

模型使用 CPU 及种子 42。排序训练按月分组。线性标准化及供应商编码每轮仅在训练样本拟合，未知类别置全零 one-hot 状态。主指标均对完整真实榜单。绝对排名误差另外报告命中商品与截尾榜单版本，截尾版本将真实排名缺失或超过 10 记为 11。瓶数 MAE/RMSE 只比较以瓶数为单位的输出，按候选池计算，月份之间等权。模型家族与复杂度为固定预设，嵌套选择仅使用先前可完整比较的验证月份，2026 折所有配置均按历史探索解释。

默认输出包括图、实测输入审计、特征质量、模型逐月结果、前十预测明细、窗口与分组比较。发行时使用快照验证单独的正式结果。第三阶段冻结文件、模型和历史数据应与原 manifest 的六个校验值一致。
