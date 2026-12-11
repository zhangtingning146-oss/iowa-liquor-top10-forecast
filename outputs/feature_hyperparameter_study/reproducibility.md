# 全面特征和超参数研究复现

起点为提交 27e03e2。读取已经验收的跨品类 Parquet 和龙舌兰原44列面板。无需重下载或重新聚合原始订单。先准备上一轮 [跨品类数据](../cross_category_study/reproducibility.md)。全部学习代码按目标月之前切片，最终评价最长到2026年10月。2025是开发验证，2026是已经多次检视的探索期。历史归档交易日期仍可能晚于实际发布可得日，复现不消除该问题。

## 运行

使用项目 .venv、根 requirements-system-study.txt、CPU、每进程一个模型线程。按品类并行时用同一研究阶段下互不重叠的品类列表。跨阶段并行应使用独立 SQLite 分片，同一分片避免多个写进程。SQLite WAL 每折提交。重复启动跳过同品类、月份及配置哈希已完成记录，保留失败状态。配置哈希不包含报告用阶段标签，随机种子纳入哈希。早期试运行的少量跨分片重复保留于本地记录，汇总指标按配置和月去重。历史预测的完整数值缓存在分片 BLOB。本轮提交表包含所有非重复配置及折级指标。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.feature_study_audit
$env:FEATURE_STUDY_SHARD = ''
& $py -m src.feature_study_search trees
$env:FEATURE_STUDY_SHARD = '_linear'
& $py -m src.feature_study_search linear
$env:FEATURE_STUDY_SHARD = '_ablation'
& $py -m src.feature_study_search ablation
$env:FEATURE_STUDY_SHARD = '_nested'
& $py -m src.feature_study_special
$env:FEATURE_STUDY_SHARD = '_rules'
& $py -m src.feature_study_rules gates 1031200 1022200 1031100
& $py -m src.feature_study_rules classifiers 1031200 1022200
& $py -m src.feature_study_rules business
& $py -m src.feature_study_calibration
& $py -m src.feature_study_replacements
$env:FEATURE_STUDY_SHARD = '_extras'
& $py -m src.feature_study_extra extras
$env:FEATURE_STUDY_SHARD = '_seeds'
& $py -m src.feature_study_extra seeds
$env:FEATURE_STUDY_SHARD = '_promotion'
& $py -m src.feature_study_report
& $py -m src.feature_study_acceptance
& $py -m src.feature_study_figures
& $py -m src.feature_study_summary
& $py -m pytest -q
```

## 评价与诊断口径

| 环节 | 口径与文件 |
|---|---|
| 44列参照 | 龙舌兰直接取历史 D 组的44个原始字段。后来的两项采购强度为独立46列 `flow` 支线。其余品类用通用40列加四项门店或强度字段配成44列，数量相同但逐字段语义不完全等价。另评估日度、门店、扩展、10/18/26列和数据驱动集合。旧排序及采购量基准见上轮报告。 |
| 相关、VIF | 用截至2024年12月的训练特征。类别供应商不转连续编号。Pearson、Spearman及去SKU、月份、双重分组均值分别做。双重去均值使用交替投影以适应不平衡面板。组内标准差降到数值误差范围时不计算相关。SVD对居中的非恒定列求秩，等价于将截距剥离。只要该列在零空间有贡献，其VIF记无穷。完整独热及显式缺失状态设计另列，不和42或43个连续字段直接相比。 |
| 确切关系 | 数值审计识别矩阵零空间和重复列，feature_formula_checks.csv 单列业务恒等式与非线性派生。原始字段有未知时先按变量类型保留。模型 Ridge 的中心编码不改写原始观测，缺失有独立坐标，树模型保留 NaN。 |
| 单列和分组消融 | 同指标、同候选和同模型重训。删一列时同时去掉该列的编码及缺失状态。成组联合删除单列可互相替代的原始和派生信息。选择器使用2024年底训练语料或指定2025开发起点。前向与后向针对特征块各最多两步。分组排列置换使用同一目标月成组打乱的序列，仅用于诊断。 |
| 搜索 | Ridge包含OLS、固定alpha、按行数系数和标准化目标反变换。Lasso/Elastic Net坐标下降最多1,200次，保存非零系数和收敛迹象。调参选择排除未收敛列。每个主树组按2、7、11月先筛选，前列到完整12个2025月比较，最终仅将入围候选带入探索。固定、优化与精简四臂另表。树随机组合与固定单参数结果分开。LightGBM的行采样设频率，叶数与深度匹配。CatBoost原生编码使用时间顺序，不用目标标签计算类别统计。 |
| 嵌套 | 对每个外层月，内层为此前6、4、2、1个月的四个历史起点，各自拟合预处理和模型。对历史2026年起点可用该时点之前已经完成的2026月，这只用于独立的动态嵌套定规。冻结2025参数与动态嵌套分表。 |
| 门控和替换 | 门控输入由真实滚动样本外回归预测构造，训练只用起点之前误差，考察窗口、阈值、正则、权重边界与变量集。Logistic用历史排名标签、平衡与惩罚，并另验历史样本外校准。阈值替换只看单月事前模型支持度，离线评价确认净新增和错误移除。门控及替换结果与通用估计器登记分开。 |
| 排名和数量 | 榜单候选六个月，真实缺席候选仍计失分。排序训练标签可以改变，最终仍用真实前十线性增益及完整榜单IDCG。小池排序重排原候选的EWM位置，组外保留，另报小池理论上限。各原始量回归输出净瓶数，排序无瓶数误差。 |
| 稳健性 | 月度误差配对、两个月循环区块重采样4,000次、删月、删SKU和删两笔最大贡献商品月。相关审计与排序探索不解释因果。2025搜索最优有挑选效应。2026反复使用且 Bootstrap 不消除选择影响。 |
| 归档 | 已有预测、模型和六项SHA-256只读检查。台账记录估计时间和含预处理评价时间。多进程墙钟重叠，逐折累计训练时间不可与人等候时间相加。单CPU/GPU对照沿用前轮的实际测试结论。 |

主要导航见 SUMMARY.txt。矩阵和图、各品类正式结果、单特征删除、完整参数台账、门控和阈值明细均在本目录。原始采购和可重建的完整预测缓存保留在 data/processed/feature_hyperparameter_study。

## 参数定义参考

- Ridge的损失由残差平方和和alpha乘系数平方和组成。将alpha设为训练行数乘固定系数，对应在每行平均损失尺度上保持同样的L2系数。[scikit-learn Ridge](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html)
- Elastic Net的残差平方和先除以两倍样本量。L1系数是alpha乘l1_ratio，L2系数是alpha乘一减l1_ratio再除以二。Lasso对应纯L1项。Ridge和Lasso的alpha不能按数值直接比较强度。[scikit-learn ElasticNet](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.ElasticNet.html)
- LightGBM中reg_lambda控制L2正则，lambdarank_truncation_level控制排序训练重点覆盖的名次深度。打开行抽样时同时设正的subsample_freq。[LightGBM 参数](https://lightgbm.readthedocs.io/en/latest/Parameters.html)
