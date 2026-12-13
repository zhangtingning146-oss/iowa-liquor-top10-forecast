# 高级预测研究复现

本轮从 7203572 继续。纯龙舌兰是原课程品类。其他四个品类用于方法的跨品类扩展。未下载新的 Iowa 订单。本轮按归档交易日期限制到 2026-10-31，政府历史发布延迟或事后修订仍可能影响历史可得性。2025年和2026年1至10月的22个月共同进入历史验证与选型。

## 运行顺序

准备上轮跨品类本地缓存及只读交易归档。参见 [跨品类复现说明](../cross_category_study/reproducibility.md)。安装根目录 requirements-system-study.txt 和 requirements-advanced-study.txt。县级普查表随本目录发布。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -m src.advanced_forecast_data
& $py -m src.advanced_forecast_models
& $py -m src.advanced_forecast_extra
& $py -m src.advanced_forecast_extra --prior-baselines
& $py -m src.advanced_forecast_audit
& $py -m pytest -q
& $py -m src.advanced_forecast_report summarize
& $py -m src.advanced_forecast_report freeze
& $py -m src.advanced_forecast_validate
& $py -m src.advanced_forecast_cases
& $py -m src.advanced_forecast_summary
& $py -m src.advanced_forecast_figures
```

模型命令可传互不重叠的品类代码并行。每个品类月将逐商品明细写入本地 Parquet，再写入已完成的 CSV。续跑跳过两份文件均存在的月份。若更改配置或代码，使用新的本地缓存目录并保留先前证据。每个结果附配置哈希、训练月份、训练行数、估计时间及失败信息。命令会保留历史候选池的原规格商品编号。正式回溯文件和模型哈希保存后，独立验证命令才读取已核验的11月导出。原预测、模型、原验证表和校验值均只读。复跑冻结或验证应使用新的输出路径，原冻结目录存在时程序拒绝覆盖。

## 方法及口径

| 方面 | 研究口径 |
|---|---|
| 候选与面板 | 前六个月出现过的商品组成所有模型共同候选。近六个月候选规则沿用既有审计及[历史窗口敏感性](../feature_hyperparameter_study/candidate_window_sensitivity.csv)。全市场真实榜单不限制到候选池。跨品类面板按商品唯一标识做合并，价格进一步匹配箱规和容量。 |
| 自然零 | 计算月度滞后和连续序列时，完整月份、商品已知且无采购记录时赋自然零采购量。月度历史未开始和商品首次出现以前保留未知。真实观察净零与负量保留。排名赋已知无记录商品当月活跃商品数加1，且保留缺席标志。用于朴素法的固定零向量和生产特征历史状态分别记录。 |
| 区域、门店、关联 | 用正向采购瓶数计算区域集中与规模。地理字段直接来自当时交易行。县覆盖、市场份额、县级平均排序、新增退出县、同期县增长均由上月及更早订单构造。门店规模、频率、品类广度及波动只用此前六个月，全州采购量前10%的门店作为大店。购买商品之共同门店与同供应商、规格份额是解释性关联。品牌字段未在这些官方订单中稳定提供，未按产品名猜测。 |
| 人口及其他外部变量 | 99个县的 2020年普查合计3,190,369人。使用首次发布已早于最早监督训练月份的普查值，按商品上月各县正向采购权重加权。其他变量的来源和挡下原因见 external_variable_availability.csv。 |
| 价格 | 仅正采购数量及金额，按同商品、箱规、容量计算实际交易金额除以瓶数。按月取中位，向后计算最近可用价、3/6/12月均值、加权价和变动。same_spec_price_audit.csv列出与官方零售价字段相差不超过2美分的记录数。缺未知价保持未知。 |
| 类别 | 编码对象是供应商，比较原频数5、无合并、频数15、比例1%、稀疏矩阵和历史统计。统计编码以月份为组，当前标签月整月排除，未知供应商保持独立映射。CatBoost主对照分别是外部独热及其原生名义独热。初始内部CTR方案对同月较早行可能使用标签，已明确从选型中排除。保留该试跑诊断和实际耗时。 |
| 残差 | EWM、同比及季节混合均为逐原点先验预测。Ridge修正的基础预测由单独滚动训练获得，任何用于训练残差的基模型只看本月以前。绝对量、规模标准化和相对残差统一以0.7收缩回到瓶数量纲，FVA相对季节混合基准。 |
| 动态及序列 | 比较阻尼 Holt、简化固定方差 Kalman、季节残差AR、Croston系列和训练样本按时间减权。分层方案用岭回归固定部分加供应商/商品收缩截距与商品收缩斜率，属于简化部分池化。神经方法为月度12/24步 GRU 与轻量时间/通道 Mixer，包含已知状态和近期是否出现。层大小和10轮训练事前固定，未从目标月选择早停。每折曲线、种子与计时保留。 |
| 排序训练与评价 | LambdaRank合法离散等级最多30，指数增益为单独对照。RankNet式配对在同月训练集合内，对事前临界区或真实训练标签买量差加权。真实评价按净采购量及ID处理相同值，NDCG@10增益固定为10至1。候选或真实榜单中缺席时统一赋值为两榜中较长长度加1。Kendall tau-b保留该并列，Rank MAE按历史与事后子集分别计算，历史难度仅使用过去的滚动样本外预测，幅度由统一约束控制。 |
| 概率与选型 | 经验残差与LGB分位估计按各候选生成400种场景，场景内取前10。各候选概率总和为10，独立抽样近似未显式估计同月商品残差依赖。用历史6至20名Brier选择概率模型。成员选择Precision、排序选择NDCG、瓶数选择历史Top5 MAE，共用22个月，保留每年、逐月及与同任务朴素基准比较。没有接触11月真实数据进行选型。 |
| 区间解释 | 双月区块Bootstrap保留邻近月份关系，用于描述短历史的逐月配对变化，不能校正所有参数搜索偏差。案例按事后误差贡献排序，同时保存所有月度预测指标。 |

普查首次发布和人口来源见 [美国人口普查局](https://cdn.www.census.gov/newsroom/press-kits/2021/2020-census-redistricting.html) 及 [Iowa Secretary of State 县人口表](https://sos.iowa.gov/elections/pdf/2020census/counties.pdf)。

回溯清单生成后，验证器的SQL字段别名做了语法修正，验证清单单独记录了验证器哈希。此次修正不改变冻结的模型或预测清单。

完整候选预测、训练矩阵、模型与神经曲线在本地 data/processed/advanced_forecasting_study。分品类中间 CSV 只在本地保留，GitHub 汇总在 monthly_validation.csv。GitHub 保存可读的逐月指标、关键商品、所有回溯候选清单、实际验证及清单哈希。RTX 4060 已识别，测试用的 PyTorch 为 CPU 构建。本轮未测 GPU 加速或使用来源不明的预训练模型。
