# 学术及实现依据

- Hyndman 和 Athanasopoulos，《Forecasting: Principles and Practice》第三版。滚动起点按时序训练，并在完整相同的预测月份比较。简单组合的表现取决于成员是否互补，本文使用预定等权名次平均，不叠加原始不同单位的分数。[时序交叉验证](https://otexts.com/fpp3/tscv.html)，[预测组合](https://otexts.com/fpp3/combinations.html)
- Pesaran 和 Timmermann，2007，*Selection of estimation window in the presence of breaks*，Journal of Econometrics。较长样本的方差优势与结构变化造成的偏差相权衡。本文按共同起点比较窗口，事后断点用于描述。[DOI](https://doi.org/10.1016/j.jeconom.2006.03.010)
- FRED/ALFRED 的实时期间定义用于确定某值在给定日期可否观测。宏观增长由单个时点的历史版本计算，精确同比要求相同日历月。[实时版本](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html)
- 按月 LambdaRank 的等级增益和组结构参照 LightGBM 文档。二元或边界等级只改变监督训练方式，所有结果仍按同一个全品类 Precision@10、线性 NDCG@10 评价。[LightGBM 参数](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- 二分类校准同时报告可靠性分箱、Brier 与对数损失。分箱 ECE 受低入榜率和箱边界影响，避免把低数值直接等同于前十预测优。[scikit-learn 校准文档](https://scikit-learn.org/stable/modules/calibration.html)
- A. C. Davison 和 D. V. Hinkley，1997，*Bootstrap Methods and Their Application*，Cambridge University Press。按月份配对的区块重采样保留短期依赖，本文区间仅作探索描述。[DOI](https://doi.org/10.1017/CBO9780511802843)
