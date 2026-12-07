# 方法参考

- Hyndman & Koehler (2006), *Another look at measures of forecast accuracy*. 用相同预测起点之前的朴素差分作为MASE尺度。报告同时给出尺度无定义数量、RMSSE和原单位误差。[论文](https://doi.org/10.1016/j.ijforecast.2006.03.001)
- Burges (2010), *From RankNet to LambdaRank to LambdaMART*. 为按月份学习排序提供背景。本项目主评价仍使用固定的真实前十线性相关性，并用完整榜单确定理想折损增益。[技术报告](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf)
- Politis & Romano (1991), *A Circular Block-Resampling Procedure for Stationary Data*. 本项目对逐月配对差使用长度二的循环区块重采样，仅作短序列的描述性区间，不对探索期多模型搜索作显著性背书。[技术报告](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)
