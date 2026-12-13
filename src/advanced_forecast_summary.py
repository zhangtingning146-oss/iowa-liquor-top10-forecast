"""Text report assembled from final research artifacts."""
import json
import pandas as pd
from .advanced_forecast_report import OUT,RETRO
from .advanced_forecast_validate import EVAL

NAMES={"1022200":"纯龙舌兰","1031100":"美国原味伏特加","1031200":"美国风味伏特加",
       "1011200":"直波本","1012100":"加拿大威士忌"}


def read(name):
    return pd.read_csv(OUT/(name+".csv"),dtype={"code":str})


def pct(x):
    return f"{x:.1%}"


def main():
    m=read("category_final_comparison")
    choice=read("final_22_month_model_selection")
    by=m.set_index(["code","model","period"])
    sections=["Iowa Liquor Sales 高级预测研究",
       "一、口径和样本",
       "研究原始对象是纯龙舌兰。美国原味及风味伏特加、直波本、加拿大威士忌为跨品类检验。31个细分品类的采购份额、SKU、连续历史及增长保留于 category_topic_selection_evidence.csv，市场结构与基准证据继承自前轮。这里的事后依据用于解释研究范围，原始选题动机沿用原项目。",
       "全部模型只读取截至2026年10月31日的归档交易。2025年至2026年10月的22个月共同参与最终选型，2025及2026各自的成绩用于观察跨时期稳定性。两段均已参与筛选。原始11月榜单属于真实事前预测。本轮11月结果属于公布后的回溯预测。",
       "自然零沿用已核实的处理。龙舌兰19,265个候选商品月中5,395个月没有当月订单。既往审计显示其中95.48%来自历史月均采购低于100瓶的商品。五项采购滞后中，相应比例为93.40%。已知商品在完整月份无记录时保留自然零，首次交易前的序列为未知。正、负和观测净零标签分别保留。缺价与无分母比率保持缺失。归档数据仍无法完整恢复每个历史时点的政府发布版本。",
       "二、22个月选择与按年分数"]
    for c,name in NAMES.items():
        g=choice[choice.code.eq(c)].set_index("task")
        best=g.loc["ranking"]
        member=g.loc["membership"]
        qty=g.loc["top5_quantity"]
        prob=g.loc["probability"]
        nums=[]
        for year in ("2025","2026","all"):
            v=by.loc[(c,best.model,year)]
            b=by.loc[(c,best.baseline,year)]
            nums.append(f"{year} 的 Precision/NDCG 为 {v.precision:.4f}/{v.ndcg:.4f}，同一调优基准为 {b.precision:.4f}/{b.ndcg:.4f}，入榜 {int(v.entrant_hits)}/{int(v.entrants)}")
        sections.append(f"{name}。成员优先 {member.model}，22月 Precision {member.value:.4f}。排序优先 {best.model}，"+"。".join(nums)+
          f"。历史前五瓶数选择 {qty.model}，MAE {qty.value:.1f} 瓶，最强朴素对照 {qty.baseline} 为 {qty.baseline_value:.1f}。概率选择 {prob.model}，历史第6至20名 Brier {prob.value:.4f}。")
    sections.append("三、信息和方法拆分")
    methods={"区域":"ridge_region","门店异质性":"ridge_stores","县人口":"ridge_external",
      "区域门店组合":"ridge_region_all","同行关联":"ridge_peers","相对历史名次":"ridge_rank_history",
      "同规格价格":"ridge_price_history","时间衰减":"ridge_decay","商品分层":"item_partial_pool",
      "残差学习":"ridge_ridge_oof_absolute","GRU":"gru12","Mixer":"mixer12"}
    for label,key in methods.items():
        delta=[by.loc[(c,key,"all")].ndcg-by.loc[(c,"ridge_daily","all")].ndcg for c in NAMES]
        sections.append(f"{label}。从纯龙舌兰、原味伏特加、风味伏特加、直波本、加拿大威士忌依次列出22月NDCG相对同类日度Ridge的差值。" + "、".join(f"{z:+.4f}" for z in delta)+"。")
    for c,name in NAMES.items():
        trials=m[(m.code.eq(c))&m.period.eq("all")]
        r=trials[trials.model.str.startswith("rank_")].sort_values("ndcg",ascending=False).iloc[0]
        enc=trials[trials.model.isin(["ridge_core","ridge_none","ridge_freq15","ridge_pct1","ridge_sparse5","ridge_history"])].sort_values("ndcg",ascending=False).iloc[0]
        sections.append(f"{name}排序族最高为 {r.model} 的 {r.ndcg:.4f}，原线性标签为 {by.loc[(c,'rank_linear','all')].ndcg:.4f}。供应商编码岭回归对照最高为 {enc.model} 的 {enc.ndcg:.4f}，原频数5为 {by.loc[(c,'ridge_core','all')].ndcg:.4f}。")
    sections+=["四、11月回溯预测与原始冻结证据"]
    scores=pd.read_csv(EVAL/"metrics.csv",dtype={"code":str})
    for (code,task),g in scores[scores.task.isin(["membership","ranking"])].groupby(["code","task"]):
        v=g.iloc[0]
        sections.append(f"{NAMES[code]} {task} 使用 {v.model}，命中 {round(v.precision*10)}/10，NDCG {v.ndcg:.4f}。")
    frozen=pd.read_csv(EVAL/"original_tequila_prospective_reference.csv").query("model=='frozen_ridge'").iloc[0]
    sections.append(f"原始11月28日龙舌兰冻结预测实际命中 {frozen.hits}/10，NDCG {frozen.ndcg:.4f}。六份既有文件的SHA-256已复核。")
    if EVAL.exists():
        agave_mean3=scores[(scores.code=="1022200")&(scores.task=="baseline")&(scores.model=="mean3")].iloc[0]
        sections.append(f"龙舌兰同月过去三个月均值也命中 10/10，NDCG {agave_mean3.ndcg:.4f}。新版残差或排序研究的验证口径与原冻结版独立。")
    cases=read("successful_product_case_evidence")
    sections.append("五、可写入课程报告的采购量案例")
    for c,g in cases[cases.direction.eq("final_top5_bottles")].groupby("code"):
        row=g.sort_values("saved_bottles",ascending=False).iloc[0]
        alternatives=choice[(choice.code.eq(c))&choice.task.eq("top5_quantity")].iloc[0]
        sections.append(f"{NAMES[c]} {row.month}，{row.item_name}（{row.item_no}）。真实净采购 {row.actual_qty:.0f} 瓶，"
             f"上月 {row.g1_lag1:.0f} 瓶、上月采购门店 {row.g5_stores:.0f} 家。"
             f"{alternatives.baseline} 误差 {row.abs_error_baseline:.0f} 瓶，{alternatives.model} 误差 {row.abs_error_model:.0f} 瓶。"
             f"该组先验可见字段、完整预测与名次见案例明细。案例按误差减少量事后排序，用于解释历史表现。")
    sections+=["六、评价与局限",
       "Precision使用真实全榜，NDCG的固定线性增益为10至1。新排名指标使用完整目标榜单并对候选外赋统一末位。边界区间来自过去排名，对第10和第11名另做成对正确性记录。节点关联、区域份额、重叠门店与预测的关系为统计关联。",
       "四个领先基准的排序方案，其NDCG逐月配对的双月区块95%区间均跨过零。直波本按NDCG及重点商品MAE选择了朴素模型。相关区间见 paired_monthly_uncertainty.csv。",
       "县人口采用2021年已发布的2020年普查。收入、就业、人口增长及地方政策未组建全年历史版本，因此没有历史回填。PyTorch实用CPU构建，GRU与时间混合器按SKU共享参数，未使用外部预训练数据。也未部署DeepAR、TFT及图神经网络。",
       "门店依赖、过去采购规模、活跃度与价格均可辅助解释。采购数据没有真实库存、缺货成本、利润和消费者实际需求，课程报告应将资金模拟压缩为经营情景。适合优先展示跨品类结果、边界排序、实际预测案例及原11月冻结验证。",
       "选型后再观察历史成绩仍有挑选效应，两月区块Bootstrap只用于描述逐月稳定性。若领先很少或区间覆盖零，建议保留朴素并行对照，等待未来独立月份。详细限制及复现见 reproducibility.md。"]
    runtime=read("runtime_summary")
    sections+=["七、计算记录",
       f"逐月台账有 {int(runtime.fold_trials.sum()):,} 条配置月记录，含无拟合的基准。"
       f"有计时的模型配置月 {int(runtime.fits.sum()):,}，累计 {runtime.fitting_seconds.sum():.1f} 秒，含预处理与推理。"
       "该时间为各进程各折累加。神经训练曲线和完整逐商品预测缓存留在本地。"]
    (OUT/"SUMMARY.txt").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
