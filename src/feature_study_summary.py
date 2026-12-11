"""Write a traceable Chinese summary from the final experiment tables."""
import json
import numpy as np
import pandas as pd

from .feature_study_data import OUT
from .feature_study_search import cfg,identity

NAMES={"1022200":"纯龙舌兰","1031100":"美国原味伏特加","1031200":"美国风味伏特加","1011200":"直波本",
       "1012100":"加拿大威士忌","1081600":"威士忌利口酒","whiskey_all":"威士忌合计"}
FAMILY={"cat_reg":"CatBoost","cat_native":"原生类别CatBoost","lgb_reg":"LightGBM回归",
        "lgb_rank":"LambdaRank","xgb_reg":"XGBoost回归","xgb_rank":"XGBoost排序","ridge":"Ridge",
        "lasso":"Lasso","elastic":"Elastic Net","ols":"OLS","rf":"随机森林","extra":"Extra Trees"}


def read(f):
    return pd.read_csv(OUT/(f+".csv"),dtype={"code":str})


def pct(x):
    return f"{100*x:.1f}%"


def model_lines():
    a=read("category_final_model_comparison")
    c=read("experiment_configurations").set_index(["code","hash"])
    b=a[(a.split.eq(2025))&a.months.eq(12)].sort_values(["ndcg","precision","hash"],ascending=[False,False,True]).drop_duplicates("code")
    v=a[a.split.eq(2026)].set_index(["code","hash"])
    out=[]
    for row in b.itertuples():
        params=c.loc[(row.code,row.hash),"params"]
        values=json.loads(params)
        snippet="，".join(f"{k}={vv}" for k,vv in values.items() if k in ("alpha","alpha_rate","iterations","n_estimators","max_depth","depth","learning_rate","l1_ratio"))
        note=f"（{snippet}）" if snippet else ""
        z=v.loc[(row.code,row.hash)]
        out.append(f"{NAMES[row.code]}的2025入围方案为{FAMILY[row.family]}{note}。2025 Precision/NDCG为{row.precision:.4f}/{row.ndcg:.4f}，"
                   f"2026为{z.precision:.4f}/{z.ndcg:.4f}。同期优化简单基准{z.reference}为{z.reference_precision:.4f}/{z.reference_ndcg:.4f}。"
                   f"探索期新入榜命中{int(z.entrant_hits)}/{int(z.entrants)}。")
    return "\n".join(out)


def run():
    v=read("feature_vif")
    h=read("feature_redundancy_groups").query("code=='1022200' and set=='original' and method=='pearson'")
    p=h[h.scope.eq("pooled")]
    u=h[h.scope.eq("sku")]
    t=h[h.scope.eq("twoway")]
    one=read("feature_singular_values").query("code=='1022200' and set=='original'")
    raw=one[one.scope.eq("numeric_design")].iloc[0]
    enc=one[one.scope.eq("encoded_design")].iloc[0]
    vif=v.query("code=='1022200' and set=='original' and scope=='numeric_design'")
    vf=int(np.isinf(vif.vif).sum())
    n99=int(p.correlation.abs().ge(.99).sum());n95=int(p.correlation.abs().ge(.95).sum());n90=int(p.correlation.abs().ge(.90).sum())
    a=read("ridge_alpha_search").query("split==2025 and n==12 and family=='ridge' and set=='original'")
    a=a[a.window.astype(str).eq("24")&~a.normalized].copy()
    a["alpha"]=a.params.map(lambda x:json.loads(x).get("alpha"))
    lines=[]
    for code,row in a[a.alpha.notna()].sort_values("ndcg",ascending=False).drop_duplicates("code").set_index("code").iterrows():
        base=a[a.code.eq(code)&a.alpha.eq(30)].ndcg
        if not len(base):
            continue
        lines.append(f"{NAMES[code]} {row.alpha:g}（{row.ndcg:.4f}，原30为{base.iloc[0]:.4f}）")
    four=read("feature_parameter_joint_comparison").query("family=='ridge' and split==2026")
    fb=four.pivot(index="code",columns="arm",values="ndcg")
    effects=[]
    for c,row in fb.iterrows():
        A=row["A_full_original"]; B=row["B_full_optimized"]; C=row["C_compact_original"]; D=row["D_compact_optimized"]
        effects.append(f"{NAMES[c]} {B-A:+.4f}/{C-A:+.4f}/{D-A:+.4f}")
    compact=read("final_feature_recommendations")
    lean="、".join(f"{NAMES[r.code]}{int(r.feature_count)}项" for r in compact.itertuples())
    fit=read("run_summary").iloc[0]
    wall=read("stage_wall_times")
    robust=read("sku_robustness")
    zz=robust[robust.code.eq("1031100")&robust.cohort.eq("top5")&robust.model.eq("ridge_daily")]
    prev=[]
    for (year,ref),part in zz.groupby(["year","reference"]):
        origin=part[part.scope.eq("complete")].iloc[0]
        low=part[part.scope.str.startswith("omit_sku:")].fva.min()
        high=part[part.scope.str.startswith("omit_sku:")].fva.max()
        prev.append(f"{year}对{ref}为{pct(origin.fva)}，删单SKU为{pct(low)}至{pct(high)}，MASE {origin.mase:.3f}对{origin.baseline_mase:.3f}")
    gate=read("gate_selection").query("code=='1031200'").sort_values(["ndcg","precision"],ascending=False).iloc[0]
    gr=read("gate_parameter_search").query("code=='1031200' and key==@gate.key")
    groups=[]
    for year,g in gr.groupby(gr.month.str[:4]):
        groups.append(f"{year} Precision {g.precision.mean():.3f}、NDCG {g.ndcg.mean():.4f}、新入榜{g.entrant_hits.sum()}/{g.entrants.sum()}")
    monthly=read("complete_trial_ledger")
    ar=monthly[monthly.hash.eq(identity(cfg("ridge")))&monthly.status.eq("ok")][["code","month","ndcg"]].rename(columns={"ndcg":"fixed"})
    nest=read("nested_rolling_validation").query("family=='ridge'").merge(ar,on=["code","month"])
    nest["period"]=nest.month.str[:4]
    nest["difference"]=nest.outer_ndcg-nest.fixed
    nested_message="。".join(f"{year}年{int((g.difference>0).sum())}个品类提高、平均差{g.difference.mean():+.4f}"
       for year,g in nest.groupby(["period","code"]).difference.mean().reset_index().groupby("period"))
    quality=read("category_final_model_comparison")
    validated=read("final_model_recommendations")
    selected=quality.merge(validated[validated.reason.eq("highest complete 2025 NDCG")][["code","family","hash"]].drop_duplicates(),
       on=["code","family","hash"]).query("split==2026 and family in ['lasso','elastic']")
    sparse_message="。".join(f"{FAMILY[family]}在{int((g.ndcg>g.reference_ndcg).sum())}/{len(g)}类的探索NDCG超过同参照"
          for family,g in selected.groupby("family"))
    simple=read("baseline_parameter_search")
    alt=simple[(simple.code.eq("1031200"))&simple.model.eq("ewm12_H6")].copy()
    base_gate="。".join(f"{period}年{int(v.entrant_hits.sum())}/{int(v.entrants.sum())}"
        for period,v in alt.groupby(alt.month.str[:4]))
    final_cat=quality.query("code=='1031100' and split==2026 and family in ['cat_reg','cat_native']")
    cat_line="、".join(f"{FAMILY[k]} {f.precision.max():.3f}" for k,f in final_cat.groupby("family"))
    neg=read("single_feature_ablation").query("code=='1022200' and family=='ridge' and split==2025").sort_values("delta_ndcg_original")
    least=json.loads(neg.iloc[0]["drop"])[0];most=json.loads(neg.iloc[-1]["drop"])[0]
    z=read("lasso_alpha_search").query("split==2025 and n==12 and nonconverged==0")
    e=read("elastic_net_search").query("split==2025 and n==12 and nonconverged==0")
    fits=read("runtime_summary").groupby("family").fit_train_sec.sum()
    top=read("tree_joint_parameter_search")
    tree_count=top[top.split.eq(2025)].groupby(["code","family"]).hash.nunique()
    hours=int(wall.wall.sum()) if len(wall) else 0
    anomalies=read("runtime_timing_outliers")
    anomaly_note="" if anomalies.empty else f"。同配方计时异常单列，最大实测墙钟{anomalies.train_seconds.max():.1f}秒，保留在原始记录里"
    elapsed=read("execution_interval").elapsed_span_seconds.iloc[0]/60
    body=f"""Iowa Liquor Sales 全面特征审计与跨品类超参数研究

一、执行口径

沿用2021年起的州级历史交易归档、原品类候选池和完整真实Top10。七个研究对象都保留，纯龙舌兰使用其原44列技术配方，其余使用通用44列。龙舌兰另有加入两项采购强度后的46列版本。两个历史阶段分别为2025年开发验证和2026年1至10月探索。训练、候选和预处理截在各起点以前。正式十一月模型、两张预测表及原数据的六项哈希核验独立列出。实际数量是零售商净采购瓶数。阶段没有制作新的正式榜单。

二、44列的冗余

龙舌兰在2024年底以前的采购面板中，43列是可数值比较的字段。混合商品Pearson绝对相关达0.80、0.90、0.95和0.99的配对分别是{len(p)}、{n90}、{n95}、{n99}。只按商品去均值后，0.80配对剩{len(u)}，只按月份去均值为{int((h.scope=='month').sum())}，双重去均值为{len(t)}。后者按不平衡面板交替投影，去均值后常数列不参与相关计算。去商品波动后相关下降表明跨SKU规模是原相关的重要来源。

非恒定数值设计秩{int(raw['rank'])}，共{int(raw['nonconstant'])}列。{vf}个变量在数值零空间有贡献，VIF以无穷报告。编码后共有{int(enc['model_columns'])}列，非恒定{int(enc['nonconstant'])}列，秩{int(enc['rank'])}，原因还包括嵌套缺失标志与完整供应商哑变量。mean3由前三滞后线性生成。增长、价差、采购强度是派生信息。窗口重叠、跨商品规模则为经验相关。没有按单个VIF阈值一律删列。公式与实际拟合不是同一项证据，详表有奇异向量、重复列、条件数、两类矩阵及当前因变量以外的变量质量。

三、消融与正则化

龙舌兰2025只删一列的Ridge中，最不利的是{least}，最有利的是{most}。滞后与派生均值有替代性。删lag仍保留均值的对照用于诊断列的边际贡献，联合删滞后、均值和分解量才更接近检验整类历史信息。这些事后看到的删列差值没有被用来反选探索期结果。按2025年NDCG距原Ridge不超过0.002且列数最少的事前规则，结果为{lean}，同时公开各套特征和实际编码列数。

原44列固定24个月的Ridge开发期位置如下。{ '。'.join(lines) }。这些峰值是在开发期搜索后的值。强度不同还与样本数、历史波动和是否按品类量级标准化有关。OLS与多数正则化强度差距并非只取决于共线性。Lasso与Elastic Net记录了各月留存频率、非零系数和未收敛。全部12个开发月收敛的Lasso、Elastic Net候选分别有{len(z)}和{len(e)}行品类配置；无法收敛的行保留待核查，未进入验证优选。{sparse_message}。

按2026年NDCG，岭回归四臂相对完整原参数的变化，依次给出完整参数优化、精简原参数、精简参数优化。{'。'.join(effects)}。该比较固定训练和评价边界，能分离特征与alpha的共同贡献。不同品类、不同难点可推荐不同模型。若两种方案分差很小，应结合逐月结果和复杂度选择。

四、树、排序及最强简单基准

先按共同三个开发起点筛单参数和随机组合，再按完整2025选择。随机组合按配置去重，在受约束空间中测试最多{int(tree_count.max())}个配置每品类每族，树深与叶数同时受控。树数量和学习率共同变化，袋装参数实际启用。固定60树、深度5、学习率0.07是可复现对照。逐品类完整对照见树敏感性表，不把便宜的单参数试验同最终滚动选型混算。对LambdaRank切换截断、真实Top10二元、线性、分段和扩展训练目标，最终NDCG仍按真实全榜的10至1。专项小池只允许改变自身占据的EWM位置。位于池外的实际前十留在评价分母。

{model_lines()}

以上每个模型按2025选出，过程含挑选效应。2026参照同一个2025选定的简单参数。直波本和加拿大尤其需同时考虑历史同期、优化EWM和成员稳定。简单均值、EWM半衰期、加权窗口及季节组合统一用开发期选择。提升NDCG与提升成员命中并非总是同步。逐月删除、区块配对和不同随机种子表支持判断差异是否由少数月份造成。

五、采购量、门控和业务规则

美国原味伏特加历史前五原日度Ridge的误差，请同时看强同期基准与规格尺度，而不只对EWM。{'。'.join(prev)}。删两笔极端贡献、删一个月，以及RMSSE对照见sku_robustness.csv。对重点商品瓶数更准只体现采购计划信息，不支持利润与库存水平已经改善。

风味伏特加门控以2025选择的{gate.key}为一项可复核对照。{'。'.join(groups)}。参照2025选定的风味伏特加EWM半衰期6，实际新入榜的命中为{base_gate}。原味伏特加已完整复核的CatBoost候选探索期成员命中最高为{cat_line}，需与前轮0.96和本轮优化基准同列比较。输入来自真实滚动样本外瓶数预测，目标标签月份始终早于相应门控起点。0或1附近权重、候选池3/6/9/12/18月、门店跨度及集中采购阈值分别保存。榜单更换判断以净命中为单位，所替换商品实际若留榜要扣分。概率校准基于之前的样本外概率，实际候选外仍单列。自然零引用原审计，龙舌兰5,395个无记录商品月独立于真实净零或负量。早期政府发布版本覆盖不足，按现存档案的预测时点切片不证明原始交易从未漏记。

六、计算、推荐和局限

台账中可核验的唯一成功配置折{int(fit.unique_fitted):,}个，失败{int(fit.failed):,}个，未收敛{int(fit.nonconverged):,}个。去重拟合耗时{fit.train_seconds:.1f}秒。包括独立分片早期重复运行在内，能区分计时记录的拟合{int(fit.logged_physical_fits):,}次、{fit.logged_physical_train_seconds:.1f}秒，多阶段并行墙钟有重叠。最早至最后检查点写入跨{elapsed:.1f}分钟，不含检查点前的数据审计与后续报告导出。可测各搜索进程墙钟加总{hours}秒{anomaly_note}，不能把它当作实际等待时间。原始聚合和特征缓存复用，原始交易未重新下载。支持按配置、分片、起点断点继续，最终保留完整折级指标及筛选路径。大型原始数据和全候选预测向量留本地。

正式后续模型应与优化后的强朴素法并行做真正前瞻验证。优先选可解释、列数少、对局部参数稳健且两阶段均有证据的候选。高维VIF本身不能证明上一轮的边际增益受其限制。预先固定的嵌套内层在每个历史外层月独立重做，只反映当时过去信息，Ridge动态嵌套相对固定原44列及alpha 30为：{nested_message}。继续扩大算法复杂度之前，应先寻找有覆盖、可逐时点核验的新增信息，例如可靠的产品上架及供给档案。没有这些时，对少数历史月份继续寻优会增加挑选风险。
"""
    (OUT/"SUMMARY.txt").write_text(body.replace("；","。"),encoding="utf-8")


if __name__=="__main__":
    run()
