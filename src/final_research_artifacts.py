"""Research closeout summary, portable predictions and figures."""
import json
import os
from pathlib import Path
import platform
import subprocess

import duckdb
import numpy as np
import pandas as pd

from .advanced_forecast_report import digest
from .final_research_models import CACHE,CODES,MONTHS,NEURAL,OUT
from .final_research_evaluation import METRICS,write

CN=dict(zip(CODES,("纯龙舌兰","美国原味伏特加","美国风味伏特加","直波本","加拿大威士忌"),strict=True))
EN=("Agave tequila","US vodka","Flavored vodka","Straight bourbon","Canadian whisky")


def read(n):
    return pd.read_csv(OUT/(n+".csv"),dtype={"code":str})


def package():
    source=[str(CACHE/f"evaluated_{c}_{m}.parquet") for c in CODES for m in MONTHS]
    out=OUT/"sku_predictions.parquet"
    with duckdb.connect() as con:
        db=con.read_parquet(source)
        metrics=db.aggregate("count(*) AS rows, count(DISTINCT month) AS months, count(DISTINCT code) AS categories").fetchone()
        db.project("code,month,model,item_no,kind,prediction,actual_qty,past_rank,market_actual_rank,market_predicted_rank,decision_weight").write_parquet(str(out),compression="zstd")
    write("prediction_manifest",[dict(rows=metrics[0],months=metrics[1],categories=metrics[2],sha256=digest(out))])
    weights=pd.concat([read(f"ranking_weights_{c}").assign(code=c) for c in CODES],ignore_index=True)
    write("ranking_weights",weights)
    cfg=read("run_ledger")
    host=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True)
    (OUT/"environment.json").write_text(json.dumps(dict(os=platform.platform(),python=platform.python_version(),
       numpy=np.__version__,pandas=pd.__version__,duckdb=duckdb.__version__,gpu=host.strip(),cpu_threads=2,
       cuda_training_torch="2.9.1+cu128",cuda_version="12.8",cpu_pilot_torch="2.15.0+cpu",
       seed=42,input_repo="dfcbd5641d1e48fa2f4c78919a22407e69f7c107"),indent=2),encoding="utf-8")
    for col in ("rss_before","rss_after","gpu_peak_bytes"):
        cfg[col]=pd.to_numeric(cfg[col],errors="coerce")
    write("resources",cfg.groupby(["phase","device","model","revision","epochs"],as_index=False).agg(
       fits=("model","size"),wall_seconds=("seconds","sum"),median_seconds=("seconds","median"),
       peak_cuda_bytes=("gpu_peak_bytes","max"),max_rss_before=("rss_before","max"),max_rss_after=("rss_after","max")))
    rows=[]
    r=read("monthly_metrics")
    for code,g in r.groupby("code"):
        for alternative in ("policy_license_2023","policy_agency_2023","policy_both","gnn","rank_difficulty","rank_boundary_refit","rank_pair_margin","pool_item_supplier"):
            base={"gnn":"gnn_self","rank_difficulty":"rank_linear_refit","rank_boundary_refit":"rank_linear_refit",
              "rank_pair_margin":"rank_pair_control","pool_item_supplier":"pool_supplier"}.get(alternative,"policy_control")
            for period,v in (("22",g),("2025",g[g.month.lt("2026")]),("2026",g[g.month.ge("2026")])):
                ids=v[v.model.isin((base,alternative))].set_index(["model","month"])
                for metric in ("ndcg","precision","weighted_rank_mae","boundary_accuracy","top5_mae"):
                    diff=(ids.loc[alternative,metric]-ids.loc[base,metric]).dropna()
                    if diff.empty:
                        continue
                    rows.append(dict(code=code,model=alternative,baseline=base,scope=period,metric=metric,
                         months=len(diff),model_minus_baseline=diff.mean(),median=diff.median(),
                         better_months=(diff<0).sum() if metric.endswith("mae") else (diff>0).sum()))
    write("matched_ablations",rows)
    pairs=read("selection_replay").query("role=='model' and policy!='pooled_22'")
    rng=np.random.default_rng(42)
    rows=[]
    for (code,objective),g in pairs.groupby(["code","objective"]):
        for metric,direction in METRICS.items():
            z=g.pivot(index="month",columns="policy",values=metric).dropna()
            d=(z.dynamic-z.fixed_2025).to_numpy()*(1 if direction else -1)
            if len(d)<2:
                continue
            draws=rng.integers(len(d),size=(10000,(len(d)+1)//2))
            bootstrap=np.stack([draws,(draws+1)%len(d)],axis=-1).reshape(10000,-1)[:,:len(d)]
            p025,p975=np.quantile(d[bootstrap].mean(axis=1),[.025,.975])
            rows.append(dict(code=code,objective=objective,metric=metric,months=len(d),dynamic_benefit=d.mean(),
                             p025=p025,p975=p975,wins=int((d>1e-9).sum()),losses=int((d<-1e-9).sum())))
    write("dynamic_vs_fixed",rows)


def figures():
    os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df=read("paired_block_bootstrap")
    picks=["weighted_rank_mae","boundary_accuracy","ndcg"]
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,metric in zip(axes,picks,strict=True):
        g=df[(df.objective==metric)&(df.metric==metric)]
        for i,(label,group) in enumerate(g.groupby("policy",sort=True)):
            group=group.set_index("code").reindex(CODES)
            ax.errorbar(group.benefit,np.arange(len(CODES))+(i-.5)*.22,
              xerr=np.maximum(0,[group.benefit-group.low95,group.high95-group.benefit]),fmt="o",capsize=3,label=label)
        ax.axvline(0,color="#888888",ls="--")
        ax.set(yticks=np.arange(len(CODES)),yticklabels=EN if ax is axes[0] else [],
              xlabel="Benefit vs tuned baseline",title=metric.replace("_"," "))
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        ax.grid(alpha=.2,axis="x")
    fig.suptitle("Month-by-month selection replay · Jan–Oct 2026")
    fig.savefig(OUT/"selection_replay.png",dpi=165)
    plt.close(fig)
    cmp=read("model_comparison")
    v=cmp[cmp.period.eq("22_month_validation")].pivot(index="code",columns="model",values="ndcg").reindex(CODES)
    names=[*NEURAL,"structural_smooth","structural_adaptive","pool_item_supplier"]
    delta=(v[names].sub(v.ridge_daily,axis=0))*100
    fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
    maxabs=max(.5,np.abs(delta.to_numpy()).max())
    art=ax.imshow(delta.T,cmap="RdBu",vmin=-maxabs,vmax=maxabs,aspect="auto")
    ax.set(xticks=np.arange(len(EN)),xticklabels=EN,yticks=np.arange(len(names)),yticklabels=names,
           title="NDCG@10 difference from daily Ridge · shared 22-month validation")
    for i in range(len(names)):
        for j in range(len(EN)):
            x=delta.iloc[j,i]
            ax.text(j,i,f"{x:+.2f}",ha="center",va="center",color="white" if abs(x)>.55*maxabs else "black",fontsize=8)
    fig.colorbar(art,ax=ax,label="Percentage points")
    fig.savefig(OUT/"advanced_models.png",dpi=165)
    plt.close(fig)


def summary():
    trade=read("tradeoffs_22_months")
    replay=read("selection_replay")
    boot=read("paired_block_bootstrap")
    ab=read("matched_ablations")
    comparison=read("model_comparison")
    cases=read("product_cases")
    ledger=read("run_ledger")
    lines=["Iowa 烈酒采购预测｜最终研究收尾",
       "数据口径",
       "使用五类既有六个月动态候选池与截至2026年10月的归档交易。真实榜单保留池外商品。逐月选型回放覆盖2026年1–10月，固定策略用2025年12折，动态策略从同一历史起点开始并用最近12个已完成月份、半衰期3月。22个月合并选型结果记录在独立栏目。上一轮回溯与原始事前预测的内容及哈希已校验。研究阶段保留既有正式验证。",
       "三项排序业务目标分别对应识别难预测商品的名次偏差、判断临界SKU的相对次序及识别Top10成员。绝对名次误差可以区分跌到第11名与跌到第50名，成对正确率可以区分一次大错和多次交换。评价选择锁定后，排序训练目标按同候选池独立比较。",
       "22个月共同选型"]
    agave=trade[trade.code.eq("1022200")].set_index("selection_objective")
    leader=agave.loc["ndcg"]
    edge=agave.loc["boundary_accuracy"]
    lines.append(f"纯龙舌兰的商业取舍最明显。采用临界排序优先的方案后，临界两两准确率由 {leader.boundary_accuracy:.1%} 升至 {edge.boundary_accuracy:.1%}，NDCG由 {leader.ndcg:.4f} 降至 {edge.ndcg:.4f}，Top10命中率由 {leader.precision:.1%} 降至 {edge.precision:.1%}。管理候补名单和预测榜首需要保留不同的选型标准。")
    for c,name in CN.items():
        g=trade[trade.code.eq(c)].set_index("selection_objective")
        by=[]
        for task,label in (("weighted_rank_mae","难度加权"),("boundary_accuracy","临界排序"),("precision","成员"),("ndcg","榜首排序"),("top5_mae","采购量")):
            x=g.loc[task]
            by.append(f"{label} {x.model}（{x[task]:.4f}）")
        lines.append(name+"，"+"，".join(by)+"。")
    lines.append("2026年逐月选型及不确定性")
    for c,name in CN.items():
        g=boot[(boot.code==c)&(boot.objective==boot.metric)]
        for k in ("boundary_accuracy","weighted_rank_mae","ndcg"):
            q=g[g.metric.eq(k)].set_index("policy")
            u=q.loc["fixed_2025"]
            d=q.loc["dynamic"]
            lines.append(f"{name}，{k}。固定模型相对固定简单基准的有利差 {u.benefit:+.4f}，95%区间 [{u.low95:+.4f}, {u.high95:+.4f}]。动态模型相对动态简单基准 {d.benefit:+.4f}，95%区间 [{d.low95:+.4f}, {d.high95:+.4f}]。单位随指标改变，加权MAE有利差表示减少的名次。")
    daily=comparison[comparison.period.eq("22_month_validation")].pivot(index="code",columns="model",values="ndcg")
    complex_win=int(daily[list(NEURAL)].gt(daily.ridge_daily,axis=0).any(axis=1).sum())
    lines.extend(["模型与特征消融",
       f"五个品类中，有深度方法的验证NDCG超过日度Ridge的品类数为 {complex_win}。GNN对无边版本的差值在各品类均可复核。这组共购权重用于历史预测的信息有限。",
       "新版排序训练使用同模型容量比较线性 LambdaRank、排名难度加权、临界加权，并以同一成对模型的等权方案检验采购量差和难度联合加权。配对权重只在同一历史训练月统计。按案例解释历史信号与模型反应时，采购变化的现实原因需要供应和促销等额外证据。"])
    for c,name in CN.items():
        v=comparison[(comparison.code==c)&(comparison.period=="22_month_validation")].set_index("model")
        options=v.loc[list(NEURAL)].sort_values("ndcg",ascending=False)
        model=options.iloc[0]
        lines.append(f"{name}，深度对照中NDCG最高为 {model.name} {model.ndcg:.4f}，日度岭回归 {v.loc['ridge_daily','ndcg']:.4f}，结构状态空间自适应版 {v.loc['structural_adaptive','ndcg']:.4f}，双层部分池化 {v.loc['pool_item_supplier','ndcg']:.4f}。GNN减去无边对照 {v.loc['gnn','ndcg']-v.loc['gnn_self','ndcg']:+.4f}。")
    p=ab.loc[(ab.scope.astype(str)=="22")&(ab.metric=="ndcg")&ab.model.str.startswith("policy_")]
    lines.extend(["外部变量",
      f"两项可定时州级变动的三组消融，NDCG差值范围为 {p.model_minus_baseline.min():+.4f} 至 {p.model_minus_baseline.max():+.4f}。效力与信息来源、缺少变化的主批发加价条款，以及因辖区匹配不足而排除的县级措施见 policy_sources.csv。全州变动的时间虚拟变量与同期市场变化重叠，整体差值不提供因果估计。"])
    lines.append("典型商品案例")
    sensitivity=pd.read_csv(OUT/"case_feature_sensitivity.csv")
    d=sensitivity[(sensitivity.code==1022200)&sensitivity.item_name.str.contains("DON JULIO",na=False)]
    if len(d):
        r=d.iloc[d.change.abs().argmax()]
        lines.append(f"代表性可复现的输入扰动显示，{r.month} {r.item_name} 将 {r.feature_block} 替换为同月候选中位数，预测输出从 {r.original_output:.1f} 变为 {r.median_output:.1f}，预测名次从 {int(r.original_rank)} 变为 {int(r.median_rank)}。输出变化来自已拟合模型对输入的响应。")
    for (c,case),g in cases.groupby(["code","case"]):
        r=g.iloc[0]
        def rank(a):
            return f"{a:.0f}" if pd.notna(a) else "榜外"
        if case.startswith("quantity"):
            en=f"基准 {r.prediction_baseline:.0f} 瓶，模型 {r.prediction_model:.0f} 瓶"
        else:
            en=f"基准第{rank(r.market_predicted_rank_baseline)}，模型第{rank(r.market_predicted_rank_model)}，实际第{rank(r.market_actual_rank)}"
        lines.append(f"{CN[c]} {r.month} {r.item_name}（{r.item_no}，{case}）。上月 {r.g1_lag1:.0f} 瓶，历史第{rank(r.past_rank)}，门店近14天变化 {r.s_growth14:.0f}，实际 {r.actual_qty:.0f} 瓶。{en}。模型 {r.model}，基准 {r.baseline}。")
    lines.extend(["复现、计算与研究边界",
       f"最终配置完成 {len(CODES)*len(MONTHS)*(len(NEURAL)+13):,} 个模型折，另有基于真实数据的GPU超参数试验和CPU试跑。台账共 {len(ledger):,} 条，保留{ledger.status.eq('failed').sum()}条早期程序错误，修复后独立重跑。RTX 4060 使用 CUDA 12.8 完成全部神经网络主实验。从厂商官方公开的原论文架构出发实现紧凑版本。",
       "采购量是门店向州批发体系的净采购。历史文件中的交易日期无法完全重建每月可获得的数据版本。模型库包含以前研究过的配方，10个月时间隔离回放仍属于历史研究。双月Bootstrap有效样本有限。课程中可用强基准、临界排序、采购量风险及原冻结前瞻验证构成主线。"])
    (OUT/"SUMMARY.txt").write_text("\n\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    package()
    figures()
    summary()
