"""Matched evaluation, complete rankings, diagnostics and figures."""
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

import catboost
import duckdb
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr

from .adaptive_results import paired_stats
from .cross_category_data import OUT,CACHE,MONTHS,WH,read_parquet
from .cross_category_models import features
from .cross_category_screen import BASE,save,score

FIXED=["ridge_flow","ridge_daily","lgb_reg","cat_reg","lambda","lambda_enhanced","lambda_specialist","ridge_gate","dual"]


def read(name,**kwargs):
    return pd.read_csv(OUT/(name+".csv"),dtype={"code":str},**kwargs)


def competition(p,truth):
    rows=[]; details=[]; errors=[]; changes=[]
    known=truth[["code","month","item_no","rank","qty"]]
    by={(c,m):g.sort_values("rank") for (c,m),g in known.groupby(["code","month"])}
    for (code,month),g in p.groupby(["code","month"],sort=False):
        previous=MONTHS[MONTHS.index(month)-1]
        y=by[code,month]; old=by[code,previous]
        old_rank=old.set_index("item_no")["rank"]
        true_rank=y.set_index("item_no")["rank"]
        base_pred=g[g.model.eq("ewm")].set_index("item_no").value
        for model,f in g.groupby("model",sort=False):
            ids=f.item_no.to_numpy()
            pred=f.value.to_numpy()
            assert len(set(ids))==len(ids) and np.isfinite(pred).all()
            ans=score(ids,pred,y.item_no.tolist(),old.item_no.tolist(),len(ids))
            rows.append(dict(code=code,month=month,split=month[:4],model=model,unit=f.unit.iloc[0],**ans))
            order=np.lexsort((ids,-pred))
            ordered=f.iloc[order].copy()
            ordered["pred_rank"]=np.arange(1,len(f)+1)
            mapping=ordered.set_index("item_no").pred_rank
            ordered["true_rank"]=ordered.item_no.map(true_rank)
            ordered["past_rank"]=ordered.item_no.map(old_rank)
            details.append(ordered[ordered.pred_rank.le(20)|ordered.true_rank.le(10)][
                ["code","month","item_no","model","unit","pred_rank","value","true_rank","past_rank"]])
            common=true_rank.index.intersection(old_rank.index)
            actual_change=true_rank.loc[common]-old_rank.loc[common]
            # A missing true SKU is assigned below all candidate ranks for detecting downward changes.
            predicted_change=mapping.reindex(common,fill_value=len(ids)+1)-old_rank.loc[common]
            focus=old_rank.loc[common].le(30)
            observed=actual_change[focus]
            predicted=predicted_change[focus]
            big=observed.abs().ge(5)
            correct=big&(predicted.abs()>=5)&(np.sign(predicted)==np.sign(observed))
            changes.append(dict(code=code,month=month,model=model,n=int(focus.sum()),actual_large=int(big.sum()),
                 predicted_large=int(predicted.abs().ge(5).sum()),correct=int(correct.sum())))
            if f.unit.iloc[0]!="bottles":
                continue
            ranked=f.item_no.map(old_rank)
            a_rank=f.item_no.map(true_rank)
            y_qty=f.actual_qty.to_numpy()
            point=f.value.to_numpy()
            past=f["last"].to_numpy()
            mscale=f.mase_scale.to_numpy()
            rscale=f.rmsse_scale.to_numpy()
            e=point-y_qty
            err=np.abs(e)
            eb=np.abs(base_pred.reindex(f.item_no).to_numpy()-y_qty)
            for cohort,mask in {"all":np.ones(len(f),bool),"last5":ranked.le(5),"last10":ranked.le(10),
                "last20":ranked.le(20),"last8_15":ranked.between(8,15),"last11_30":ranked.between(11,30),
                "entrants":a_rank.le(10)&~ranked.le(10)}.items():
                active=np.asarray(mask)
                if not active.any():
                    continue
                v=err[active]; b=eb[active]
                am=active&(mscale>0); ar=active&(rscale>0)
                sign=np.sign(y_qty[active]-past[active])
                psign=np.sign(point[active]-past[active])
                errors.append(dict(code=code,month=month,split=month[:4],model=model,cohort=cohort,n=active.sum(),
                    mae=v.mean(),rmse=np.sqrt(np.mean(v*v)),mase=np.mean(err[am]/mscale[am]) if am.any() else np.nan,
                    rmsse=np.sqrt(np.mean(err[ar]**2/rscale[ar])) if ar.any() else np.nan,
                    mase_undefined=int(active.sum()-am.sum()),rmsse_undefined=int(active.sum()-ar.sum()),
                    direction=np.mean(psign==sign),grow_recall=np.mean(psign[sign>0]>0) if (sign>0).any() else np.nan,
                    fall_recall=np.mean(psign[sign<0]<0) if (sign<0).any() else np.nan,bias=e[active].mean(),
                    fva_ewm=1-v.sum()/b.sum() if b.sum() else np.nan,ewm_abs_sum=b.sum(),model_abs_sum=v.sum()))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True),pd.DataFrame(errors),pd.DataFrame(changes)


def combined(frame):
    z=frame.groupby(["code","split","model"],as_index=False).agg(months=("month","size"),precision=("precision","mean"),
        ndcg=("ndcg","mean"),exact=("exact","mean"),entrant_hits=("entrant_hits","sum"),entrants=("entrants","sum"),
        retained_hits=("retained_hits","sum"),retained=("retained","sum"),n_exit=("exits","sum"),exit_hits=("exit_hits","sum"),
        top20_hits=("top20_hits","sum"),top20_top10_hits=("top20_top10_hits","sum"),
        candidate_hits=("candidate_hits","sum"),worst_ndcg=("ndcg","min"),worst_precision=("precision","min"))
    for k,den in (("entrant","entrants"),("retained","retained"),("exit","n_exit")):
        z[k+"_recall"]=z[k+"_hits"]/z[den]
    z["top20_recall"]=z.top20_hits/(20*z.months)
    z["top20_covers_top10"]=z.top20_top10_hits/(10*z.months)
    z["candidate_ceiling"]=z.candidate_hits/(10*z.months)
    return z


def summaries(m,e):
    agg=combined(m)
    validation=agg[agg.split.eq("2025")]
    bases=validation[validation.model.isin(BASE)].sort_values(["ndcg","precision","model"],ascending=[False,False,True]).drop_duplicates("code")
    winners=validation[validation.model.isin(FIXED)|validation.model.str.startswith("tune_")].sort_values(
        ["ndcg","precision","model"],ascending=[False,False,True]).drop_duplicates("code")
    fixed=validation[validation.model.isin(FIXED)].sort_values(["ndcg","precision","model"],ascending=[False,False,True]).drop_duplicates("code")
    bmap=bases.set_index("code").model
    amap=winners.set_index("code").model
    fset=fixed.set_index("code").model
    chosen=agg[(agg.model.eq(agg.code.map(amap)))|agg.model.eq(agg.code.map(fset))].copy()
    chosen["selected_2025_fixed"]=chosen.model.eq(chosen.code.map(fset))
    chosen["selected_2025_with_tuning"]=chosen.model.eq(chosen.code.map(amap))
    chosen["strong_baseline_2025"]=chosen.code.map(bmap)
    gains=[]
    for row in agg.itertuples(index=False):
        s=agg[(agg.code==row.code)&(agg.split==row.split)].set_index("model")
        for bench in dict.fromkeys(("last","mean3","ewm",bmap[row.code])):
            ref=s.loc[bench]
            gain=row.precision-ref.precision
            gains.append(dict(code=row.code,split=row.split,model=row.model,baseline=bench,delta_precision=gain,
                  relative_error_reduction=gain/(1-ref.precision) if ref.precision<1 else np.nan,delta_ndcg=row.ndcg-ref.ndcg))
    save(gains,"category_forecast_value_added")
    save(chosen.merge(pd.DataFrame(gains),left_on=["code","split","model","strong_baseline_2025"],
                       right_on=["code","split","model","baseline"],validate="1:1"),"final_model_recommendations")
    save(agg[agg.model.isin(FIXED)|agg.model.isin(BASE)],"fixed_recipe_transfer_comparison")
    save(agg[agg.model.str.startswith("tune_")|agg.model.isin(["ridge_flow","lgb_reg","lambda_enhanced"])],"category_tuned_model_comparison")
    save(agg[agg.model.str.startswith("joint_")],"cross_category_joint_training")
    save(agg[agg.model.isin(["joint_leave_out","joint_target_adapt","joint_local_matched"])],"leave_one_category_out_comparison")
    save(agg,"category_model_comparison")
    save(agg[["code","split","model","top20_recall","top20_covers_top10","entrant_recall","candidate_ceiling"]],"category_top20_comparison")
    ab=agg[agg.model.str.startswith("ablate")].copy()
    ab=ab.sort_values(["code","split","model"])
    ab["increment_ndcg"]=ab.groupby(["code","split"]).ndcg.diff()
    ab["increment_precision"]=ab.groupby(["code","split"]).precision.diff()
    save(ab,"category_feature_ablation")
    save(e,"category_priority_product_errors")
    paired=[]; leave=[]; deltas=[]
    for (code,split,model),sub in m.groupby(["code","split","model"]):
        if model not in FIXED and model not in (amap[code],) and not model.startswith("joint_"):
            continue
        comp=m[m.code.eq(code)&m.split.eq(split)].set_index(["model","month"])
        for ref in dict.fromkeys((bmap[code],"ewm","ridge_flow","joint_local_matched" if code!=WH else "ridge_flow")):
            prior=comp.loc[ref].loc[sub.month]
            for metric in ("precision","ndcg","entrant_hits"):
                d=sub[metric].to_numpy()-prior[metric].to_numpy()
                paired.append(dict(code=code,split=split,model=model,reference=ref,metric=metric,**paired_stats(d)))
                leave.extend(dict(code=code,split=split,model=model,reference=ref,metric=metric,month=month,
                                  omitted_mean=(d.sum()-v)/(len(d)-1)) for month,v in zip(sub.month,d,strict=True))
                deltas.extend(dict(code=code,split=split,model=model,reference=ref,metric=metric,month=month,delta=v)
                              for month,v in zip(sub.month,d,strict=True))
    save(paired,"category_paired_comparison")
    save(leave,"category_leave_month_out")
    save(deltas,"category_monthly_deltas")
    market=read("category_market_summary")
    struct=read("category_competition_structure")
    chosen=chosen[chosen.selected_2025_with_tuning].merge(market,on="code").merge(struct,on="code")
    gain=pd.DataFrame(gains)
    chosen=chosen.merge(gain,left_on=["code","split","model","strong_baseline_2025"],
                  right_on=["code","split","model","baseline"],validate="1:1")
    save(chosen,"market_structure_model_gain")
    cor=[]
    for period,g in chosen[chosen.code.ne(WH)].groupby("split"):
        for k in ("net","mean_skus","hhi","changes","gap10_11","top_relative_change","largest_store_share","intermittent","seasonal_rho"):
            cor.append(dict(split=period,variable=k,n=len(g),spearman=spearmanr(g[k],g.delta_precision).statistic))
    save(cor,"market_structure_correlations")
    return agg,chosen,bmap,amap


def cases(pred,truth,amap,bmap):
    rows=[]
    for (code,month),f in pred.groupby(["code","month"]):
        p=f.pivot(index="item_no",columns="model",values="pred_rank")
        q=f.pivot(index="item_no",columns="model",values="value")
        y=truth[truth.code.eq(code)&truth.month.eq(month)].set_index("item_no")
        m=MONTHS[MONTHS.index(month)-1]
        past=truth[truth.code.eq(code)&truth.month.eq(m)].set_index("item_no")
        model=amap[code]; base=bmap[code]
        top=y["rank"].reindex(p.index)
        old=past["rank"].reindex(p.index)
        pr=p[model]; br=p[base]
        z=q[model]
        for tag,mask in (
             ("entrant_success",top.le(10)&~old.le(10)&pr.le(10)&~br.le(10)),
             ("decline_success",~top.le(10)&old.le(10)&~pr.le(10)&br.le(10)),
             ("baseline_win",top.le(10)&~pr.le(10)&br.le(10)),
             ("sudden_miss",top.le(10)&~pr.le(10)&~br.le(10)),
             ("joint_gain",top.le(10)&p.get("joint_target_adapt",pd.Series(np.nan,index=p.index)).le(10)&~pr.le(10)),
             ("seasonal_baseline",top.le(10)&p["year"].le(10)&~pr.le(10)),
             ("expansion_candidate",top.le(10)&~old.le(10)&pr.le(10))):
            for i in top[mask].fillna(999).sort_values().head(1).index:
                rows.append(dict(code=code,month=month,item_no=i,case_type=tag,model=model,
                    pred_rank=pr.get(i),pred_score=z.get(i),unit=f[f.model.eq(model)].unit.iloc[0],
                    simple_baseline=base,baseline_rank=br.get(i),baseline_qty=q[base].get(i),
                    past_rank=old.get(i),actual_rank=top.get(i),prior_qty=past.qty.get(i),actual_qty=y.qty.get(i)))
    result=pd.DataFrame(rows)
    if result.empty:
        return
    details=[]
    for code,part in result.groupby("code"):
        d=read_parquet(CACHE/f"store_{code}.parquet")
        d.day=pd.to_datetime(d.day)
        lookup={i:g for i,g in d[d.item_no.isin(part.item_no)].groupby("item_no")}
        panel=read_parquet(CACHE/f"panel_{code}.parquet").set_index(["month","item_no"])
        for row in part.itertuples(index=False):
            t=pd.Period(row.month).start_time
            h=lookup[row.item_no]
            recent=h[h.day.lt(t)&h.day.ge(t-pd.Timedelta(days=14))&h.positive.gt(0)]
            older=h[h.day.lt(t-pd.Timedelta(days=14))&h.day.ge(t-pd.Timedelta(days=28))&h.positive.gt(0)]
            now=h[h.day.dt.strftime("%Y-%m").eq(row.month)&h.positive.gt(0)].nlargest(3,"positive")
            item=(row.month,row.item_no)
            seen=panel.loc[item] if item in panel.index else pd.Series(dtype=float)
            details.append(dict(**row._asdict(),name_asof=seen.get("item_name"),unit_price_asof=seen.get("price_latest"),
                recent_positive=recent.positive.sum(),older_positive=older.positive.sum(),recent_stores=recent.store_no.nunique(),
                older_stores=older.store_no.nunique(),actual_top_store_days=";".join(
                    f"{x.day:%Y-%m-%d}/{x.store_no}/{x.positive:g} (largest line {x.largest_line:g})" for x in now.itertuples())))
    save(details,"product_case_evidence")


def infrastructure(names,features_frames):
    rt=pd.concat([pd.read_csv(CACHE/f"runtime_{k}.csv",dtype={"code":str}) for k in [*names,"joint"]],ignore_index=True)
    save(rt,"model_training_runtime")
    wall=pd.concat([pd.read_csv(CACHE/f"wall_{k}.csv",dtype={"code":str}) for k in [*names,"joint"]],ignore_index=True)
    save(wall,"wall_runtime")
    stats=rt.groupby(["code","family"],as_index=False).agg(fits=("train_seconds","size"),mean=("train_seconds","mean"),
                median=("train_seconds","median"),slowest=("train_seconds","max"),total=("train_seconds","sum"),
                preprocessing=("prep_seconds","sum"),prediction=("predict_seconds","sum"),largest_rows=("train_rows","max"))
    save(stats,"runtime_summary")
    def command(*cmd):
        try:
            return subprocess.check_output(cmd,text=True,timeout=10).strip()
        except (OSError,subprocess.SubprocessError):
            return None
    import winreg
    reg=winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    cpu=winreg.QueryValueEx(reg,"ProcessorNameString")[0]
    size=ctypes.c_ulong(0)
    kernel=ctypes.windll.kernel32
    kernel.GetLogicalProcessorInformationEx(0,None,ctypes.byref(size))
    buffer=ctypes.create_string_buffer(size.value)
    offset=0
    physical=0
    if kernel.GetLogicalProcessorInformationEx(0,buffer,ctypes.byref(size)):
        while offset<size.value:
            entry=ctypes.c_ulong.from_buffer(buffer,offset+4).value
            assert entry>=8
            offset+=entry
            physical+=1
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in
                     ("phys","avail","page","avail_page","virtual","avail_virtual","extended")]
    mem=Memory()
    mem.length=ctypes.sizeof(mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    info=dict(os=platform.platform(),cpu=cpu,logical_threads=os.cpu_count(),
        physical_cores=physical or None,
        gpu=command("nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"),
        memory_total_bytes=mem.phys,memory_available_bytes_when_recorded=mem.avail,python=sys.version,duckdb=duckdb.__version__,
        pandas=pd.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,catboost=catboost.__version__,device="CPU",
        model_threads=2,duckdb_threads=4,seed=42,rss_peak=None)
    (OUT/"computation_environment.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    cols=[]
    for code,p in features_frames.items():
        for group, names in features(p).items():
            for k in names:
                v=p[k]
                cols.append(dict(code=code,group=group,feature=k,n=len(v),missing=v.isna().sum(),zero=v.eq(0).sum(),
                                 defined_state_count=v.eq(1).sum() if k.endswith("_defined") else np.nan))
    save(cols,"category_feature_quality")


def verify(m,names):
    check=[]
    def note(label,value): check.append(dict(check=label,passed=bool(value)))
    a=read("model_training_runtime")
    note("Every rolling training fold ends before prediction",(a["last"]<a.month).all())
    note("Full candidate counts match within category-month",m.groupby(["code","month"]).candidates.nunique().eq(1).all())
    note("No official category-month outside evaluation scope",m.month.min()=="2025-01" and m.month.max()=="2026-10")
    note("Lambdas use rank score only",m[m.model.str.contains("lambda|joint_selected_rank")].unit.eq("rank_score").all())
    audit=read("category_zero_value_audit")
    note("Natural zero cause partition",(audit.no_records==audit.before_first+audit.gap_recent+audit.long_inactive).all())
    note("No overlap aggregate in cross-category training",not m[m.model.str.startswith("joint_")].code.eq(WH).any())
    market=read("category_market_summary")
    official=market[market.code.ne(WH)]
    note("Statewide signed bottles reconcile",(official.net==official.positive-official.returns).all() and official.lines.sum()==14938193)
    wh=official[official.code.str.startswith("101")]
    total=market[market.code.eq(WH)].iloc[0]
    note("Whiskey aggregate each component once",wh.lines.sum()==total.lines and wh.net.sum()==total.net)
    meta=OUT.parent/"stage3/official_2026_11/manifest.json"
    d=json.loads(meta.read_text(encoding="utf-8"))
    wanted={**d["data_sha256"],d["model_file"]:d["model_sha256"],**{str(meta.parent/k):v for k,v in d["file_sha256"].items()}}
    rows=[]
    for p,w in wanted.items():
        with open(p,"rb") as f:
            have=hashlib.file_digest(f,"sha256").hexdigest()
        rows.append(dict(path=p,expected=w,actual=have,passed=w==have))
    save(rows,"november_freeze_verification")
    note("Six November hashes match original",len(rows)==6 and all(x["passed"] for x in rows))
    save(check,"leakage_test_results")
    assert all(x["passed"] for x in check)


def figures(chosen,names):
    os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=dict(zip(names.code,names.name,strict=True))
    def mark(code):
        return {"whiskey_all":"All whiskey","1022200":"Agave","1011200":"Bourbon","1012100":"Canadian",
                "1031100":"Vodka","1031200":"Flavored vodka","1081600":"Whiskey liqueur"}.get(code,code)
    p=read("category_market_summary").nlargest(17,"net").sort_values("net")
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    ax.barh(p.category_name,p.net/1e6,color=np.where(p.code.eq(WH),"#c06a2b","#235577"))
    ax.set_xlabel("Net wholesale bottles, million (2021–Oct 2026)")
    fig.savefig(OUT/"market_volume.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout="constrained")
    for period,color in ((2025,"#236180"),(2026,"#ba6227")):
        x=chosen[chosen.split.astype(int).eq(period)].copy()
        x["short"]=x.code.map(mark)
        for col,ax in (("changes",axes[0,1]),("net",axes[0,2])):
            ax.scatter(x[col]/(1e6 if col=="net" else 1),x.delta_precision*100,c=color,label=str(period))
            for row in x.itertuples():
                if period==2026 or row.code in ("1031200","1031100"):
                    ax.annotate(mark(row.code),(getattr(row,col)/(1e6 if col=="net" else 1),row.delta_precision*100),
                                xytext=(3,4),textcoords="offset points",fontsize=6)
            ax.margins(x=.14,y=.12)
            ax.set(xlabel="Net bottles (million)" if col=="net" else "Monthly entries into Top 10",ylabel="Precision gain (pp)")
        a=axes[0,0]
        b=axes[1,0]
        index=np.arange(len(x))+(period-2025)*.24
        a.bar(index,x.delta_precision*100,.23,label=str(period),color=color)
        b.scatter(index,x.precision*100,label=f"ML {period}",color=color)
        b.scatter(index,(x.precision-x.delta_precision)*100,label=f"Baseline {period}",marker="x",color=color)
        for ax in (a,b):
            ax.set_xticks(np.arange(len(x)),x.short,rotation=50,fontsize=7)
    axes[0,0].set_ylabel("Precision gain (pp)");axes[1,0].set_ylabel("Precision (%)")
    for ax in axes.ravel()[:4]:
        ax.legend(fontsize=6)
    ab=read("category_feature_ablation")
    z=(ab[ab.split.eq(2025)].pivot(index="code",columns="model",values="increment_ndcg")*100)
    image=axes[1,1].imshow(z.to_numpy()[:,1:],aspect="auto",cmap="RdBu",vmin=-1.4,vmax=1.4)
    axes[1,1].set_yticks(np.arange(len(z)),[mark(k) for k in z.index],fontsize=7)
    axes[1,1].set_xticks(np.arange(6),["G2","G3","G4","G5","G6","G7"])
    fig.colorbar(image,ax=axes[1,1],label="Validation NDCG increment (pp)")
    t=read("runtime_summary").groupby("family")["median"].median()
    axes[1,2].barh(t.index,t,color="#235577")
    axes[1,2].set_xlabel("Median category-level median fit seconds")
    fig.savefig(OUT/"comparative_findings.png",dpi=175);plt.close(fig)


def run():
    spec=read("selected_categories")
    names=spec.code.tolist()
    panels={code:read_parquet(CACHE/f"panel_{code}.parquet") for code in names}
    base=pd.concat([p[["code","month","item_no","actual_qty","last","mase_scale","rmsse_scale"]]
           for p in panels.values()],ignore_index=True)
    all_preds=pd.concat([read_parquet(CACHE/f"pred_{code}.parquet") for code in [*names,"joint"]],ignore_index=True)
    p=all_preds.merge(base,on=["code","month","item_no"],validate="many_to_one")
    assert len(p)==len(all_preds)
    truth=read_parquet(CACHE/"truth.parquet")
    m,d,e,ch=competition(p,truth)
    save(m,"category_monthly_metrics")
    save(ch,"category_rank_change_metrics")
    d.to_csv(OUT/"top_rank_predictions.csv",index=False)
    agg,chosen,bmap,amap=summaries(m,e)
    cases(d,truth,amap,bmap)
    infrastructure(names,panels)
    verify(m,names)
    figures(chosen,spec)


if __name__=="__main__":
    run()
