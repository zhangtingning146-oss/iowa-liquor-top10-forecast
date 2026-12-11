"""Evidence-first plots built exclusively from saved result files."""
import json
import os

import numpy as np
import pandas as pd

from .feature_study_data import OUT,CACHE


def read(name):
    return pd.read_csv(OUT/(name+".csv"),dtype={"code":str})


def run():
    os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    corr=read("feature_correlation_pooled").query("code=='1022200' and method=='pearson'").set_index("left")
    within=read("feature_correlation_sku").query("code=='1022200' and method=='pearson'").set_index("left")
    names=list(corr.index)
    vif=read("feature_vif").query("code=='1022200' and set=='original' and scope=='numeric_design'")
    fig,ax=plt.subplots(1,3,figsize=(14,5.4),layout="constrained")
    for a,p,title in [(ax[0],corr,"Pooled Pearson"),(ax[1],within,"Within-SKU Pearson")]:
        im=a.imshow(p.reindex(columns=names).to_numpy(dtype=float),cmap="RdBu",vmin=-1,vmax=1)
        a.set_title(title)
        a.set_xticks(np.arange(0,len(names),5),[names[i].replace("g1_","") for i in range(0,len(names),5)],rotation=70,fontsize=7)
        a.set_yticks(np.arange(0,len(names),5),[names[i].replace("g1_","") for i in range(0,len(names),5)],fontsize=7)
    fig.colorbar(im,ax=ax[:2],shrink=.82)
    active=vif.vif.dropna()
    capped=np.minimum(active,1e4)
    ax[2].hist(np.log10(capped),bins=np.arange(0,4.25,.25),color="#235677")
    ax[2].set(title=f"Numeric VIF · {np.isinf(active).sum()} infinite",xlabel="log10(VIF), clipped at 4",ylabel="Columns")
    fig.savefig(OUT/"correlation_and_vif.png",dpi=165)
    plt.close(fig)

    alias={"1022200":"Agave","1031100":"US vodka","1031200":"Flavored vodka","1011200":"Bourbon",
           "1012100":"Canadian","1081600":"Whiskey liqueur","whiskey_all":"All whiskey"}
    fig,grid=plt.subplots(2,3,figsize=(15,8.4),layout="constrained")
    axes=grid.ravel()
    ab=read("single_feature_ablation").query("code=='1022200' and split==2025 and family=='ridge'").sort_values("delta_ndcg_original")
    take=pd.concat([ab.head(5),ab.tail(5)]).drop_duplicates("hash")
    axes[0].barh([json.loads(x)[0] for x in take["drop"]],take.delta_ndcg_original*100,color=np.where(take.delta_ndcg_original>=0,"#247354","#b3613c"))
    axes[0].set(xlabel="Validation NDCG change (pp)",title="Agave · single feature omitted")
    trials=read("complete_trial_ledger")
    a=trials[trials.code.eq("1022200")&trials.month.str.startswith("2025")&trials.status.eq("ok")]
    fixed_sets = a[
        a.family.eq("ridge")
        & a.all_stages.str.contains(r"(?:^|;)(?:complexity|original)(?:;|$)")
    ]
    for (_, name), group in fixed_sets.groupby(["hash", "set"]):
        if group.month.nunique() == 12:
            axes[1].scatter(group.raw_features.mean(), group.ndcg.mean(), label=name, s=22)
    axes[1].set(xlabel="Raw feature count",ylabel="Validation NDCG",title="Agave · fixed Ridge architecture")
    axes[1].legend(fontsize=7,ncol=2)
    rr=read("ridge_alpha_search").query("split==2025 and n==12 and family=='ridge' and set=='original'").copy()
    rr["alpha"]=rr.params.map(lambda j:json.loads(j).get("alpha"))
    rr=rr[rr.alpha.notna()&rr.window.astype(str).eq("24")&~rr.normalized].sort_values("alpha")
    for code,g in rr.groupby("code"):
        axes[2].plot(g.alpha,g.ndcg,marker=".",lw=1,label=alias.get(code,code))
    axes[2].set(xscale="log",xlabel="Ridge alpha",ylabel="Validation NDCG",title="Regularization by category")
    axes[2].legend(fontsize=6,ncol=2)
    l=a[a.family.eq("lasso")].groupby("params",as_index=False).agg(nonzero=("nonzero","mean"),ndcg=("ndcg","mean"))
    l["alpha"]=l.params.map(lambda j:json.loads(j)["alpha"])
    l=l.sort_values("alpha")
    axes[3].plot(l.alpha,l.nonzero,".-",color="#235677")
    axes[3].set(xscale="log",xlabel="Lasso alpha",ylabel="Mean nonzero encoded coefficients",title="Agave · sparsity")
    tree=read("tree_joint_parameter_search").query("code=='1011200' and family=='lgb_rank' and split==2025")
    for n,g in tree.groupby("n"):
        axes[4].scatter(g.train_seconds/g.n,g.ndcg,label=f"{n} origins",s=13,alpha=.6)
    axes[4].set(xlabel="Fit sec per origin",ylabel="Validation NDCG",title="Bourbon · rank search cost")
    axes[4].legend(fontsize=7)
    four=read("feature_parameter_joint_comparison").query("family=='ridge' and split==2026")
    r=four.pivot(index="code",columns="arm",values="ndcg").rename(index=alias)
    r.plot.bar(ax=axes[5],width=.85)
    axes[5].set(xlabel="",ylabel="Exploratory NDCG",title="Architecture × hyperparameter ablation")
    axes[5].tick_params(axis="x",labelsize=7,rotation=50)
    axes[5].legend(["A · full","B · full tuned","C · compact","D · compact tuned"],fontsize=6)
    for a0 in axes:
        a0.grid(alpha=.18,axis="y")
    fig.savefig(OUT/"optimization_comparison.png",dpi=175)
    plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    settings=read("tree_single_parameter_sensitivity")
    rank=read("ranking_parameter_search")
    for a0,table,code,family,key in [
       (ax[0],settings,"1011200","lgb_rank","n_estimators"),
       (ax[1],settings,"1031100","cat_reg","depth"),
       (ax[2],rank,"1011200","lgb_rank","lambdarank_truncation_level")]:
        vs=table[table.code.eq(code)&table.family.eq(family)&table.split.eq(2025)&table.label.eq("linear")].copy()
        vs["value"]=vs.params.map(lambda x:json.loads(x).get(key))
        vs=vs.dropna(subset=["value"]).sort_values("value")
        for origins,part in vs.groupby("n"):
            a0.scatter(part.value,part.ndcg,label=f"{origins} validation origins",s=24)
        a0.set(xlabel=key,ylabel="NDCG@10",title=alias[code]+" · "+family)
        a0.legend(fontsize=7)
        a0.grid(alpha=.18)
    fig.savefig(OUT/"tree_parameter_sensitivity.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    run()
