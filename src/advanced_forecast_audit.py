"""Reconcile data lineage and evaluation coverage, independent of November outcomes."""
from datetime import datetime
import hashlib
import json
import platform
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .advanced_forecast_data import CACHE,CODES,OUT,ORIGIN,asof_records
from .advanced_forecast_report import PRIOR,digest,save,verify_original
from .advanced_forecast_models import MONTHS,read_parquet
from .cross_category_data import archive


def run():
    audits=[]
    coverage=[]
    features=[]
    olddir=OUT.parent/"cross_category_study"
    screening=pd.read_csv(olddir/"category_market_summary.csv",dtype={"code":str})
    screening["role"]=np.select([screening.code.eq("1022200"),screening.code.isin(CODES)],
                               ["original_course_category","cross_category_extension"],default="screened_reference")
    save("category_topic_selection_evidence",screening)
    originals=verify_original()
    with archive() as c:
        asof_records(c,ORIGIN)
        fields=c.sql("describe clipped").df().column_name.tolist()
        raw=c.sql("select count(*),min(ordered_on),max(ordered_on) from clipped").fetchone()
        geo=c.sql("""SELECT fips, upper(trim(county_name)) county, count(*) AS lines
           FROM clipped WHERE fips IS NOT NULL AND county_name IS NOT NULL GROUP BY ALL""").df()
    pop=pd.read_csv(OUT/"iowa_2020_census_counties.csv",dtype={"fips":str})
    joined=geo.merge(pop,on="fips",suffixes=("_source","_census"))
    norm=lambda s:s.str.upper().str.replace(r"[^A-Z]","",regex=True)
    joined["matches"]=norm(joined.county_source).eq(norm(joined.county_census))
    save("county_crosswalk_validation",joined)
    tests={"six original hashes":originals.passed.all(),
      "read-only order cutoff":"2026-10-01"<=str(raw[2])<ORIGIN+"-01",
      "census source 99 counties statewide official total":len(pop)==99 and pop.population.sum()==3190369,
      "all transaction county FIPS mapped":geo.fips.nunique()==joined.fips.nunique(),
      "dominant county label matches for every FIPS":joined.sort_values("lines").drop_duplicates("fips",keep="last").matches.all()}
    cov=pd.read_csv(olddir/"category_candidate_coverage.csv",dtype={"code":str})
    for c in CODES:
        path=CACHE/f"panel_{c}.parquet"
        p=read_parquet(path)
        p.month=p.month.astype(str)
        history=p[p.month.lt(ORIGIN)]
        n=p[p.month.eq(ORIGIN)]
        audits.append(dict(code=c,source_rows=raw[0],source_first=raw[1],source_last=raw[2],
            panel_source=f"cross_category_study/panel_{c}.parquet",local_path=str(path),sha256=digest(path),
            labelled_rows=len(history),no_order_label_rows=int(history.observed.eq(0).sum()),
            observed_net_zero=int((history.observed.eq(1)&history.actual_qty.eq(0)).sum()),
            negative_label_rows=int(history.actual_qty.lt(0).sum()),november_candidate_rows=len(n)))
        tests[f"{c} target labels withheld"]=n[["actual_rank","actual_qty","observed"]].isna().all().all()
        tests[f"{c} key unique"]=not p.duplicated(["month","item_no"]).any()
        tests[f"{c} no-order labels natural zero"]=history[history.observed.eq(0)].actual_qty.eq(0).all()
        tests[f"{c} prior-appearance sequence stays unknown"]=bool(p.seq12.isna().any())
        comparison=history[history.month.isin(MONTHS)].groupby("month").size().rename("actual_n").reset_index().merge(
            cov[(cov.code.eq(c))&cov.window.eq(6)][["month","n","hits"]],on="month")
        tests[f"{c} identical 22 candidate counts"]=len(comparison)==22 and comparison.actual_n.eq(comparison.n).all()
        coverage.append(comparison.assign(code=c))
        for k in [x for x in p if x.startswith(("region_","store_","peer_","new_price_","rank_"))]:
            for phase,v in (("historical",history),("retrospective_candidates",n)):
                values=v[k].replace([np.inf,-np.inf],np.nan)
                features.append(dict(code=c,phase=phase,feature=k,rows=len(values),missing=int(values.isna().sum()),
                   mean=values.mean(),p50=values.median(),p95=values.quantile(.95),inf=int(np.isinf(v[k]).sum())))
    save("store_heterogeneity_features",pd.DataFrame(features).query("feature.str.startswith('store_')",engine="python"))
    save("new_feature_value_audit",features)
    save("panel_provenance",audits)
    save("candidate_coverage",pd.concat(coverage,ignore_index=True))
    save("same_spec_price_audit",pd.concat([pd.read_csv(OUT/f"price_audit_{c}.csv",dtype={"code":str}) for c in sorted(CODES)],ignore_index=True))
    rows=pd.concat([pd.read_csv(OUT/f"monthly_{tag}{c}.csv",dtype={"code":str}) for c in CODES
                    for tag in ("","extra_","prior_baselines_")],ignore_index=True)
    timed=rows[rows["last"].notna()]
    tests["all supervised fits ended before target month"]=timed["last"].lt(timed.month).all()
    tests["all rank predictions lack bottle MAE"]=rows[rows.kind.eq("rank")].mae.isna().all()
    tests["failed fits absent"]=not rows.status.eq("failed").any()
    tests["all model monthly combinations unique"]=not rows.duplicated(["code","month","model"]).any()
    save("leakage_test_results",[{"check":key,"passed":bool(value)} for key,value in tests.items()])
    if not all(tests.values()):
        raise ValueError([key for key,value in tests.items() if not value])
    save("external_variable_availability",[
      dict(variable="2020 decennial county population",used=True,first_release="2021-08-12",
        detail="99 Iowa counties. Positive bottles weight joined county populations. Unknown coverage retained.",
        url="https://sos.iowa.gov/elections/pdf/2020census/counties.pdf"),
      dict(variable="annual population change",used=False,detail="Release vintages exist. No full dated series joined in this experiment.",
        url="https://www.census.gov/programs-surveys/popest/data/tables.html"),
      dict(variable="county unemployment",used=False,detail="LAUS linked geography is appropriate. Historical revised series is insufficient as point-in-time vintage.",
        url="https://www.bls.gov/lau/laufaq.htm"),
      dict(variable="county personal income and economic activity",used=False,detail="Annual release lag and revisions. No verified point-in-time panel assembled.",
        url="https://www.bea.gov/sites/default/files/methodologies/BEA-Local-Area-Personal-Income-and-Employment-Concepts-and-Methods.pdf"),
      dict(variable="local alcohol restrictions or events",used=False,detail="Local authorities can impose compatible restrictions. No dated county-wide panel showing impact on state wholesale purchases.",
        url="https://revenue.iowa.gov/resources/law-policy-information/alcohol-laws")])
    import torch
    import sklearn
    import lightgbm
    import catboost
    import duckdb
    from .advanced_forecast_neural import SequenceNet
    p={"python":platform.python_version(),"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),
       "sklearn":sklearn.__version__,"lightgbm":lightgbm.__version__,"catboost":catboost.__version__,
       "duckdb":duckdb.__version__,"device":"CPU","seed":[42,73],"archive_source_columns":fields,
       "gpu_note":"RTX 4060 Laptop GPU detected by nvidia-smi. Installed PyTorch build is CPU-only. No GPU timing measured.",
       "logged_at":datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    (OUT/"computation_environment.json").write_text(json.dumps(p,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
