"""Immutable inputs and reproducible feature views for the optimization study."""
from pathlib import Path

from .adaptive_probability import read_parquet
from .cross_category_data import CACHE as SOURCE
from .cross_category_models import LEAN,features
from .system_study_models import choose_columns

OUT=Path("outputs/feature_hyperparameter_study")
CACHE=Path("data/processed/feature_hyperparameter_study")
CODES=("1022200","1031100","1031200","1011200","1012100","1081600","whiskey_all")
PRIMARY=CODES[:4]
MONTHS=tuple([f"2025-{i:02d}" for i in range(1,13)]+[f"2026-{i:02d}" for i in range(1,11)])
RANKS=SOURCE/"truth.parquet"


def load(code):
    p=read_parquet(SOURCE/f"panel_{code}.parquet").sort_values(["month","item_no"]).reset_index(drop=True)
    g=features(p)
    core=sum((g[f"g{i}"] for i in range(1,5)),[])
    if code=="1022200":
        old=read_parquet(Path("data/processed/forecast_deepening_panel.parquet"))
        original=choose_columns(old,"D")
        for k in set(original)&set(p):
            p=p.rename(columns={k:"cross__"+k})
        p=p.merge(old[["month","item_no",*original,"int_positive","int_lines"]],on=["month","item_no"],validate="1:1")
        assert len(p)==19265
        core=[f"cross__{k}" if k in original else k for k in core]
    else:
        original=core+["g5_stores","g5_stores3","g5_lines","g5_intensity"]
    assert len(original)==44
    raw={"original":original,"daily":core+list(LEAN),"store":core+g["g5"],
         "extended":core+g["g5"]+g["g6"]+g["g7"]}
    raw["flow"]=original+["int_positive","int_lines"] if code=="1022200" else original
    core10=["g1_lag1","g1_lag12","g1_mean3","g1_mean12","g1_recency","g1_share","g2_ml","g4_sin","g4_cos","g5_stores"]
    raw["flow"]=original+["int_positive","int_lines"] if code=="1022200" else original
    core10=[(f"cross__{k}" if code=="1022200" and f"cross__{k}" in p else k) for k in core10]
    raw["core10"]=core10
    raw["core18"]=list(dict.fromkeys(core10+["g5_stores3","d_net14","w_slope4","s_growth14","g7_price",
                                           "g5_lines","g3_threshold","d_active28"]))
    raw["core26"]=list(dict.fromkeys(raw["core18"]+["g1_lag2","g1_lag6","g1_std6","g1_count6","g3_hhi","g5_repeat","d_net28","g2_pack"]))
    raw["core26"]=[k if k in p and (code!="1022200" or f"cross__{k}" not in p) else f"cross__{k}" for k in raw["core26"]]
    return p,raw
