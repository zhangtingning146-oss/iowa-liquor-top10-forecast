"""Run rolling-origin experiments and optionally freeze the November forecast."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DB_PATH, ROOT
from .stage3_data import FIRST, LOCAL, OUT, TARGET, features, read_and_audit, save

SEED = 42
WINDOWS = (24, 36, 48, None)
BASE = {"last_month": "base_last", "mean3": "base_avg3", "weighted6": "base_weight6"}
FAMILIES = ("ridge", "lgb_reg", "lgb_rank")
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDCG = np.arange(10, 0, -1) @ DISCOUNT
META = {"month", "item_no", "item_name", "source_max_month", "actual_rank", "actual_bottles",
        "recorded_bottles", "actual_observed", *BASE.values()}


def labels(frame):
    return (11 - frame.actual_rank).clip(lower=0, upper=10).fillna(0).astype(int)


def fit_score(family, train, target, variant="full"):
    if family in BASE:
        return target[BASE[family]].to_numpy(), None, [BASE[family]]
    if train.empty or train.month.max() >= target.month.min():
        raise ValueError("Training labels must precede the target month")
    exclusions = {"no_price": ("p_",), "no_stores": ("s_",),
                  "no_demand": ("d_", "history_count", "previous_top10", "recency"),
                  "demand_only": ("p_", "s_", "vendor", "pack", "bottle_volume_ml", "spec_count")}
    columns = [c for c in target if c not in META and not c.startswith(exclusions.get(variant, ()))]
    cat = [c for c in columns if c == "vendor"]
    num = [c for c in columns if c not in cat]
    encode = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                   StandardScaler()), num),
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat),
    ], verbose_feature_names_out=False)
    x = encode.fit_transform(train[columns])
    y = train.recorded_bottles
    z = encode.transform(target[columns])
    if family == "ridge":
        model = Ridge(alpha=30)
        model.fit(x, y)
    else:
        params = dict(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=35,
                      reg_lambda=3, random_state=SEED, n_jobs=2, deterministic=True,
                      force_col_wise=True, verbosity=-1)
        if family == "lgb_reg":
            model = lgb.LGBMRegressor(**params)
            model.fit(x, y, feature_name=encode.get_feature_names_out().tolist())
        else:
            model = lgb.LGBMRanker(objective="lambdarank", label_gain=list(range(11)),
                                   lambdarank_truncation_level=13, **params)
            model.fit(x, labels(train), group=train.groupby("month", sort=False).size().tolist(),
                      feature_name=encode.get_feature_names_out().tolist())
    prediction = model.booster_.predict(z, num_threads=2) if hasattr(model, "booster_") else model.predict(z)
    return prediction, (encode, model), columns


def rank(frame, scores):
    scored = frame.assign(score=scores).sort_values(["score", "base_last", "item_no"],
                                                      ascending=[False, False, True]).copy()
    scored["predicted_rank"] = np.arange(1, len(scored) + 1)
    return scored


def evaluate(scored, family):
    top = scored.head(10)
    hits = int(top.actual_rank.le(10).sum())
    newcomer = scored.actual_rank.le(10) & scored.base_last.lt(-10)
    return dict(hits=hits, precision=hits / 10, ndcg=float(labels(top).to_numpy() @ DISCOUNT / IDCG),
                pool_coverage=scored.actual_rank.le(10).sum() / 10,
                entrant_in_pool=int(newcomer.sum()),
                entrant_hits=int((newcomer & scored.predicted_rank.le(10)).sum()),
                mae=float((scored.score - scored.recorded_bottles).abs().mean())
                if family in ("ridge", "lgb_reg", "mean3", "weighted6") else None)


def build_panel(month, spec):
    frames = []
    for origin in pd.period_range(FIRST+6, TARGET, freq="M"):
        x = features(month, spec, origin)
        if origin < TARGET:
            truth = month.loc[month.month.eq(origin), ["item_no", "rank", "bottles"]]
            x = x.merge(truth.rename(columns={"rank": "actual_rank", "bottles": "actual_bottles"}),
                        how="left", on="item_no", validate="1:1")
            x["actual_observed"] = x.actual_rank.notna()
            x["recorded_bottles"] = x.actual_bottles.fillna(0)
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def run(panel, truth):
    validation = pd.period_range("2025-01", "2025-12", freq="M")
    test = pd.period_range("2026-01", "2026-10", freq="M")
    results, details, cached = [], [], {}

    def fold(period, family, window, variant, split, detail=False):
        target = panel[panel.month.eq(period)]
        train = panel[panel.month.lt(period)]
        if window:
            train = train[train.month.ge(period - window)]
        key = (period, family, train.month.min() if family not in BASE else None, variant)
        if key not in cached:
            prediction, _, _ = fit_score(family, train, target, variant)
            cached[key] = rank(target, prediction)
        scored = cached[key]
        if detail:
            cols = ["month", "item_no", "item_name", "pack", "bottle_volume_ml", "score",
                    "predicted_rank", "actual_rank", "actual_bottles", "actual_observed"]
            details.append(scored[cols].assign(model=family))
        results.append(dict(split=split, month=str(period), model=family, window=window or "all",
                            variant=variant, train_months=train.month.nunique() if family not in BASE else 0,
                            candidates=len(target), **evaluate(scored, family)))
        return scored

    print("2025 rolling validation", flush=True)
    for family in BASE:
        for period in validation:
            fold(period, family, None, "full", "validation")
    for family in FAMILIES:
        for window in WINDOWS:
            for period in validation:
                fold(period, family, window, "full", "validation")
    valid = pd.DataFrame(results)
    windows = (valid[valid.model.isin(FAMILIES)].groupby(["model", "window"], sort=False)
               .agg(precision=("precision", "mean"), ndcg=("ndcg", "mean"),
                    min_train_months=("train_months", "min"), max_train_months=("train_months", "max"))
               .reset_index())
    # Stable order prefers all when a capped window has the identical available history.
    windows["tie"] = windows.window.map({24: 1, 36: 2, 48: 3, "all": 4})
    best_windows = windows.sort_values(["ndcg", "precision", "tie"], ascending=False).drop_duplicates("model")
    save(windows.drop(columns="tie"), "window_comparison.csv")
    chosen_windows = {r.model: (None if r.window == "all" else int(r.window))
                      for r in best_windows.itertuples()}
    for family in FAMILIES:
        for variant in ("no_price", "no_stores", "no_demand", "demand_only"):
            for period in validation:
                fold(period, family, chosen_windows[family], variant, "ablation")
    selected_rows = []
    all_valid = pd.DataFrame(results)
    for family in (*BASE, *FAMILIES):
        window = chosen_windows.get(family)
        options = all_valid[(all_valid.model == family) & (all_valid.window == (window or "all"))]
        summary = options.groupby("variant", sort=False)[["ndcg", "precision"]].mean().reset_index()
        best = summary.sort_values(["ndcg", "precision"], ascending=False, kind="stable").iloc[0]
        selected_rows.append(dict(model=family, window=window or "all", **best.to_dict()))
    selection = pd.DataFrame(selected_rows).sort_values(["ndcg", "precision"], ascending=False, kind="stable")
    save(selection, "validation_selection.csv")
    winner = selection.iloc[0].to_dict()

    print("2026 independent rolling test", flush=True)
    winner_rows = []
    for row in selection.itertuples():
        for period in test:
            scored = fold(period, row.model, None if row.window == "all" else int(row.window),
                          row.variant, "test", detail=True)
            if row.model == winner["model"]:
                winner_rows.append(scored)
    # The following test diagnostics use frozen validation choices.
    for family in FAMILIES:
        for variant in ("full", "no_price", "no_stores", "no_demand", "demand_only"):
            for period in test:
                fold(period, family, chosen_windows[family], variant, "ablation_test")
    metrics = pd.DataFrame(results)
    save(metrics, "monthly_metrics.csv")
    agg = dict(precision=("precision", "mean"), ndcg=("ndcg", "mean"), mae=("mae", "mean"),
               pool_coverage=("pool_coverage", "mean"), entrant_hits=("entrant_hits", "sum"),
               entrant_in_pool=("entrant_in_pool", "sum"))
    test_metrics = metrics[metrics.split.eq("test")].groupby("model").agg(**agg).reset_index()
    baseline = test_metrics.set_index("model").loc["last_month"]
    for metric in ("precision", "ndcg"):
        test_metrics[f"delta_{metric}_vs_last_month"] = test_metrics[metric] - baseline[metric]
    save(test_metrics, "model_comparison.csv")
    selected_full = metrics.merge(best_windows[["model", "window"]], on=["model", "window"])
    ablation = selected_full[(selected_full.split.eq("validation") & selected_full.variant.eq("full")) |
                             selected_full.split.isin(["ablation", "ablation_test"])].copy()
    ablation["split"] = ablation.split.map({"validation": "validation", "ablation": "validation",
                                           "ablation_test": "test"})
    save(ablation.groupby(["split", "model", "variant"]).agg(**agg).reset_index(), "ablation.csv")
    detail = pd.concat(details, ignore_index=True)
    save(detail, "test_predictions_all.csv", LOCAL)
    actual_top = truth[truth.month.isin(test) & truth["rank"].le(10)]
    top_rows = []
    for family in selection.model:
        d = detail[detail.model.eq(family)]
        missing = actual_top.merge(d[["month", "item_no"]], on=["month", "item_no"], how="left", indicator=True)
        missing = missing[missing._merge.eq("left_only")][["month", "item_no", "rank", "bottles"]]
        missing = missing.rename(columns={"rank": "actual_rank", "bottles": "actual_bottles"}).assign(model=family)
        top_rows.extend([d[d.predicted_rank.le(10) | d.actual_rank.le(10)], missing])
    save(pd.concat(top_rows, ignore_index=True), "test_top10_details.csv")
    errors = pd.concat(winner_rows)
    errors = errors[errors.actual_rank.le(10) & errors.predicted_rank.gt(10)].copy()
    errors["rank_gap"] = errors.predicted_rank - errors.actual_rank
    save(errors.sort_values("rank_gap", ascending=False).drop_duplicates("item_no").head(5),
         "error_cases.csv")
    return winner


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def freeze(panel, winner):
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    destination = OUT / "official_2026_11"
    if destination.exists():
        raise FileExistsError("Official forecast already exists")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    changed = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "requirements.txt"],
                                      cwd=ROOT, text=True).strip()
    if changed:
        raise RuntimeError("Commit source and requirements before freezing")
    family, variant = winner["model"], winner["variant"]
    target = panel[panel.month.eq(TARGET)]
    # Preserve the selected rolling recipe in backtests; the official refit uses all legal history.
    train = panel[panel.month.lt(TARGET)]
    scores, fitted, columns = fit_score(family, train, target, variant)
    scored = rank(target, scores)
    result = scored[["predicted_rank", "item_no", "item_name", "pack", "bottle_volume_ml", "score"]].copy()
    result = result.rename(columns={"score": "predicted_net_bottles" if family in ("ridge", "lgb_reg") else "ranking_score"})
    result["model"] = family
    model_file = LOCAL / "model_2026_11.joblib"
    with model_file.open("xb") as handle:
        joblib.dump(dict(model=family, fitted=fitted, columns=columns, seed=SEED,
                         baseline_column=BASE.get(family)), handle)
    destination.mkdir(exist_ok=False)
    save(result.head(10), "prediction_top10_2026_11.csv", destination)
    save(result, "prediction_all_2026_11.csv", destination)
    parameters = fitted[1].get_params() if fitted else {"baseline": BASE[family]}
    manifest = dict(generated_at=now.isoformat(), target_month=str(TARGET), transaction_cutoff="2026-10-31",
                    official_snapshot_last_order="2026-10-30", git_commit=commit, seed=SEED,
                    selection=winner, model_parameters=parameters, feature_columns=columns,
                    training_first_month=str(train.month.min()), training_last_month=str(train.month.max()),
                    training_rows=len(train), candidates=len(result),
                    data_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                 [DB_PATH, DB_PATH.parent/"modeling_monthly.parquet", LOCAL/"panel_v3.parquet"]},
                    file_sha256={p.name: digest(p) for p in sorted(destination.glob("*.csv"))},
                    model_file=str(model_file.relative_to(ROOT)), model_sha256=digest(model_file))
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if fitted:
        e, m = fitted
        importance = m.booster_.feature_importance("gain") if hasattr(m, "booster_") else np.abs(m.coef_)
        save(pd.DataFrame({"feature": e.get_feature_names_out(), "importance": importance})
             .sort_values("importance", ascending=False), "feature_importance.csv")
    print(result.head(10).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze and ((OUT / "official_2026_11").exists() or (LOCAL / "model_2026_11.joblib").exists()):
        raise FileExistsError("Existing official forecast or model; use an isolated checkout to reproduce")
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        print("Auditing DuckDB and building point-in-time data", flush=True)
        month, spec = read_and_audit(con)
        panel = build_panel(month, spec)
        assert len(month) == 15750 and month.month.nunique() == 58
        assert not panel.duplicated(["month", "item_no"]).any()
        assert panel.source_max_month.lt(panel.month).all()
        assert panel.loc[panel.month.eq(TARGET), "actual_rank"].isna().all()
        export = panel.assign(month=panel.month.astype(str), source_max_month=panel.source_max_month.astype(str))
        con.register("stage3_panel", export)
        con.execute("COPY stage3_panel TO ? (FORMAT parquet)", [str(LOCAL / "panel_v3.parquet")])
    winner = run(panel, month)
    print("Validation winner", winner, flush=True)
    if args.freeze:
        freeze(panel, winner)


if __name__ == "__main__":
    main()
