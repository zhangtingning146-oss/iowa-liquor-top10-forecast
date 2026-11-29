"""Reproduce Stage 3 and audit robustness in a new output directory."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import stage3 as s3, stage3_data as data
from .config import DB_PATH, ROOT

FROZEN = ROOT / "outputs/stage3/official_2026_11"
TEST = pd.period_range("2026-01", "2026-10", freq="M")


def verify_frozen(panel):
    manifest_path = FROZEN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = {FROZEN / name: value for name, value in manifest["file_sha256"].items()}
    paths.update({ROOT / name: value for name, value in manifest["data_sha256"].items()})
    model_path = ROOT / manifest["model_file"]
    paths[model_path] = manifest["model_sha256"]
    for path, expected in paths.items():
        if s3.digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    source_commit = manifest["git_commit"]
    for path in ["src/stage3.py", "src/stage3_data.py", "requirements.txt"]:
        old = subprocess.check_output(["git", "rev-parse", f"{source_commit}:{path}"], cwd=ROOT)
        current = subprocess.check_output(["git", "hash-object", f"--path={path}", path], cwd=ROOT)
        if old != current:
            raise ValueError(f"Stage 3 source differs from freeze: {path}")
    for path in [manifest_path, *[p for p in paths if p.parent == FROZEN]]:
        rel = path.relative_to(ROOT).as_posix()
        archived = subprocess.check_output(["git", "show", f"cd32486:{rel}"], cwd=ROOT)
        if archived != path.read_bytes():
            raise ValueError(f"Freeze commit differs: {rel}")
    all_rows = pd.read_csv(FROZEN / "prediction_all_2026_11.csv", dtype={"item_no": str})
    top = pd.read_csv(FROZEN / "prediction_top10_2026_11.csv", dtype={"item_no": str})
    pd.testing.assert_frame_equal(top, all_rows.head(10))
    target = panel[panel.month.eq(data.TARGET)]
    assert len(target) == len(all_rows) == all_rows.item_no.nunique() == manifest["candidates"]
    bundle = joblib.load(model_path)
    encoder, model = bundle["fitted"]
    train = panel[panel.month.lt(data.TARGET)]
    assert len(train) == manifest["training_rows"]
    assert str(train.month.min()) == manifest["training_first_month"]
    assert str(train.month.max()) == manifest["training_last_month"]
    assert model.get_params() == manifest["model_parameters"]
    assert bundle["seed"] == manifest["seed"]
    assert bundle["columns"] == manifest["feature_columns"]
    replay = s3.rank(target, model.predict(encoder.transform(target[bundle["columns"]])))
    refit, _, _ = s3.fit_score("ridge", train, target, "full")
    replay_refit = s3.rank(target, refit)
    for result in (replay, replay_refit):
        assert result.item_no.tolist() == all_rows.item_no.tolist()
        np.testing.assert_allclose(result.score, all_rows.predicted_net_bottles, rtol=1e-9, atol=1e-8)
    return {"verified_files": {str(p.relative_to(ROOT)): h for p, h in paths.items()},
            "source_commit": source_commit, "freeze_commit": "cd32486",
            "scores_replayed": len(replay), "training_months": train.month.nunique(),
            "max_saved_model_abs_error": float(np.max(np.abs(replay.score.to_numpy() - all_rows.predicted_net_bottles))),
            "max_refit_abs_error": float(np.max(np.abs(replay_refit.score.to_numpy() - all_rows.predicted_net_bottles)))}


def compare_replay(output):
    names = ["model_comparison.csv", "monthly_metrics.csv", "test_top10_details.csv",
             "validation_selection.csv", "window_comparison.csv", "ablation.csv", "error_cases.csv"]
    checks = []
    for name in [*names, "test_predictions_all.csv"]:
        original = (data.LOCAL if name == "test_predictions_all.csv" else data.OUT) / name
        before = pd.read_csv(original)
        after = pd.read_csv(output / "replay" / name)
        pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=1e-9, atol=1e-8)
        checks.append({"file": name, "rows": len(before), "match": True})
    pd.DataFrame(checks).to_csv(output / "reproduction.csv", index=False)


def window_and_specs(panel, truth, output):
    choices = pd.read_csv(data.OUT / "validation_selection.csv", dtype={"window": str}).set_index("model")
    rows = []
    validation = pd.period_range("2025-01", "2025-12", freq="M")
    for month in [*validation, *TEST]:
        train, target = panel[panel.month.lt(month)], panel[panel.month.eq(month)]
        for window in (24, None):
            history = train if window is None else train[train.month.ge(month - window)]
            scores, _, _ = s3.fit_score("ridge", history, target)
            rows.append(dict(experiment="ridge_window", month=str(month), model="ridge",
                             setting=str(window or "expanding"), train_months=history.month.nunique(),
                             **s3.evaluate(s3.rank(target, scores), "ridge")))
        if month not in TEST:
            continue
        # Exclusions are origin-specific and rely on prior known specifications.
        changed = target.loc[target.spec_count_to_date.gt(1), "item_no"]
        eligible = target[~target.item_no.isin(changed)].copy()
        actual = truth[(truth.month == month) & ~truth.item_no.isin(changed)].copy()
        actual["restricted_rank"] = actual["rank"].rank(method="first")
        eligible["actual_rank"] = eligible.item_no.map(actual.set_index("item_no").restricted_rank)
        for family, choice in choices.iterrows():
            history = train if choice.window == "all" else train[train.month.ge(month - int(choice.window))]
            scores, _, _ = s3.fit_score(family, history[history.spec_count_to_date.le(1)], eligible, choice.variant)
            rows.append(dict(experiment="exclude_changed_specs", month=str(month), model=family,
                             setting="known_changes_excluded", excluded_candidates=len(changed),
                             excluded_actual_top10=int(truth.loc[truth.month.eq(month) & truth["rank"].le(10),
                                                                  "item_no"].isin(changed).sum()),
                             **s3.evaluate(s3.rank(eligible, scores), family)))
    pd.DataFrame(rows).to_csv(output / "sensitivity_monthly.csv", index=False)


def failure_analysis(panel, truth, output):
    monthly = pd.read_csv(data.OUT / "monthly_metrics.csv")
    test = monthly[monthly.split.eq("test")].copy()
    delta = test.pivot(index="month", columns="model", values=["precision", "ndcg"])
    paired = pd.DataFrame({c: delta[c]["lgb_rank"] - delta[c]["ridge"] for c in ["precision", "ndcg"]})
    paired["ndcg_mean_without_month"] = (paired.ndcg.sum() - paired.ndcg) / (len(paired) - 1)
    paired.to_csv(output / "paired_differences.csv")
    test.sort_values(["model", "ndcg"]).groupby("model").head(2).to_csv(output / "weakest_months.csv", index=False)
    ranks = pd.read_csv(data.LOCAL / "test_predictions_all.csv", dtype={"item_no": str})
    model_ranks = ranks.pivot(index=["month", "item_no"], columns="model", values="predicted_rank").reset_index()
    actual = truth[truth.month.isin(TEST) & truth["rank"].le(10)].copy()
    prior = truth[["month", "item_no", "rank"]].assign(month=lambda f: f.month + 1)
    actual = actual.merge(prior.rename(columns={"rank": "prior_rank"}), on=["month", "item_no"], how="left")
    actual = actual[actual.prior_rank.fillna(100000).gt(10)]
    columns = ["month", "item_no", "item_name", "d_qty_lag1", "d_avg3", "recency", "s_stores", "p_price"]
    cases = actual.merge(panel[columns], on=["month", "item_no"], how="left")
    cases["month"] = cases.month.astype(str)
    cases.merge(model_ranks, on=["month", "item_no"], how="left").to_csv(output / "entrants.csv", index=False)
    coverage = []
    for origin in pd.period_range("2025-01", "2026-10", freq="M"):
        top = truth.loc[truth.month.eq(origin) & truth["rank"].le(10), "item_no"]
        for months in (1, 3, 6):
            pool = truth.loc[truth.month.between(origin - months, origin - 1), "item_no"]
            coverage.append(dict(month=str(origin), months=months, covered=int(top.isin(pool).sum()),
                                 missed_ids=";".join(top[~top.isin(pool)])))
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)


def charts(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison = pd.read_csv(data.OUT / "model_comparison.csv").set_index("model")
    labels = {"last_month": "Previous Top 10", "mean3": "3-month mean", "weighted6": "6-month weighted",
              "ridge": "Ridge", "lgb_reg": "LightGBM reg.", "lgb_rank": "LambdaRank"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, title in zip(axes, ["precision", "ndcg"], ["Precision@10", "NDCG@10"], strict=True):
        values = comparison[field].rename(index=labels).sort_values()
        bars = ax.barh(values.index, values.values, color="#2a657d")
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_xlim(0, 1.08)
        ax.set_title(title)
    fig.suptitle("Iowa tequila | January–October 2026 rolling test")
    fig.savefig(output / "model_comparison.png", dpi=170)
    plt.close(fig)
    frame = pd.read_csv(data.OUT / "monthly_metrics.csv")
    frame = frame[frame.split.eq("test")]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for name, group in frame.groupby("model"):
        for ax, field, title in zip(axes, ["precision", "ndcg"], ["Precision@10", "NDCG@10"], strict=True):
            ax.plot(group.month, group[field], marker="o", markersize=3, label=labels[name])
            ax.set_ylabel(title)
            ax.grid(alpha=.2)
    axes[0].legend(ncol=3, fontsize=8)
    fig.suptitle("Iowa tequila | Monthly out-of-sample performance")
    fig.savefig(output / "monthly_performance.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    replay = output / "replay"
    replay.mkdir()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        # Redirect all Stage 3 writers into this new run, including large intermediates.
        original_save, original_local = data.save, data.LOCAL
        try:
            data.save = lambda frame, name: original_save(frame, name, replay)
            data.LOCAL = replay
            truth, spec = data.read_and_audit(con)
        finally:
            data.save, data.LOCAL = original_save, original_local
    panel = s3.build_panel(truth, spec)
    assert panel.source_max_month.lt(panel.month).all()
    check = verify_frozen(panel)
    original_save, original_local = s3.save, s3.LOCAL
    try:
        s3.save = lambda frame, name, directory=None: original_save(frame, name, replay)
        s3.LOCAL = replay
        check["replayed_selection"] = s3.run(panel, truth)
    finally:
        s3.save, s3.LOCAL = original_save, original_local
    compare_replay(output)
    print("Stage 3 reproduction matched; running independent sensitivities", flush=True)
    window_and_specs(panel, truth, output)
    failure_analysis(panel, truth, output)
    charts(output)
    check["python"] = platform.python_version()
    check["seed"] = s3.SEED
    check["command"] = [sys.executable, "-m", "src.stage4", *sys.argv[1:]]
    check["pip_freeze"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    (output / "verification.json").write_text(json.dumps(check, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
