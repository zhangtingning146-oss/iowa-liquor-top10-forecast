"""Evaluate the frozen 2026-11 forecast once Iowa publishes a complete batch."""
import argparse
import json
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from . import stage3 as s3, stage3_data as data
from .config import DB_PATH, ROOT
from .zip_recovery import recover_stored_members

META_URL = "https://idh-be.iowa.gov/api/v1/datasets/1263/"
CSV_URL = "https://idh-be.iowa.gov/api/v1/datasets/1263/rows.csv"
IOWA = ZoneInfo("America/Chicago")
START = date(2026, 11, 1)
END = date(2026, 11, 30)
NEXT = date(2026, 12, 1)
FROZEN = ROOT / "outputs/stage3/official_2026_11"


def metadata():
    payload = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", META_URL])
    return json.loads(payload)["data"]


def download_export(archive):
    response = subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "600",
                               "-o", str(archive), CSV_URL], check=False)
    # These transport errors can leave all published members intact.
    if response.returncode not in (0, 18, 56) or not archive.is_file():
        response.check_returncode()
        raise FileNotFoundError(archive)


def signature(meta):
    if meta["id"] != 1263 or meta["tableBaseName"] != "liquor_sales_2026":
        raise ValueError("Unexpected Iowa dataset identity")
    if meta["status"] != "Published" or meta["updateFrequency"] not in ("Monthly", "Closed"):
        raise ValueError("Unexpected Iowa dataset publication status or cadence")
    first = date.fromisoformat(meta["earliestDataCoverageDate"][:10])
    last = date.fromisoformat(meta["latestDataCoverageDate"][:10])
    updated = datetime.fromisoformat(meta["lastUpdated"]).astimezone(IOWA)
    rows = int(meta["numRows"])
    return first, last, updated, rows


def is_ready(meta):
    first, last, updated, rows = signature(meta)
    return first == date(2026, 1, 1) and last >= END and updated.date() >= NEXT and rows > 0


def read_export(archive, extracted, con, meta):
    extracted.mkdir()
    members = []
    try:
        with ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".csv"):
                    continue
                target = extracted / f"member_{len(members):03d}.csv"
                with zipped.open(member) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
                members.append(target)
    except BadZipFile:
        # Iowa streaming exports may lack a central directory. Use only CRC-checked,
        # structurally complete members and reconcile their aggregate to metadata.
        members = recover_stored_members(archive, extracted / "recovered")
        members = [p for p in members if p.suffix.lower() == ".csv"]
    if not members:
        raise ValueError("No verified CSV members in Iowa export")
    names = [str(p) for p in members]
    con.execute("""
        CREATE TABLE official AS SELECT *,
          try_cast(ordered_on AS DATE) AS order_date,
          try_cast(sales_bottles AS BIGINT) AS bottles,
          try_cast(sales_dollars AS DOUBLE) AS dollars
        FROM read_csv(?, header=true, all_varchar=true, union_by_name=true)
    """, [names])
    count, first, last, invalid = con.sql("""
        SELECT count(*), min(order_date), max(order_date),
               count(*) FILTER (WHERE order_date IS NULL OR bottles IS NULL OR dollars IS NULL
                                  OR NOT isfinite(dollars))
        FROM official
    """).fetchone()
    expected_first, expected_last, _, expected_rows = signature(meta)
    if (count, first, last, invalid) != (expected_rows, expected_first, expected_last, 0):
        raise ValueError(f"Iowa export failed row/date/parse reconciliation: {count}, {first}, {last}, {invalid}")
    n, days, items, missing_category, missing_item = con.sql("""
        SELECT count(*), count(DISTINCT order_date),
          count(DISTINCT item_no) FILTER (WHERE category_code='1022200'),
          count(*) FILTER (WHERE category_code IS NULL OR trim(category_code)=''),
          count(*) FILTER (WHERE category_code='1022200' AND (item_no IS NULL OR trim(item_no)=''))
        FROM official WHERE order_date >= DATE '2026-11-01' AND order_date < DATE '2026-12-01'
    """).fetchone()
    if items < 10 or missing_item or not n:
        raise ValueError("November target rows failed completeness checks")
    if missing_category:
        # Unclassified transactions matter only when a possible target SKU is involved.
        ambiguous = con.sql("""
            SELECT count(*) FROM official
            WHERE order_date >= DATE '2026-11-01' AND order_date < DATE '2026-12-01'
              AND (category_code IS NULL OR trim(category_code)='')
              AND (item_no IS NULL OR item_no IN (SELECT item_no FROM official WHERE category_code='1022200'))
        """).fetchone()[0]
        if ambiguous:
            raise ValueError(f"{ambiguous} unclassified November rows could affect the target category")
    return {"annual_rows": count, "november_rows": n, "november_order_days": days,
            "november_target_items": items, "november_missing_category": missing_category}


def score_forecast(actual, forecast, history):
    actual = actual.sort_values(["actual_bottles", "net_dollars", "item_no"],
                               ascending=[False, False, True]).copy()
    actual["actual_rank"] = range(1, len(actual) + 1)
    top = actual.head(10)
    expected = set(top.item_no)
    models = {"frozen_ridge": forecast.rename(columns={"predicted_net_bottles": "predicted_bottles"})}
    for family, column in s3.BASE.items():
        ranked = s3.rank(history, history[column])
        columns = ["item_no", "item_name", "predicted_rank"]
        if family != "last_month":
            columns.append("score")
        models[family] = ranked[columns].rename(columns={"score": "predicted_bottles"})
    metrics, tables = [], []
    for family, predictions in models.items():
        predictions = predictions.sort_values("predicted_rank")
        predicted_top = predictions.head(10)
        joined = predictions.merge(actual.drop(columns="actual_name"), on="item_no", how="left", validate="1:1")
        hits = set(predicted_top.item_no) & expected
        scores = s3.evaluate(joined.merge(history[["item_no", "base_last"]], on="item_no",
                                          validate="1:1"), "lgb_rank")
        metrics.append(dict(model=family, hits=len(hits), precision=scores["precision"],
                            ndcg=scores["ndcg"], coverage=scores["pool_coverage"],
                            hit_ids=sorted(hits), missed_ids=sorted(expected-hits)))
        selected = set(predicted_top.item_no) | expected
        table = predictions.merge(actual, on="item_no", how="outer", validate="1:1")
        table = table[table.item_no.isin(selected)].copy()
        table["item_name"] = table.actual_name.combine_first(table.item_name)
        table["rank_error"] = table.predicted_rank - table.actual_rank
        if "predicted_bottles" in table:
            known_net = table.actual_bottles.fillna(0)
            table["bottle_error"] = table.predicted_bottles - known_net
        table["top10_result"] = table.item_no.map(
            lambda item: "hit" if item in hits else "miss" if item in expected else "false_positive")
        tables.append(table.assign(model=family))
    return top, pd.concat(tables, ignore_index=True), metrics


def explanation(row):
    facts = []
    for prior, actual, label in [
        ("d_qty_lag1", "actual_bottles", "net bottles"),
        ("s_stores", "actual_stores", "positive-order stores"),
        ("p_price", "actual_comparable_price", "same-spec median transaction USD per bottle"),
    ]:
        if pd.notna(row.get(prior)) and pd.notna(row.get(actual)):
            facts.append(f"{label}: {row[prior]:g} to {row[actual]:g}")
    if pd.notna(row.get("d_avg3")):
        facts.append(f"prior three-month average: {row['d_avg3']:.1f} net bottles")
    return " | ".join(facts) or "Insufficient matched history for a prior-month comparison."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/actual_2026_11")
    parser.add_argument("--archive", type=Path, help="Use an existing official 2026 CSV ZIP")
    args = parser.parse_args()
    meta = metadata()
    ready = is_ready(meta)
    print(json.dumps({"ready_for_export_checks": ready, "coverage_end": str(signature(meta)[1]),
                      "rows": signature(meta)[3], "updated_iowa": signature(meta)[2].isoformat()}))
    if not ready or args.check_only:
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["file_sha256"].items():
        if s3.digest(FROZEN / name) != expected:
            raise ValueError(f"Frozen prediction hash mismatch: {name}")
    history_path = data.LOCAL / "panel_v3.parquet"
    if s3.digest(history_path) != manifest["data_sha256"][str(history_path.relative_to(ROOT))]:
        raise ValueError("Frozen baseline panel hash mismatch")
    work = DB_PATH.parent / "official_actuals" / datetime.now(IOWA).strftime("%Y%m%d_%H%M%S_%f")
    work.mkdir(parents=True)
    archive = args.archive or work / "official_2026.zip"
    if args.archive is None:
        download_export(archive)
    with duckdb.connect(str(work / "official_export.duckdb")) as con:
        audit = read_export(archive, work / "csv", con, meta)
        if signature(metadata()) != signature(meta):
            raise RuntimeError("Publication changed while the export was being checked")
        actual = con.sql("""
            SELECT item_no, mode(im_desc ORDER BY im_desc) AS actual_name,
                   sum(bottles) AS actual_bottles, round(sum(dollars),2) AS net_dollars,
                   count(DISTINCT store_no) FILTER (WHERE bottles>0) AS actual_stores,
                   median(dollars/bottles) FILTER (WHERE bottles>0 AND dollars>0) AS actual_price
            FROM official
            WHERE order_date >= DATE '2026-11-01' AND order_date < DATE '2026-12-01'
              AND category_code='1022200' GROUP BY item_no
        """).df()
        history = con.execute("SELECT * FROM read_parquet(?) WHERE month='2026-11'", [str(history_path)]).df()
        con.register("history", history)
        comparable = con.sql("""
            SELECT o.item_no, median(o.dollars/o.bottles) AS actual_comparable_price
            FROM official o JOIN history h USING(item_no)
            WHERE o.order_date >= DATE '2026-11-01' AND o.order_date < DATE '2026-12-01'
              AND o.category_code='1022200' AND o.bottles > 0 AND o.dollars > 0
              AND try_cast(o.pack AS DOUBLE)=h.pack
              AND try_cast(o.bottle_volume_ml AS DOUBLE)=h.bottle_volume_ml
            GROUP BY o.item_no
        """).df()
    all_forecast = pd.read_csv(FROZEN / "prediction_all_2026_11.csv", dtype={"item_no": str})
    frozen_top = pd.read_csv(FROZEN / "prediction_top10_2026_11.csv", dtype={"item_no": str})
    pd.testing.assert_frame_equal(frozen_top, all_forecast.head(10))
    if set(history.item_no) != set(all_forecast.item_no):
        raise ValueError("Baseline and official candidate sets differ")
    top, result, metrics = score_forecast(actual, all_forecast, history)
    errors = result[result.model.eq("frozen_ridge") & result.top10_result.ne("hit")].merge(
        history[["item_no", "d_qty_lag1", "d_avg3", "d_rank", "s_stores", "p_price"]],
        on="item_no", how="left").merge(comparable, on="item_no", how="left")
    errors["observed_comparison"] = errors.apply(explanation, axis=1)
    args.output.mkdir(parents=True, exist_ok=False)
    data.save(top, "actual_top10_2026_11.csv", args.output)
    data.save(result, "prediction_vs_actual.csv", args.output)
    data.save(errors, "error_evidence.csv", args.output)
    data.save(pd.DataFrame(metrics), "metrics.csv", args.output)
    evidence = dict(metadata_url=META_URL, export_url=CSV_URL, snapshot=meta, data_checks=audit,
                    archive_sha256=s3.digest(archive), prediction_sha256=manifest["file_sha256"])
    (args.output / "validation_manifest.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    lines = ["# November 2026 evaluation", "",
             "The annual export reconciled to the published Iowa row count and date range.", "",
             "| Model | Hits | Precision@10 | NDCG@10 |", "| --- | ---: | ---: | ---: |"]
    for row in metrics:
        lines.append(f"| {row['model']} | {row['hits']} | {row['precision']:.3f} | {row['ndcg']:.5f} |")
    lines.extend(["", "Error evidence compares observed procurement, store breadth and comparable-spec prices.",
                  "These comparisons do not establish the cause of a change.", "",
                  "[Iowa 2026 sales](https://data.iowa.gov/catalog/dataset/1263)", ""])
    (args.output / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
