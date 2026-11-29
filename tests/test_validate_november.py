import json
from zipfile import ZipFile

import duckdb
import pandas as pd
import pytest

from src import validate_november as v


def release(last="2026-11-30", updated="2026-12-04T12:00:00-06:00", rows=11):
    return {"id": 1263, "tableBaseName": "liquor_sales_2026", "status": "Published",
            "updateFrequency": "Monthly", "earliestDataCoverageDate": "2026-01-01",
            "latestDataCoverageDate": last, "lastUpdated": updated, "numRows": rows}


def test_metadata_gate_rejects_partial_coverage_or_preclose_timestamp():
    assert v.is_ready(release())
    assert not v.is_ready(release(last="2026-10-30"))
    assert not v.is_ready(release(last="2026-11-29"))
    assert not v.is_ready(release(updated="2026-12-01T04:00:00+00:00"))


def test_unreleased_run_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(v, "metadata", lambda: release(last="2026-10-30"))
    monkeypatch.setattr(v, "download_export", lambda *_: pytest.fail("unreleased export requested"))
    target = tmp_path / "actual"
    monkeypatch.setattr("sys.argv", ["validate_november", "--output", str(target)])
    v.main()
    assert not target.exists()


def test_export_integrity_and_top10(tmp_path):
    day_rows = ["2026-01-01,000,999,20,200"]
    day_rows.extend(f"2026-11-30,{i:03d},1022200,{20-i},{10*(20-i)}" for i in range(1, 11))
    file = tmp_path / "official.zip"
    with ZipFile(file, "w") as z:
        z.writestr("annual.csv", "\n".join(["ordered_on,item_no,category_code,sales_bottles,sales_dollars", *day_rows]))
    with duckdb.connect() as con:
        audit = v.read_export(file, tmp_path/"valid", con, release())
        assert audit["november_target_items"] == 10
        actual = con.sql("""SELECT item_no, item_no AS actual_name, sum(bottles) AS actual_bottles,
                                   sum(dollars) AS net_dollars
                            FROM official WHERE category_code='1022200' GROUP BY item_no""").df()
    with duckdb.connect() as con, pytest.raises(ValueError, match="reconciliation"):
        v.read_export(file, tmp_path/"wrong_total", con, release(rows=12))
    history = pd.DataFrame({"item_no": [f"{i:03d}" for i in range(1, 10)] + ["011"],
                            "item_name": "test", "base_last": range(-1, -11, -1),
                            "base_avg3": range(19, 9, -1), "base_weight6": range(19, 9, -1)})
    forecast = history[["item_no", "item_name"]].assign(predicted_rank=range(1, 11),
                                                       predicted_net_bottles=range(19, 9, -1))
    top, comparison, metrics = v.score_forecast(actual, forecast, history)
    assert top.item_no.iloc[0] == "001"
    assert all(row["precision"] == .9 and row["coverage"] == .9 for row in metrics)
    assert all(row["ndcg"] < 1 and row["missed_ids"] == ["010"] for row in metrics)
    assert set(comparison.top10_result) == {"hit", "miss", "false_positive"}


def test_published_workflow_writes_separate_output(monkeypatch, tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    top = frozen / "prediction_top10_2026_11.csv"
    all_rows = frozen / "prediction_all_2026_11.csv"
    history_dir = tmp_path / "history"
    history_dir.mkdir()
    panel = history_dir / "panel_v3.parquet"
    items = [f"{i:03d}" for i in range(1, 11)]
    history = pd.DataFrame({"item_no": items, "item_name": items, "month": "2026-11",
                            "base_last": range(-1, -11, -1), "base_avg3": 10, "base_weight6": 10,
                            "d_qty_lag1": 10, "d_avg3": 10, "d_rank": range(1, 11),
                            "s_stores": 1, "p_price": 10, "pack": 6, "bottle_volume_ml": 750.0})
    with duckdb.connect() as con:
        con.register("panel", history)
        con.execute("COPY panel TO ? (FORMAT parquet)", [str(panel)])
    forecast = history[["item_no", "item_name"]].assign(predicted_rank=range(1, 11),
                                                       predicted_net_bottles=range(19, 9, -1))
    forecast.to_csv(top, index=False)
    forecast.to_csv(all_rows, index=False)
    hashes = {p.name: v.s3.digest(p) for p in [top, all_rows]}
    (frozen/"manifest.json").write_text(json.dumps({"file_sha256": hashes,
        "data_sha256": {str(panel.relative_to(tmp_path)): v.s3.digest(panel)}}))
    archive = tmp_path / "fixture.zip"
    header = "ordered_on,item_no,category_code,sales_bottles,sales_dollars,im_desc,store_no,pack,bottle_volume_ml"
    rows = ["2026-01-01,000,999,1,10,fixture,1,6,750"]
    rows.extend(f"2026-11-30,{i:03d},1022200,{20-i},{10*(20-i)},fixture,1,6,750" for i in range(2, 12))
    with ZipFile(archive, "w") as z:
        z.writestr("annual.csv", "\n".join([header, *rows]))
    monkeypatch.setattr(v, "metadata", release)
    monkeypatch.setattr(v, "FROZEN", frozen)
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "DB_PATH", tmp_path / "analysis.duckdb")
    monkeypatch.setattr(v.data, "LOCAL", history_dir)
    output = tmp_path / "validation"
    monkeypatch.setattr("sys.argv", ["validate_november", "--archive", str(archive), "--output", str(output)])
    v.main()
    assert len(pd.read_csv(output/"metrics.csv")) == 4
    assert len(pd.read_csv(output/"error_evidence.csv")) == 2
    assert (output/"validation_report.md").exists()
    assert all(v.s3.digest(frozen/name) == expected for name, expected in hashes.items())
