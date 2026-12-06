"""Recheck frozen inputs and add download provenance to an independent validation."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from .config import ROOT
from .stage3 import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    actual=json.loads((args.output/"validation_manifest.json").read_text(encoding="utf-8"))
    frozen=ROOT/"outputs/stage3/official_2026_11"
    manifest=json.loads((frozen/"manifest.json").read_text(encoding="utf-8"))
    files={frozen/name: value for name,value in manifest["file_sha256"].items()}
    files.update({ROOT/name: value for name,value in manifest["data_sha256"].items()})
    files[ROOT/manifest["model_file"]]=manifest["model_sha256"]
    for path,value in files.items():
        assert digest(path)==value, path
    assert digest(args.archive)==actual["archive_sha256"]
    with duckdb.connect(str(args.archive.parent/"official_export.duckdb"),read_only=True) as con:
        rows, items, stores, first, last, net = con.sql("""
          SELECT count(*),count(DISTINCT item_no),count(DISTINCT store_no),
                 min(order_date),max(order_date),sum(bottles)
          FROM official WHERE order_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30'
            AND category_code='1022200'
        """).fetchone()
    compared=pd.read_csv(args.output/"prediction_vs_actual.csv",dtype={"item_no":str})
    metrics=pd.read_csv(args.output/"metrics.csv")
    for row in metrics.itertuples():
        top=compared[(compared.model==row.model)&compared.predicted_rank.le(10)].sort_values("predicted_rank")
        assert len(top)==10 and top.item_no.nunique()==10
        gains=(11-top.actual_rank).fillna(0).clip(0,10).to_numpy()
        discount=np.log2(np.arange(2,12))
        ndcg=(gains/discount).sum()/(np.arange(10,0,-1)/discount).sum()
        assert np.isclose(ndcg,row.ndcg,rtol=0,atol=1e-13)
        assert row.hits==int((gains>0).sum()) and np.isclose(row.precision,row.hits/10)
    evidence=dict(archive_path=args.archive.resolve().relative_to(ROOT).as_posix(),
                  archive_size=args.archive.stat().st_size, archive_sha256=actual["archive_sha256"],
                  filesystem_archive_last_write_as_download_completion=datetime.fromtimestamp(
                      args.archive.stat().st_mtime,ZoneInfo("Asia/Shanghai")).isoformat(),
                  target_transactions=rows,target_items=items,target_stores=stores,
                  target_first_day=str(first),target_last_day=str(last),target_net_bottles=net,
                  independently_recomputed_models=len(metrics),frozen_files_verified=len(files))
    (args.output/"audit_provenance.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
