"""Build course code bundle from tracked research plus pinned portable data."""
import argparse
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED

README="""# Iowa Liquor Sales 本科预测项目

研究基线 d6a7c05。使用 Windows / Python 3.13。安装后在解压的根目录运行。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m src.submission_replay
.venv/Scripts/python.exe -m pytest -q
```

预期生成 replayed/verification.json、385 款冻结预测的重放核验、两份重生成 Top10、逐月选型和配对区间。排名逐行精确相同，数值容差绝对值 1e-8。直接从包内冻结特征重训原 Ridge，并用原保存模型独立推理。2026-11 实际榜单以官方验证聚合文件复算。后续选型由逐商品预测重新计分，再复算策略和置信区间。

数据从官方 Iowa Data Hub（https://data.iowa.gov/catalog/dataset/1051 和 https://data.iowa.gov/catalog/dataset/1263）取得。包中包含精确的冻结训练面板，跨品类历史面板、商品全榜、门店聚合、样本外预测、两套冻结模型与11月核验汇总。原始年度 ZIP 和数百 MB 的交易数据库由原项目的数据准备入口恢复。政府更新后下载版本可能与当时快照有差异。冻结复制和重训优先使用包内带校验值的原始特征快照。不得将 11 月实际榜单作为拟合输入。配置及模型版本见两份冻结 manifest.json。冻结原始榜单的 CSV 保持原样。

可选从现有聚合输入重跑本轮新模型折：
```powershell
.venv/Scripts/python.exe -m src.final_research_models stat
.venv/Scripts/python.exe -m src.final_research_models neural --device cpu
```
正式神经实验使用 RTX 4060、Torch 2.9.1+cu128。精确设备重跑及历史实验的上游重建顺序见 outputs/final_research/reproducibility.md、outputs/advanced_forecasting_study/reproducibility.md 和 docs。包内主验收比较冻结推理、冻结重训、实际榜单、原始2026年1–10月滚动折重新拟合及存档逐商品预测的重评分。原始交易快照重新下载、所有历史选择试验、深度外部重新训练需额外计算。代码包中的 joblib 是项目冻结模型，仅在信任此包来源时加载。
"""


def run(destination):
    tracked=subprocess.check_output(["git","ls-files","src","tests","docs"],text=True).splitlines()
    source=[Path(f) for f in tracked if f.endswith((".py",".md",".txt",".sql"))]
    source.extend([Path("src/submission_replay.py"),Path("src/submission_bundle.py")])
    files=set(source)
    for root in ("outputs/stage3","outputs/official_validation_2026_11","outputs/final_research",
                 "outputs/advanced_forecasting_study","outputs/feature_hyperparameter_study","outputs/cross_category_study"):
        tracked=subprocess.check_output(["git","ls-files",root],text=True).splitlines()
        files.update(Path(f) for f in tracked if Path(f).name not in (
            "complete_trial_ledger.csv","category_priority_product_errors.csv","runtime_resource_samples.csv","county_crosswalk_validation.csv"))
    local=Path("data/processed")
    files.update([local/"modeling_monthly.parquet",local/"stage3/panel_v3.parquet",local/"stage3/model_2026_11.joblib",
                  local/"cross_category_study/truth.parquet",local/"forecast_deepening_panel.parquet",
                  local/"forecast_deepening_rankings.parquet"])
    for pat in ("panel_*.parquet","oof_*.parquet","retrospective_models/*.joblib"):
        files.update((local/"advanced_forecasting_study").glob(pat))
    for pat in ("store_*.parquet","panel_*.parquet","monthly.parquet","market.parquet","mapping.parquet","state_daily.parquet"):
        files.update((local/"cross_category_study").glob(pat))
    requirements=[]
    for p in Path().glob("requirements*.txt"):
        requirements.extend(x for x in p.read_text().splitlines() if "==" in x and x not in requirements)
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(files):
            if f.suffix in (".csv",".md",".txt",".json") and f.parent.name not in (
                "official_2026_11","retrospective_2026_11","retrospective_validation_2026_11","official_validation_2026_11"):
                data=f.read_text(encoding="utf-8-sig")
                data=re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"\r\n]+(?:[\\/]+Documents[\\/]+Codex[\\/]+iowa-liquor-top10-forecast)?[\\/]+","",data,flags=re.I)
                z.writestr(f.as_posix(),data)
            else:
                z.write(f,f.as_posix())
        z.writestr("README.md",README)
        z.writestr("requirements.txt","\n".join(sorted(requirements))+"\n")
        z.writestr("prediction_top10.csv",(Path("outputs/stage3/official_2026_11")/"prediction_top10_2026_11.csv").read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("destination",type=Path)
    run(p.parse_args().destination)
