"""Certify every macro candidate against historical ALFRED releases."""
import argparse
import subprocess
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .stage3 import digest
from .system_study_data import csv

SERIES = {
    "IAUR":"Iowa unemployment rate", "UNRATE":"US unemployment rate", "IANA":"Iowa total nonfarm employment",
    "IALEIH":"Iowa leisure and hospitality employment", "DSPIC96":"US real disposable personal income",
    "UMCSENT":"University of Michigan consumer sentiment", "CUUR0000SEFW":"US alcoholic beverages CPI",
    "CPIAUCSL":"US overall CPI", "MRTSSM4453USN":"Beer, wine and liquor store retail sales",
    "DEXMXUS":"USD/MXN daily exchange rate",
}
START = pd.Period("2021-01", "M")
END = pd.Period("2026-10", "M")
ORIGINS = pd.period_range("2022-07", END, freq="M")
FX = "DEXMXUS"
H10 = "https://www.federalreserve.gov/releases/h10/"
H10_SPECIAL = {
    "2021-01-20": (False, H10 + "20210125/"),
    "2021-06-18": (True, H10 + "20210621/"),
}


def download(series, vintage, raw, through="2026-10-31"):
    params = dict(id=series, cosd="2020-01-01", coed=through, vintage_date=str(vintage))
    url = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?" + urlencode(params)
    suffix = "" if through=="2026-10-31" else "_through_"+through
    file = raw / f"{series}_{vintage}{suffix}.csv"
    expected = f"{series}_{str(vintage).replace('-', '')}"

    def read(path):
        data = pd.read_csv(path)
        if list(data.columns) != ["observation_date", expected]:
            raise ValueError("ALFRED response is not the requested series/vintage")
        result = data.assign(value=pd.to_numeric(data[expected], errors="coerce"),
                             observation=pd.to_datetime(data.observation_date))
        if result.observation.duplicated().any():
            raise ValueError("Duplicate observation dates in ALFRED")
        return result.sort_values("observation")
    if file.exists():
        result = read(file)
    else:
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=raw, suffix=".download", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "30", "-o", str(temp_path), url],
                           check=True, capture_output=True)
            result = read(temp_path)
            temp_path.replace(file)
        finally:
            temp_path.unlink(missing_ok=True)
    fact = dict(series=series, vintage=str(vintage), url=url, sha256=digest(file), bytes=file.stat().st_size,
                filesystem_download_mtime_utc=pd.Timestamp(file.stat().st_mtime, unit="s", tz="UTC").isoformat())
    return result, fact


def error_text(ex):
    if isinstance(ex, subprocess.CalledProcessError):
        detail = (ex.stderr or b"").decode(errors="replace").strip()
        return f"curl exit {ex.returncode}: {detail}"
    return str(ex)


def attempt(job):
    series, vintage, raw = job
    try:
        data, fact = download(series, vintage, raw)
        return series, vintage, data, fact
    except Exception as ex:
        return series, vintage, None, dict(series=series, vintage=str(vintage), error=error_text(ex))


def fx_calendar(last=END):
    days = pd.date_range("2020-01-01", last.end_time.normalize(), freq="D")
    holidays = USFederalHolidayCalendar().holidays(days.min(), days.max())
    expected = days[(days.weekday < 5) & ~days.isin(holidays)]
    for day, (open_day, _) in H10_SPECIAL.items():
        timestamp = pd.Timestamp(day)
        expected = expected.union([timestamp]) if open_day else expected.difference([timestamp])
    return pd.DatetimeIndex(expected)


def daily_months(frame, expected):
    observed = frame.set_index("observation").value
    good = observed[np.isfinite(observed) & observed.gt(0)]
    rows = []
    for month, group in pd.Series(expected, index=expected).groupby(expected.to_period("M")):
        quoted = good.reindex(group.to_numpy())
        unexpected = good.index[good.index.to_period("M") == month]
        off_calendar = unexpected.difference(pd.DatetimeIndex(group))
        missing = quoted[quoted.isna()].index
        rows.append(dict(observation_month=month, expected_days=len(quoted), observed_days=int(quoted.notna().sum()),
                         missing_dates=";".join(missing.strftime("%Y-%m-%d")),
                         off_calendar_dates=";".join(off_calendar.strftime("%Y-%m-%d")),
                         last_quote=str(quoted.index[-1].date()),
                         value=float(quoted.mean()) if len(missing) == len(off_calendar) == 0 else np.nan))
    return pd.DataFrame(rows).set_index("observation_month")


def monthly_values(frame):
    values = frame.set_index(frame.observation.dt.to_period("M")).value
    if values.index.has_duplicates:
        raise ValueError("Duplicate monthly observations")
    return values[np.isfinite(values)]


def first_date(series, month, first_cutoff, raw, expected):
    """Date of first archive availability, checked against the preceding day."""
    lo = month.start_time.date() - timedelta(days=1)
    hi = first_cutoff
    if series == FX:
        last_quote = expected[expected.to_period("M") == month].max()
        lo = (last_quote - pd.Timedelta(days=1)).date()
    checks = {}

    def present(day):
        if day not in checks:
            frame, fact = download(series, day, raw)
            month_rows = frame.loc[frame.observation.dt.to_period("M").eq(month)]
            if series == FX:
                month_days = expected[expected.to_period("M") == month]
                published = month_rows.set_index("observation").value.reindex(month_days)
                visible = published.notna().all() and published.gt(0).all()
            else:
                visible = month_rows.value.notna().any()
            checks[day] = dict(fact, observation_month=str(month), visible=bool(visible))
        return checks[day]["visible"]

    try:
        if present(lo) or not present(hi):
            raise ValueError("Publication date outside evidenced bounds")
        while (hi-lo).days > 1:
            probe = lo + (hi-lo)//2
            if present(probe):
                hi = probe
            else:
                lo = probe
        verified = present(hi) and not present(lo)
        return dict(series=series, observation_month=str(month), release_date=str(hi), previous_day=str(lo),
                    release_verified=verified, error=""), list(checks.values())
    except Exception as ex:
        return dict(series=series, observation_month=str(month), release_date="", previous_day="",
                    release_verified=False, error=error_text(ex)), list(checks.values())


def missing_reason(series, month):
    if month == "2025-10":
        if series == "IAUR":
            return ("Official LAUS October estimates unavailable during the 2025 federal shutdown",
                    "https://www.bls.gov/news.release/archives/laus_01072026.htm")
        if series == "UNRATE":
            return ("October 2025 CPS data were not collected during the federal shutdown",
                    "https://www.bls.gov/cps/methods/2025-federal-government-shutdown-impact-cps.htm")
        if series in ("CUUR0000SEFW", "CPIAUCSL"):
            return ("October 2025 CPI data were not collected during the federal shutdown",
                    "https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm")
    if series == "MRTSSM4453USN" and month == "2026-10":
        return ("October detailed Monthly Retail Trade Report is scheduled for 2026-12-16 per Census",
                "https://www.census.gov/retail/release_schedule.html")
    return ("Absent in latest checked release; cause not established", f"https://alfred.stlouisfed.org/series?seid={series}")


def build(args):
    out, raw = args.output, args.cache
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    cutoff = {m:(m.start_time - pd.Timedelta(days=1)).date() for m in ORIGINS}
    expected = fx_calendar()
    jobs = [(s, day, raw) for day in [*cutoff.values(), args.latest] for s in SERIES]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        versions = {(s, day):(frame, fact) for s, day, frame, fact in pool.map(attempt, jobs)}
    hashes = [fact for _, fact in versions.values()]
    vintage_map = {}
    for (s, day), (frame, fact) in versions.items():
        if frame is not None:
            vintage_map[s, day] = daily_months(frame, expected).value if s == FX else monthly_values(frame)
    ranges = pd.period_range(START, END, freq="M")
    fx_latest = daily_months(versions[FX, args.latest][0], expected).reindex(ranges).reset_index(names="month")
    csv(fx_latest, out, "fx_calendar_coverage")
    fx_history = []
    for origin, day in cutoff.items():
        frame, _ = versions[FX, day]
        if frame is None:
            continue
        observed = daily_months(frame, expected)
        complete = observed[(observed.index < origin) & observed.value.notna()]
        months = [origin-1] if complete.empty else sorted({origin-1, complete.index[-1]})
        for m in months:
            row = observed.loc[m].to_dict()
            fx_history.append(dict(row, forecast_month=str(origin), macro_vintage=str(day),
                                   observation_month=str(m), selected=not complete.empty and m==complete.index[-1]))
    csv(pd.DataFrame(fx_history), out, "fx_cutoff_coverage")
    allocations, gaps = [], []
    for s in SERIES:
        latest = vintage_map.get((s,args.latest), pd.Series(dtype=float)).reindex(ranges)
        for m, day in cutoff.items():
            archived = vintage_map.get((s,day), pd.Series(dtype=float)).dropna()
            usable = archived[archived.index < m] if len(archived) else archived
            if usable.empty:
                allocations.append(dict(series=s, month=str(m), macro_vintage=str(day), observation_month="", value=np.nan,
                                        lag_months=np.nan, selection_status="no legal observation or archive unavailable"))
                continue
            obs = usable.index.max()
            allocations.append(dict(series=s, month=str(m), macro_vintage=str(day), observation_month=str(obs),
                                    value=float(usable.loc[obs]), lag_months=m.ordinal-obs.ordinal, selection_status="observed"))
        for m in latest.index[latest.isna()]:
            reason, source = missing_reason(s, str(m))
            gaps.append(dict(series=s, missing_month=str(m), reason=reason, source=source))
    pit = pd.DataFrame(allocations)
    gap = pd.DataFrame(gaps, columns=["series","missing_month","reason","source"])
    affected = []
    for g in gap.itertuples(index=False):
        m = pd.Period(g.missing_month, freq="M")
        for row in pit[pit.series.eq(g.series)&pit.observation_month.ne("")].itertuples(index=False):
            if pd.Period(row.observation_month, freq="M") < m < pd.Period(row.month, freq="M"):
                affected.append(dict(series=g.series, missing_month=g.missing_month, forecast_month=row.month,
                                     actual_observation_month=row.observation_month, lag_months=row.lag_months,
                                     gap_observed_in_this_vintage=m in vintage_map[g.series, date.fromisoformat(row.macro_vintage)].dropna().index))
    impacts = pd.DataFrame(affected, columns=["series","missing_month","forecast_month","actual_observation_month","lag_months","gap_observed_in_this_vintage"])
    gap["earlier_observation_used_at_origins"] = [";".join(impacts.loc[impacts.series.eq(g.series)&impacts.missing_month.eq(g.missing_month),"forecast_month"]) for g in gap.itertuples()]
    gap["failed_origins"] = [";".join(pit.loc[pit.series.eq(g.series)&pit.value.isna(),"month"]) for g in gap.itertuples()]
    csv(gap, out, "latest_vintage_gaps")
    csv(impacts, out, "latest_gap_forecast_exposure")
    csv(pit, out, "macro_cutoff_observations_before_release_audit")
    print(f"Cutoff observations available: {pit.value.notna().sum()}/{len(pit)}. Checking first publication dates.", flush=True)

    if args.reuse_release_checks:
        release = pd.read_csv(args.reuse_release_checks/"macro_archive_first_visibility.csv",
                              usecols=["series","observation_month","release_date","previous_day","release_verified","error"],
                              keep_default_na=False)
        release["error"] = release.error.str.replace(
            r"^Command .* returned non-zero exit status (\d+)\.$",r"curl exit \1 (saved historic probe)",regex=True)
        hashes.extend(pd.read_csv(args.reuse_release_checks/"macro_download_hashes.csv").to_dict("records"))
    else:
        first = pit[pit.value.notna()].sort_values("macro_vintage").drop_duplicates(["series","observation_month"])
        release_jobs = [(r.series, pd.Period(r.observation_month, freq="M"), date.fromisoformat(r.macro_vintage), raw, expected)
                        for r in first.itertuples()]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            releases = []
            for i, (record, probes) in enumerate(pool.map(lambda j:first_date(*j), release_jobs),1):
                releases.append(record)
                hashes.extend(probes)
                if i % 50 == 0:
                    print(f"Publication checks: {i}/{len(release_jobs)}", flush=True)
        release = pd.DataFrame(releases)
    pit = pit.merge(release, on=["series","observation_month"], how="left", validate="many_to_one")
    pit["first_alfred_date"] = pit.release_date
    if args.publisher_dates:
        publisher = pd.read_csv(args.publisher_dates)
        pit = pit.merge(publisher, on=["series","observation_month"], how="left", validate="many_to_one")
    else:
        pit["publisher_release_date"] = ""
        pit["publisher_source"] = ""
    archive_day = pit.first_alfred_date.fillna("")
    publisher_day = pit.publisher_release_date.fillna("")
    publisher_legal = publisher_day.ne("") & publisher_day.le(pit.macro_vintage)
    use_publisher = publisher_legal & (archive_day.eq("") | publisher_day.lt(archive_day))
    pit["release_date"] = archive_day.mask(use_publisher,publisher_day)
    pit["release_date_status"] = np.select(
        [use_publisher, archive_day.ne("")], ["publisher archive", "ALFRED first observed vintage"],
        default="exact date unverified; observed by cutoff")
    pit["legally_available"] = (
        pit.value.notna() & pit.release_date.le(pit.macro_vintage) & pit.observation_month.lt(pit.month))
    pit["proved_released_by"] = pit.macro_vintage.where(pit.value.notna())
    inventory = []
    for s, group in pit.groupby("series", sort=False):
        vals = group.loc[group.legally_available, "lag_months"]
        inventory.append(dict(series=s, meaning=SERIES[s], latest_vintage=str(args.latest),
            observed_months=70-int(gap.series.eq(s).sum()), verified_cutoffs=int(group.legally_available.sum()), exact_release_cutoffs=int(group.release_date.ne("").sum()),
            accepted=bool(group.legally_available.all()), missing_months=";".join(gap.loc[gap.series.eq(s),"missing_month"]),
            min_lag=vals.min(), median_lag=vals.median(), max_lag=vals.max(),
            source=f"https://alfred.stlouisfed.org/series?seid={s}"))
    inventory = pd.DataFrame(inventory)
    csv(inventory, out, "macro_data_inventory")
    csv(release, out, "macro_archive_first_visibility")
    csv(pd.DataFrame(hashes).drop_duplicates(), out, "macro_download_hashes")
    csv(pit, out, "macro_point_in_time")
    qualified = pit[pit.series.isin(inventory.loc[inventory.accepted,"series"])].copy()
    with duckdb.connect() as c:
        c.register("pit",qualified)
        c.execute("COPY pit TO ? (FORMAT parquet)",[str(out/"macro_point_in_time.parquet")])
    print(inventory[["series","verified_cutoffs","accepted"]].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--latest", type=date.fromisoformat, required=True)
    p.add_argument("--publisher-dates", type=Path)
    p.add_argument("--reuse-release-checks", type=Path)
    p.add_argument("--workers", default=12, type=int)
    a = p.parse_args()
    a.cache = a.cache or a.output/"alfred_raw"
    build(a)


if __name__ == "__main__":
    main()
