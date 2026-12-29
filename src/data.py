"""Stream official archives with one month of lookahead for late records."""

import logging
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

BASE_URL = "https://s3.amazonaws.com/tripdata"
START_MONTH, END_MONTH = "2020-01", "2025-12"
START_COLUMNS = ("started_at", "starttime", "start_time")


def _download(key, target, session=requests):
    if zipfile.is_zipfile(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    with TemporaryDirectory(dir=target.parent) as folder:
        part = Path(folder) / "download.zip"
        for suffix in (".zip", ".csv.zip"):
            url = f"{BASE_URL}/{key}-citibike-tripdata{suffix}"
            try:
                with session.get(url, stream=True, timeout=(30, 300)) as response:
                    response.raise_for_status()
                    with part.open("wb") as out:
                        for block in response.iter_content(1024 * 1024):
                            out.write(block)
                if zipfile.is_zipfile(part):
                    part.replace(target)
                    return target
                errors.append(f"Invalid archive {url}")
            except requests.RequestException as exc:
                errors.append(str(exc))
    raise RuntimeError(" | ".join(errors))


def _members(z):
    return [
        n
        for n in z.namelist()
        if "__MACOSX" not in n
        and not Path(n).name.startswith(".")
        and n.lower().endswith(".csv")
    ]


def _extract_month(year_path, key, target):
    with zipfile.ZipFile(year_path) as z:
        matches = [
            n
            for n in z.namelist()
            if "__MACOSX" not in n
            and Path(n).name.startswith(key + "-")
            and n.endswith(".zip")
        ]
        if len(matches) == 1:
            with z.open(matches[0]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            files = [n for n in _members(z) if Path(n).name.startswith(key + "-")]
            if not files:
                raise ValueError(f"Cannot locate {key} in {year_path}")
            with zipfile.ZipFile(target, "w", allowZip64=True) as out:
                for name in files:
                    with (
                        z.open(name) as src,
                        out.open(name, "w", force_zip64=True) as dst,
                    ):
                        shutil.copyfileobj(src, dst)


def _archives(months, raw):
    # Existing local archives are read-only. Stage at most one year and one month.
    for year in months.year.unique():
        with TemporaryDirectory() as folder:
            for month in months[months.year == year]:
                key = month.strftime("%Y%m")
                cached = raw / f"{key}.zip"
                if zipfile.is_zipfile(cached):
                    yield month, cached
                    continue
                with TemporaryDirectory(dir=folder) as tmp:
                    path = Path(tmp) / cached.name
                    if year <= 2023:
                        annual = raw / f"{year}.zip"
                        if not zipfile.is_zipfile(annual):
                            annual = _download(year, Path(folder) / annual.name)
                        _extract_month(annual, key, path)
                    else:
                        _download(key, path)
                    yield month, path


def _chunks(path):
    with zipfile.ZipFile(path) as z:
        if not _members(z):
            raise ValueError(f"No CSV files inside {path}")
        for name in _members(z):
            with z.open(name) as stream:
                cols = pd.read_csv(stream, nrows=0).columns
                start = next((c for c in START_COLUMNS if c in cols), None)
                if not start:
                    raise ValueError(f"Unknown timestamp schema in {name}")
                stream.seek(0)
                keep = [start] + (["ride_id"] if "ride_id" in cols else [])
                for frame in pd.read_csv(
                    stream, usecols=keep, chunksize=300000, dtype=str
                ):
                    times = pd.to_datetime(
                        frame[start], format="mixed", errors="coerce"
                    )
                    frame["hour"] = times.dt.tz_localize(None).dt.floor("h")
                    yield frame


def read_start_times(archive):
    result = pd.concat(
        [chunk.hour.dropna() for chunk in _chunks(archive)], ignore_index=True
    )
    if result.empty:
        raise ValueError(f"No valid start timestamps in {archive}")
    return result


def _count(path, first, stop, seen, audit):
    counts = pd.Series(dtype="int64")
    for frame in _chunks(path):
        audit["source_rows"] += len(frame)
        audit["invalid"] += int(frame.hour.isna().sum())
        mask = (frame.hour >= first) & (frame.hour < stop)
        part = frame.loc[mask]
        audit["outside"] += int(frame.hour.notna().sum() - len(part))
        if "ride_id" in part:
            ids = part.ride_id
            repeated = ids.notna() & (
                ids.duplicated() | ids.map(seen.__contains__).astype(bool)
            )
            audit["duplicates"] += int(repeated.sum())
            seen.update(ids.dropna())
            part = part.loc[~repeated]
        audit["accepted"] += len(part)
        counts = counts.add(part.hour.value_counts(), fill_value=0)
    return counts


def _audit():
    return dict(source_rows=0, invalid=0, outside=0, duplicates=0, accepted=0)


def load_hourly_data(
    start_month=START_MONTH,
    end_month=END_MONTH,
    raw_dir="data/raw",
    processed_dir="data/processed",
):
    months = pd.period_range(start_month, end_month, freq="M")
    if months.empty:
        raise ValueError("End month precedes start month")
    rows, series = [], []
    previous = None
    seen, audit, counts = set(), _audit(), pd.Series(dtype="int64")
    for month, path in _archives(months.append(months[-1:] + 1), Path(raw_dir)):
        if previous is not None:
            late = _audit()
            extra = _count(path, previous.start_time, month.start_time, seen, late)
            index = pd.date_range(
                previous.start_time,
                month.start_time,
                freq="h",
                inclusive="left",
                name="hour",
            )
            hourly = (
                counts.add(extra, fill_value=0)
                .reindex(index, fill_value=0)
                .astype("int64")
            )
            if not hourly.sum():
                raise ValueError(f"No starts for {previous}")
            rows.append(
                dict(
                    month=str(previous),
                    archive=previous.strftime("%Y%m.zip"),
                    **audit,
                    recovered=late["accepted"],
                    late_duplicates=late["duplicates"],
                    raw_trip_rows_with_valid_start=audit["accepted"] + late["accepted"],
                    hourly_observations=len(hourly),
                    hourly_trip_total=int(hourly.sum()),
                    zero_trip_hours=int((hourly == 0).sum()),
                )
            )
            series.append(hourly)
            logging.info(
                "%s: %d rides including %d recovered",
                previous,
                hourly.sum(),
                late["accepted"],
            )
        if month <= months[-1]:
            previous, seen, audit = month, set(), _audit()
            counts = _count(path, month.start_time, (month + 1).start_time, seen, audit)
    result = pd.concat(series).rename("trip_count").asfreq("h")
    table = pd.DataFrame(rows)
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "hourly_trip_counts.csv")
    table.to_csv(out / "monthly_source_audit.csv", index=False)
    return result, table


def aggregate_month(month, raw_dir="data/raw"):
    with TemporaryDirectory() as tmp:
        series, audit = load_hourly_data(str(month), str(month), raw_dir, tmp)
        return series, audit.iloc[0].to_dict()
