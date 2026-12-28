from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

LOG = logging.getLogger(__name__)
BASE_URL = "https://s3.amazonaws.com/tripdata"
START_MONTH = "2020-01"
END_MONTH = "2025-12"
START_COLUMNS = ("started_at", "starttime", "start_time")


def download_month(month: pd.Period, raw_dir: Path, session=requests) -> Path:
    """Download and validate one official Citi Bike monthly ZIP archive."""
    key = month.strftime("%Y%m")
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{key}.zip"
    if target.exists() and zipfile.is_zipfile(target):
        return target
    target.unlink(missing_ok=True)

    urls = (
        f"{BASE_URL}/{key}-citibike-tripdata.csv.zip",
        f"{BASE_URL}/{key}-citibike-tripdata.zip",
    )
    errors = []
    for url in urls:
        try:
            with session.get(url, stream=True, timeout=(30, 300)) as response:
                if response.status_code != 200:
                    errors.append(f"{url}: HTTP {response.status_code}")
                    continue
                with target.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if zipfile.is_zipfile(target):
                LOG.info("Downloaded %s", target.name)
                return target
            errors.append(f"{url}: response was not a valid ZIP archive")
            target.unlink(missing_ok=True)
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
            target.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to download Citi Bike archive {key}. " + " | ".join(errors))


def _csv_members(archive: Path) -> list[str]:
    with zipfile.ZipFile(archive) as zipped:
        return [name for name in zipped.namelist() if name.lower().endswith(".csv")]


def read_start_times(archive: Path) -> pd.Series:
    """Read only the start-time column in chunks; support old and new Citi Bike schemas."""
    pieces: list[pd.Series] = []
    with zipfile.ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
        if not members:
            raise ValueError(f"No CSV files found inside {archive.name}")

        for member in members:
            with zipped.open(member) as stream:
                columns = pd.read_csv(stream, nrows=0).columns
                start_col = next((c for c in START_COLUMNS if c in columns), None)
                if start_col is None:
                    raise ValueError(
                        f"No recognised start timestamp column in {member}. "
                        f"Expected one of {START_COLUMNS}; found {list(columns)}"
                    )
                stream.seek(0)
                for chunk in pd.read_csv(stream, usecols=[start_col], chunksize=300_000):
                    parsed = pd.to_datetime(chunk[start_col], errors="coerce")
                    parsed = parsed.dropna()
                    if not parsed.empty:
                        # Citi Bike historical timestamps are local clock times without a
                        # consistent UTC offset. Keep the source's local wall-clock labels.
                        parsed = parsed.dt.tz_localize(None) if parsed.dt.tz is not None else parsed
                        pieces.append(parsed.dt.floor("h"))

    if not pieces:
        raise ValueError(f"No valid start timestamps found in {archive.name}")
    return pd.concat(pieces, ignore_index=True)


def aggregate_month(month: pd.Period, raw_dir: str | Path = "data/raw") -> tuple[pd.Series, dict]:
    archive = download_month(month, Path(raw_dir))
    starts = read_start_times(archive)
    starts = starts[(starts >= month.start_time) & (starts <= month.end_time)]
    if starts.empty:
        raise ValueError(f"The archive {archive.name} contains no valid starts for {month}")

    counts = starts.value_counts().sort_index()
    # Include every local clock hour in the calendar month, retaining zero-count hours.
    index = pd.date_range(month.start_time, month.end_time.floor("h"), freq="h")
    hourly = counts.reindex(index, fill_value=0).astype("int64")
    hourly.name = "trip_count"
    hourly.index.name = "hour"
    info = {
        "month": str(month),
        "archive": archive.name,
        "raw_trip_rows_with_valid_start": int(len(starts)),
        "hourly_observations": int(len(hourly)),
        "hourly_trip_total": int(hourly.sum()),
        "zero_trip_hours": int((hourly == 0).sum()),\n        "timestamp_basis": "naive local wall-clock timestamps as published by Citi Bike",\n        "dst_policy": "Repeated autumn wall-clock hour bins are combined; missing spring clock hour remains a zero bin in the fixed 24-hour calendar grid.",
    }
    return hourly, info


def load_hourly_data(
    start_month: str = START_MONTH,
    end_month: str = END_MONTH,
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.Series, pd.DataFrame]:
    """Download monthly files and combine hourly trip-start counts for the requested period."""
    raw_path, processed_path = Path(raw_dir), Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start_month, end_month, freq="M")
    monthly_series = []
    metadata = []

    for month in months:
        series, info = aggregate_month(month, raw_path)
        monthly_series.append(series)
        metadata.append(info)
        LOG.info("%s: %s trip starts across %s hours",
                 month, f"{int(series.sum()):,}", f"{len(series):,}")

    hourly = pd.concat(monthly_series).sort_index()
    # Duplicate wall-clock labels can occur around the autumn daylight-saving transition.
    # Aggregate identical labels rather than dropping source rides.
    hourly = hourly.groupby(level=0).sum().astype("int64")
    hourly.index.name = "hour"
    hourly.name = "trip_count"

    csv_path = processed_path / "hourly_trip_counts.csv"
    hourly.rename_axis("hour").reset_index().to_csv(csv_path, index=False)
    metadata_frame = pd.DataFrame(metadata)
    metadata_frame.to_csv(processed_path / "monthly_source_audit.csv", index=False)
    return hourly, metadata_frame
