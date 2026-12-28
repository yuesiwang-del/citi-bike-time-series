# Data Dictionary

## Source archive fields

| Field | Meaning | Project use |
|---|---|---|
| `started_at` / `starttime` | Ride start timestamp | Required; defines the hourly target |
| `ended_at` / `stoptime` | Ride end timestamp | Not used |
| `ride_id` / `tripduration` | Ride identifier or duration | Not used |
| `rideable_type` | Bicycle type | Not used |
| `start_station_name`, `start_station_id` | Start station | Not used in system-wide target |
| `end_station_name`, `end_station_id` | End station | Not used |
| `member_casual` / `usertype` | Rider category | Not used |

The exact columns vary across Citi Bike's historical archive formats. The parser detects the supported start timestamp column and reads only that column in chunks.

## Derived variables

| Variable | Definition |
|---|---|
| `hour` | Local clock-hour timestamp |
| `trip_count` | Number of ride records starting in that hour |
| `hour_of_day` | Hour from 0 to 23 |
| `day_of_week` | Weekday, Monday = 0 |
| `month` | Calendar month from 1 to 12 |
| `hour_of_week` | Weekday × 24 + hour, from 0 to 167 |
| `lag_1` | Trip count in the previous hour |
| `lag_24` | Trip count at the same clock hour on the previous day |
| `lag_168` | Trip count at the same clock hour in the previous week |

## Target interpretation

`trip_count` counts ride starts, not ride ends, unique riders, available bicycles or station occupancy. Zero-count hours are valid observations and are retained.
