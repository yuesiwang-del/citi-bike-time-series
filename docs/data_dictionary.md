# Data Dictionary

Source timestamp columns: started_at (newer archive format) and starttime (older archive format). Other ride fields such as end timestamp, station, ride type and rider type are not required for the system-wide hourly target.

Derived fields:
- hour: local clock-hour timestamp
- trip_count: number of ride records starting during that hour
- hour_of_day: hour 0–23
- day_of_week: Monday=0 through Sunday=6
- month: calendar month 1–12
- hour_of_week: weekday multiplied by 24 plus hour
- lag_1, lag_24, lag_168: previous-hour, previous-day same-hour and previous-week same-hour counts

The target measures ride starts, not ride ends, unique riders, station occupancy or bicycle availability. Zero-count hours are valid.
