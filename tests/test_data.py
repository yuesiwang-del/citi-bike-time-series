import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from src.data import read_start_times

class DataTests(unittest.TestCase):
    def test_new_schema(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "new.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("trips.csv",
                    "ride_id,started_at\n1,2025-01-01 08:05:00\n2,2025-01-01 08:35:00\n")
            starts = read_start_times(archive)
            self.assertEqual(len(starts), 2)
            self.assertEqual(starts.iloc[0], pd.Timestamp("2025-01-01 08:00:00"))
    def test_old_schema(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "old.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("trips.csv", "tripduration,starttime\n20,2020-01-01 07:10:00\n")
            self.assertEqual(read_start_times(archive).iloc[0], pd.Timestamp("2020-01-01 07:00:00"))
    def test_multiple_csv_members(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "split.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("part1.csv", "ride_id,started_at\n1,2025-01-01 08:05:00\n")
                zipped.writestr("part2.csv", "ride_id,started_at\n2,2025-01-01 08:35:00\n")
            starts = read_start_times(archive)
            self.assertEqual(len(starts), 2)
            self.assertEqual(starts.iloc[0], starts.iloc[1])

if __name__ == "__main__":
    unittest.main()
