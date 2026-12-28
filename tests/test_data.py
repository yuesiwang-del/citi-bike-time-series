import unittest,zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from src.data import read_start_times

class DataTests(unittest.TestCase):
    def test_new_schema(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"x.zip"
            with zipfile.ZipFile(p,"w") as z:z.writestr("x.csv","ride_id,started_at\n1,2025-01-01 08:05:00\n2,2025-01-01 08:35:00\n")
            s=read_start_times(p); self.assertEqual(len(s),2); self.assertEqual(s.iloc[0],pd.Timestamp("2025-01-01 08:00:00"))
    def test_old_schema(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"x.zip"
            with zipfile.ZipFile(p,"w") as z:z.writestr("x.csv","tripduration,starttime\n20,2020-01-01 07:10:00\n")
            self.assertEqual(read_start_times(p).iloc[0],pd.Timestamp("2020-01-01 07:00:00"))
if __name__=="__main__": unittest.main()
