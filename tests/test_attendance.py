import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from src.attendance import AttendanceStore


class AttendanceStoreTests(unittest.TestCase):
    def test_write_duplicate_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attendance.xlsx"
            store = AttendanceStore(path)
            first_time = datetime(2026, 11, 7, 9, 0, 0)
            self.assertTrue(store.mark_attendance("Asha", first_time))
            self.assertFalse(store.mark_attendance("asha", datetime(2026, 11, 7, 10, 0, 0)))
            self.assertTrue(store.mark_attendance("Asha", datetime(2026, 11, 8, 9, 0, 0)))

            reloaded = AttendanceStore(path)
            data = reloaded.read_attendance()
            self.assertEqual(len(data), 2)
            self.assertEqual(list(data.columns), ["Name", "Timestamp"])

    def test_unknown_is_not_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = AttendanceStore(Path(tmp) / "attendance.xlsx")
            self.assertFalse(store.mark_attendance("Unknown"))
            self.assertFalse(store.mark_attendance("  "))


if __name__ == "__main__":
    unittest.main()
