import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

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

    def test_workbook_is_loaded_once_per_store_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = AttendanceStore(Path(tmp) / "attendance.xlsx")
            with patch.object(store, "_read", wraps=store._read) as read:
                self.assertTrue(store.mark_attendance("Asha", datetime(2026, 11, 7, 9, 0)))
                self.assertFalse(store.mark_attendance("asha", datetime(2026, 11, 7, 9, 1)))
                store.read_attendance()
                self.assertEqual(read.call_count, 1)


if __name__ == "__main__":
    unittest.main()
