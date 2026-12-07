from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

import pandas as pd


COLUMNS = ["Name", "Timestamp"]


class AttendanceStore:
    """Excel-backed attendance with an in-process cache and same-day duplicate prevention.

    The application is the workbook's single writer while running. External edits made
    during a session are picked up after restarting the application.
    """

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        self._lock = threading.Lock()
        self._frame_cache: pd.DataFrame | None = None

    def _read(self) -> pd.DataFrame:
        if not self.file_path.exists():
            return pd.DataFrame(columns=COLUMNS)
        try:
            frame = pd.read_excel(self.file_path, engine="openpyxl")
        except Exception as exc:
            raise RuntimeError(
                f"Could not read attendance workbook '{self.file_path}': {exc}. "
                "Back up the file before attempting manual repair."
            ) from exc

        for column in COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.Series(dtype="object")
        frame = frame[COLUMNS].copy()
        frame["Name"] = frame["Name"].fillna("").astype(str)
        frame["Timestamp"] = frame["Timestamp"].fillna("").astype(str)
        return frame

    def _get_frame(self) -> pd.DataFrame:
        if self._frame_cache is None:
            self._frame_cache = self._read()
        return self._frame_cache

    def mark_attendance(self, name: str, now: datetime | None = None) -> bool:
        name = str(name).strip()
        if not name or name.casefold() == "unknown":
            return False

        now = now or datetime.now()
        today = now.strftime("%Y-%m-%d")
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            frame = self._get_frame()
            same_person_today = (
                frame["Name"].str.casefold().eq(name.casefold())
                & frame["Timestamp"].str.startswith(today)
            )
            if same_person_today.any():
                return False

            new_row = pd.DataFrame([{"Name": name, "Timestamp": timestamp}])
            updated = pd.concat([frame, new_row], ignore_index=True)

            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.file_path.with_name(
                f"{self.file_path.stem}.tmp{self.file_path.suffix}"
            )
            try:
                updated.to_excel(temp_path, index=False, engine="openpyxl")
                temp_path.replace(self.file_path)
            finally:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)

            # Update memory only after the atomic workbook replacement succeeds.
            self._frame_cache = updated
            return True

    def read_attendance(self) -> pd.DataFrame:
        with self._lock:
            return self._get_frame().copy()
