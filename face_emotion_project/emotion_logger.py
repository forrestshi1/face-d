"""CSV logger for emotion recognition events."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path


CSV_HEADER = [
    "timestamp",
    "raw_emotion",
    "smoothed_emotion",
    "confidence",
    "inference_time_ms",
]


class EmotionLogger:
    """Append emotion recognition records to a CSV file."""

    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if self.log_file.exists() and self.log_file.stat().st_size > 0:
            return

        with self.log_file.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_HEADER)

    def log(
        self,
        raw_emotion: str,
        smoothed_emotion: str,
        confidence: float,
        inference_time_ms: float,
        timestamp: datetime | None = None,
    ) -> bool:
        """Write one recognition row. Returns False instead of crashing on I/O errors."""
        event_time = timestamp or datetime.now()

        try:
            with self.log_file.open("a", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    [
                        event_time.isoformat(timespec="seconds"),
                        raw_emotion,
                        smoothed_emotion,
                        f"{confidence:.2f}",
                        f"{inference_time_ms:.2f}",
                    ]
                )
            return True
        except OSError as exc:
            print(f"[WARN] Failed to write emotion log: {exc}")
            return False
