"""Emotion smoothing utilities based on a sliding majority vote window."""

from collections import Counter, deque
from typing import Deque, Iterable


class EmotionSmoother:
    """Reduce emotion flicker by voting over recent recognition results."""

    def __init__(self, window_size: int) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be greater than 0")
        self.window_size = window_size
        self._window: Deque[str] = deque(maxlen=window_size)

    def add(self, emotion: str) -> str:
        """Add a raw emotion and return the current smoothed emotion."""
        normalized = emotion.strip().lower()
        if not normalized:
            raise ValueError("emotion must not be empty")

        self._window.append(normalized)
        return self.current

    @property
    def current(self) -> str:
        """Return the majority emotion, using recency to break ties."""
        if not self._window:
            return "unknown"

        counts = Counter(self._window)
        max_count = max(counts.values())
        tied = {emotion for emotion, count in counts.items() if count == max_count}

        for emotion in reversed(self._window):
            if emotion in tied:
                return emotion

        return self._window[-1]

    @property
    def values(self) -> Iterable[str]:
        """Expose a safe snapshot of the current smoothing window."""
        return tuple(self._window)

    def reset(self) -> None:
        """Clear all remembered emotion values."""
        self._window.clear()
