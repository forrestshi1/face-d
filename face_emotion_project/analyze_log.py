"""Analyze emotion_log.csv and generate summary charts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

import config


REQUIRED_COLUMNS = {
    "timestamp",
    "raw_emotion",
    "smoothed_emotion",
    "confidence",
    "inference_time_ms",
}


def load_log() -> pd.DataFrame:
    """Load and validate the emotion log CSV."""
    if not config.LOG_FILE.exists():
        raise FileNotFoundError(
            f"Log file not found: {config.LOG_FILE}. Run app.py first to create data."
        )

    dataframe = pd.read_csv(config.LOG_FILE)
    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Log file is missing columns: {sorted(missing_columns)}")

    if dataframe.empty:
        raise ValueError("Log file has no recognition records yet.")

    dataframe["timestamp"] = pd.to_datetime(dataframe["timestamp"], errors="coerce")
    dataframe["confidence"] = pd.to_numeric(dataframe["confidence"], errors="coerce")
    dataframe["inference_time_ms"] = pd.to_numeric(
        dataframe["inference_time_ms"], errors="coerce"
    )
    dataframe["smoothed_emotion"] = dataframe["smoothed_emotion"].fillna("unknown")
    return dataframe.dropna(subset=["timestamp"])


def print_summary(dataframe: pd.DataFrame) -> pd.Series:
    """Print count, percentage, and confidence summaries."""
    emotion_counts = dataframe["smoothed_emotion"].value_counts()
    emotion_percentages = (emotion_counts / len(dataframe) * 100).round(2)
    average_confidence = dataframe["confidence"].mean()
    average_inference = dataframe["inference_time_ms"].mean()

    print("\nEmotion counts:")
    print(emotion_counts.to_string())
    print("\nEmotion percentages:")
    print(emotion_percentages.astype(str).add("%").to_string())
    print(f"\nAverage confidence: {average_confidence:.2f}%")
    print(f"Average inference time: {average_inference:.2f} ms")

    return emotion_counts


def save_count_chart(emotion_counts: pd.Series) -> None:
    """Save a bar chart of emotion counts."""
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = config.REPORT_DIR / "emotion_count.png"

    fig, ax = plt.subplots(figsize=(9, 5))
    emotion_counts.plot(kind="bar", ax=ax, color="#3A86FF")
    ax.set_title("Emotion Count")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f"Saved count chart: {output_file}")


def save_timeline_chart(dataframe: pd.DataFrame) -> None:
    """Save a timeline chart for smoothed emotion changes."""
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = config.REPORT_DIR / "emotion_timeline.png"

    timeline = dataframe.sort_values("timestamp").copy()
    emotions = sorted(timeline["smoothed_emotion"].dropna().unique())
    emotion_to_y = {emotion: index for index, emotion in enumerate(emotions)}
    timeline["emotion_y"] = timeline["smoothed_emotion"].map(emotion_to_y)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.step(
        timeline["timestamp"],
        timeline["emotion_y"],
        where="post",
        color="#FB5607",
        linewidth=2,
    )
    ax.scatter(
        timeline["timestamp"],
        timeline["emotion_y"],
        color="#FFBE0B",
        edgecolors="#333333",
        s=35,
        zorder=3,
    )
    ax.set_title("Smoothed Emotion Timeline")
    ax.set_xlabel("Time")
    ax.set_ylabel("Emotion")
    ax.set_yticks(list(emotion_to_y.values()))
    ax.set_yticklabels(list(emotion_to_y.keys()))
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f"Saved timeline chart: {output_file}")


def main() -> int:
    """Run log analysis and report generation."""
    try:
        dataframe = load_log()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    emotion_counts = print_summary(dataframe)
    save_count_chart(emotion_counts)
    save_timeline_chart(dataframe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
