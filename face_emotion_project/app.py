"""Real-time facial emotion recognition powered by OpenCV and DeepFace."""

from __future__ import annotations

import os
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Deque

import config
from emotion_logger import EmotionLogger
from emotion_smoother import EmotionSmoother

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    from deepface import DeepFace  # type: ignore
except ImportError:
    DeepFace = None  # type: ignore


@dataclass
class EmotionResult:
    raw_emotion: str
    confidence: float
    inference_time_ms: float
    error: str | None = None


EMOTION_COLORS = {
    "angry": (50, 50, 255),
    "disgust": (80, 120, 80),
    "fear": (180, 80, 180),
    "happy": (60, 220, 60),
    "sad": (255, 140, 60),
    "surprise": (80, 220, 255),
    "neutral": (230, 230, 230),
    "unknown": (180, 180, 180),
}


def ensure_output_dirs() -> None:
    """Create output folders used by logging, reports, and captures."""
    for directory in (config.LOG_DIR, config.REPORT_DIR, config.CAPTURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def check_dependencies() -> bool:
    """Print friendly setup hints when optional runtime dependencies are missing."""
    missing = []
    if cv2 is None:
        missing.append("opencv-python")
    if DeepFace is None:
        missing.append("deepface")

    if not missing:
        return True

    print("[ERROR] Missing dependencies: " + ", ".join(missing))
    print("Install them with: pip install -r requirements.txt")
    return False


def open_camera() -> Any:
    """Open the configured local camera, with a Windows-friendly fallback."""
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed")

    if os.name == "nt" and config.USE_DSHOW_ON_WINDOWS:
        capture = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(config.CAMERA_INDEX)
    else:
        capture = cv2.VideoCapture(config.CAMERA_INDEX)

    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    return capture


def _region_area(result: dict[str, Any]) -> int:
    region = result.get("region") or result.get("facial_area") or {}
    return int(region.get("w", 0)) * int(region.get("h", 0))


def select_primary_face_result(analysis: Any) -> dict[str, Any]:
    """DeepFace may return one dict or a list; use the largest face if several exist."""
    if isinstance(analysis, list):
        if not analysis:
            return {}
        return max(analysis, key=_region_area)

    if isinstance(analysis, dict):
        return analysis

    return {}


def analyze_frame(frame: Any) -> EmotionResult:
    """Run DeepFace emotion analysis on a single frame without crashing the UI loop."""
    if DeepFace is None:
        return EmotionResult("unknown", 0.0, 0.0, "DeepFace is not installed")

    started_at = time.perf_counter()
    try:
        try:
            analysis = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend=config.DETECTOR_BACKEND,
                enforce_detection=config.ENFORCE_DETECTION,
                silent=True,
            )
        except TypeError:
            # Older DeepFace versions may not support the silent parameter.
            analysis = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend=config.DETECTOR_BACKEND,
                enforce_detection=config.ENFORCE_DETECTION,
            )
    except Exception as exc:  # DeepFace can fail on no-face, backend, or model issues.
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        return EmotionResult("unknown", 0.0, elapsed_ms, str(exc))

    elapsed_ms = (time.perf_counter() - started_at) * 1000
    result = select_primary_face_result(analysis)
    raw_emotion = str(result.get("dominant_emotion") or "").lower()
    emotion_scores = result.get("emotion") or {}

    if not raw_emotion:
        return EmotionResult("unknown", 0.0, elapsed_ms, "No dominant emotion found")

    try:
        confidence = float(emotion_scores.get(raw_emotion, 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return EmotionResult(raw_emotion, confidence, elapsed_ms)


def update_recent_history(
    recent_history: Deque[tuple[float, str]], emotion: str, now: float
) -> str:
    """Track and summarize smoothed emotions within the configured recent window."""
    recent_history.append((now, emotion))
    cutoff = now - config.RECENT_STATUS_SECONDS

    while recent_history and recent_history[0][0] < cutoff:
        recent_history.popleft()

    counts = Counter(item[1] for item in recent_history)
    return " | ".join(f"{emotion}:{count}" for emotion, count in counts.most_common(3))


def maybe_save_capture(
    frame: Any,
    emotion: str,
    confidence: float,
    now: float,
    last_capture_at: float,
) -> float:
    """Save throttled recognition screenshots when enabled in config.py."""
    if cv2 is None or not config.SAVE_CAPTURES:
        return last_capture_at

    if confidence < config.CAPTURE_CONFIDENCE_THRESHOLD:
        return last_capture_at

    if now - last_capture_at < config.CAPTURE_MIN_INTERVAL_SEC:
        return last_capture_at

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_emotion = "".join(char for char in emotion if char.isalnum() or char == "_")
    capture_file = config.CAPTURE_DIR / f"{timestamp}_{safe_emotion}_{confidence:.0f}.jpg"

    try:
        cv2.imwrite(str(capture_file), frame)
        return now
    except Exception as exc:
        print(f"[WARN] Failed to save capture: {exc}")
        return last_capture_at


def draw_overlay(frame: Any, state: dict[str, Any]) -> None:
    """Draw recognition status on the OpenCV preview frame."""
    if cv2 is None:
        return

    overlay = frame.copy()
    height, width = frame.shape[:2]
    panel_height = min(155, height)
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, config.OVERLAY_ALPHA, frame, 1 - config.OVERLAY_ALPHA, 0, frame)

    emotion = state.get("smoothed_emotion", "unknown")
    raw_emotion = state.get("raw_emotion", "unknown")
    color = EMOTION_COLORS.get(emotion, EMOTION_COLORS["unknown"])

    lines = [
        (f"Emotion: {emotion}  (raw: {raw_emotion})", color),
        (
            "Confidence: "
            f"{state.get('confidence', 0.0):.1f}% | "
            f"Inference: {state.get('inference_time_ms', 0.0):.0f} ms | "
            f"FPS: {state.get('fps', 0.0):.1f}",
            (240, 240, 240),
        ),
        (
            f"Last {config.RECENT_STATUS_SECONDS}s: "
            f"{state.get('recent_status') or 'waiting for valid recognition'}",
            (220, 220, 220),
        ),
        (
            f"Detector: {config.DETECTOR_BACKEND} | Press q to quit",
            (200, 200, 200),
        ),
    ]

    status_message = state.get("status_message")
    if status_message:
        lines.append((f"Status: {status_message[:100]}", (100, 220, 255)))

    y = 28
    for text, line_color in lines:
        cv2.putText(
            frame,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.FONT_SCALE,
            line_color,
            config.FONT_THICKNESS,
            cv2.LINE_AA,
        )
        y += 26


def run() -> int:
    """Main application loop."""
    ensure_output_dirs()
    if not check_dependencies():
        return 1

    capture = open_camera()
    if not capture.isOpened():
        print(f"[ERROR] Could not open camera index {config.CAMERA_INDEX}.")
        print("Please check camera permissions or change CAMERA_INDEX in config.py.")
        return 1

    smoother = EmotionSmoother(config.SMOOTHING_WINDOW_SIZE)
    logger = EmotionLogger(config.LOG_FILE)
    recent_history: Deque[tuple[float, str]] = deque()

    state: dict[str, Any] = {
        "raw_emotion": "waiting",
        "smoothed_emotion": "waiting",
        "confidence": 0.0,
        "inference_time_ms": 0.0,
        "fps": 0.0,
        "recent_status": "",
        "status_message": "Model warming up...",
    }

    last_analysis_at = 0.0
    last_capture_at = 0.0
    previous_frame_at = time.perf_counter()

    print("Real-time emotion recognition started. Press q in the preview window to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                state["status_message"] = "Failed to read camera frame"
                time.sleep(0.1)
                continue

            now = time.perf_counter()
            delta = max(now - previous_frame_at, 1e-6)
            previous_frame_at = now
            state["fps"] = 1.0 / delta

            if now - last_analysis_at >= config.ANALYSIS_INTERVAL_SEC:
                last_analysis_at = now
                result = analyze_frame(frame)

                if result.error:
                    state["status_message"] = f"DeepFace skipped: {result.error}"
                    state["inference_time_ms"] = result.inference_time_ms
                else:
                    smoothed_emotion = smoother.add(result.raw_emotion)
                    recent_status = update_recent_history(recent_history, smoothed_emotion, now)

                    state.update(
                        {
                            "raw_emotion": result.raw_emotion,
                            "smoothed_emotion": smoothed_emotion,
                            "confidence": result.confidence,
                            "inference_time_ms": result.inference_time_ms,
                            "recent_status": recent_status,
                            "status_message": "",
                        }
                    )

                    logger.log(
                        raw_emotion=result.raw_emotion,
                        smoothed_emotion=smoothed_emotion,
                        confidence=result.confidence,
                        inference_time_ms=result.inference_time_ms,
                    )
                    last_capture_at = maybe_save_capture(
                        frame,
                        smoothed_emotion,
                        result.confidence,
                        now,
                        last_capture_at,
                    )

            draw_overlay(frame, state)
            cv2.imshow(config.WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
