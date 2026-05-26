"""Configuration for the real-time emotion recognition project."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

LOG_DIR = BASE_DIR / "logs"
REPORT_DIR = BASE_DIR / "reports"
CAPTURE_DIR = BASE_DIR / "captures"
LOG_FILE = LOG_DIR / "emotion_log.csv"

# Camera settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
USE_DSHOW_ON_WINDOWS = True
WINDOW_NAME = "DeepFace Real-time Emotion Recognition"

# Recognition settings
ANALYSIS_INTERVAL_SEC = 0.75
DETECTOR_BACKEND = "opencv"  # Examples: opencv, retinaface, mediapipe
ENFORCE_DETECTION = False

# Stabilization settings
SMOOTHING_WINDOW_SIZE = 5
RECENT_STATUS_SECONDS = 10

# Optional capture settings
SAVE_CAPTURES = False
CAPTURE_MIN_INTERVAL_SEC = 5.0
CAPTURE_CONFIDENCE_THRESHOLD = 50.0

# Display settings
OVERLAY_ALPHA = 0.65
FONT_SCALE = 0.55
FONT_THICKNESS = 1
