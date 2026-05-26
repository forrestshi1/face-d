# Real-time Facial Emotion Recognition System

OpenCV と DeepFace を組み合わせた、リアルタイム表情認識の二次開発プロジェクトです。既存の学習済みモデルをそのまま見せるだけではなく、カメラ入力、推論間隔の制御、結果の安定化、ログ保存、可視化分析までを小さな実用アプリとしてまとめています。

このプロジェクトでは DeepFace のコア処理は変更していません。DeepFace は感情推定エンジンとして利用し、その周辺にリアルタイム処理と運用しやすい仕組みを実装しています。

## Project Overview

本项目通过电脑摄像头实时读取视频帧，并按固定间隔调用 `DeepFace.analyze(actions=["emotion"])` 进行表情识别。为了减少实时画面中 `happy`、`neutral`、`sad` 等结果频繁跳变，项目加入滑动窗口多数投票机制，并把每次有效识别记录到 CSV，方便后续统计和可视化。

它适合作为 IT/AI 技术支持岗位作品集中的一个小型工程项目，重点体现：

- 图像处理与摄像头实时输入
- DeepFace 模型集成与异常处理
- 表情分类结果稳定化
- 日志记录与结果追踪
- 基于日志的可视化分析

## Tech Stack

- Python
- OpenCV
- DeepFace
- pandas
- matplotlib
- pathlib / csv / collections

## Features

- 使用 OpenCV 调用本机摄像头并显示实时画面。
- 每隔 `config.ANALYSIS_INTERVAL_SEC` 秒进行一次 DeepFace 表情识别，避免每帧推理造成过高负载。
- 实时显示平滑后的表情、原始识别结果、置信度、推理耗时和 FPS。
- 使用最近 `config.SMOOTHING_WINDOW_SIZE` 次结果做多数投票，降低识别结果抖动。
- 自动创建 `logs/emotion_log.csv`，记录时间、原始表情、平滑表情、置信度和推理耗时。
- 使用 `analyze_log.py` 输出情绪次数、占比、平均置信度，并生成图表。
- 支持在 `config.py` 中切换 `DETECTOR_BACKEND`，例如 `opencv`、`retinaface`、`mediapipe`。
- 支持可选截图保存到 `captures/`。
- 实时画面展示最近 10 秒的情绪状态摘要。

## Directory Structure

```text
face_emotion_project/
├── app.py
├── config.py
├── emotion_smoother.py
├── emotion_logger.py
├── analyze_log.py
├── requirements.txt
├── README.md
├── captures/
├── logs/
└── reports/
```

## Installation

```powershell
cd E:\face-d\face_emotion_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果使用 `mediapipe` detector backend，可能需要额外安装：

```powershell
pip install mediapipe
```

## Run

启动实时识别：

```powershell
python app.py
```

摄像头窗口打开后，按 `q` 退出。

生成日志分析图表：

```powershell
python analyze_log.py
```

输出文件：

- `logs/emotion_log.csv`
- `reports/emotion_count.png`
- `reports/emotion_timeline.png`
- `captures/` 中的可选截图

## Configuration

常用参数集中在 `config.py`：

- `CAMERA_INDEX`: 摄像头编号。
- `ANALYSIS_INTERVAL_SEC`: DeepFace 推理间隔。
- `SMOOTHING_WINDOW_SIZE`: 滑动窗口大小。
- `DETECTOR_BACKEND`: 人脸检测后端。
- `SAVE_CAPTURES`: 是否保存识别截图。
- `RECENT_STATUS_SECONDS`: 实时画面上统计最近多少秒的情绪状态。

## Implementation Notes

这个项目的重点不是重新训练模型，而是把现成 AI 能力接入一个更接近实际使用场景的小系统。实时识别通常会遇到几个问题：模型推理较慢、单次结果容易抖动、失败帧不能让程序崩溃、识别结果需要留痕分析。项目围绕这些问题做了轻量工程化处理。

- `app.py` 负责摄像头输入、定时推理、画面叠加显示和主循环异常处理。
- `emotion_smoother.py` 用滑动窗口多数投票平滑识别结果。
- `emotion_logger.py` 将有效识别结果持续写入 CSV。
- `analyze_log.py` 将日志转换为统计结果和图表。
- `config.py` 集中管理运行参数，方便根据机器性能调整。

## Resume Description in Japanese

OpenCV と DeepFace を用いて、リアルタイム表情認識アプリケーションを開発しました。カメラ映像から一定間隔で感情推定を行い、スライディングウィンドウによる多数決で結果のブレを軽減しました。また、推論結果・信頼度・処理時間を CSV に記録し、pandas と matplotlib を用いて感情分布と時系列変化を可視化しました。

## Interview Explanation in Japanese

このプロジェクトでは、DeepFace のソースコードを直接変更せず、外部ライブラリとして利用する形で実装しました。リアルタイム処理では毎フレーム推論すると負荷が高く、結果も不安定になりやすいため、一定間隔で推論を実行し、直近の結果を多数決で平滑化しています。さらに、認識結果・信頼度・推論時間を CSV に保存し、後からグラフで分析できるようにしました。AI モデルの利用だけでなく、運用時のログ管理、可視化、エラー処理まで意識して実装した点が特徴です。
