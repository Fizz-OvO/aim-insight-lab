"""Phase 3 拡張基盤：VALORANT 録画読み込み＆実戦撃ち合いアダプター"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from aim_analyzer.config import DATA_DIR
from aim_analyzer.models import ConditionTags, RunRecord, UnifiedAimEvent
from aim_analyzer.parsers import BaseIngestAdapter

# 16:9 画面に対する限定ROI領域（x1, y1, x2, y2 の相対比率）
# 全フレーム解析を避け、バースト時刻近傍のみ軽量スキャンするためのプリセット
VALORANT_ROI_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "killfeed": (0.72, 0.06, 0.99, 0.28),  # 右上キルフィード領域
    "ammo": (0.62, 0.88, 0.72, 0.96),      # 下部弾数表示領域
}

OPPOSITE_MOVE_KEYS: dict[str, str] = {"A": "D", "D": "A", "W": "S", "S": "W"}


def analyze_valorant_key_sync(
    raw_samples: list[dict[str, Any]],
    burst_gap_ms: int = 350,
    fire_triggers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Raw Input ログから VALORANT の射撃バースト初弾を抽出し、
    - 移動キー離し（または逆キー入力）〜初弾の差分 (stop_to_shot_ms)
    - 初弾〜CTRL(しゃがみ)押下の差分 (shot_to_crouch_ms)
    のヒストグラムと集計値を算出する。
    """
    from aim_analyzer.analysis.segmentation import extract_fire_events

    if not raw_samples:
        return {"ready": False, "burst_count": 0, "bursts": []}

    sorted_samples = sorted(raw_samples, key=lambda s: int(s.get("t", 0)))
    shots = extract_fire_events(sorted_samples, fire_triggers=fire_triggers or ["LMB"])
    if not shots:
        return {"ready": False, "burst_count": 0, "bursts": []}

    # 直前射撃から burst_gap_ms 以上空いた射撃だけを新規バーストの「初弾」とする
    first_shots: list[dict[str, Any]] = []
    prev_shot_t: Optional[int] = None
    for sh in shots:
        cur_t = int(sh["t"])
        if prev_shot_t is None or (cur_t - prev_shot_t) >= burst_gap_ms:
            first_shots.append(sh)
        prev_shot_t = cur_t

    key_events = [s for s in sorted_samples if s.get("type") == "key"]
    move_keys = {"W", "A", "S", "D"}
    crouch_keys = {"CTRL", "LCTRL", "C"}

    bursts_out: list[dict[str, Any]] = []
    stop_deltas: list[float] = []
    crouch_deltas: list[float] = []
    moving_shot_count = 0
    optimal_stop_count = 0
    wait_loss_count = 0
    instant_crouch_count = 0

    for idx, sh in enumerate(first_shots):
        shot_t = int(sh["t"])
        pressed: set[str] = set()
        last_stop_t: Optional[int] = None
        last_move_down_key: Optional[str] = None
        crouch_down_t: Optional[int] = None

        for ke in key_events:
            kt = int(ke["t"])
            key = str(ke.get("key", "")).upper()
            st = ke.get("state")

            if kt <= shot_t:
                if st == "down":
                    # 反対キー入力（カウンターストレイフ）をストッピング開始とみなす
                    if key in move_keys and OPPOSITE_MOVE_KEYS.get(key) in pressed:
                        last_stop_t = kt
                    pressed.add(key)
                    if key in move_keys:
                        last_move_down_key = key
                    if key in crouch_keys and crouch_down_t is None and (shot_t - kt) <= 500:
                        crouch_down_t = kt
                elif st == "up":
                    pressed.discard(key)
                    if key in move_keys and not any(k in pressed for k in move_keys):
                        last_stop_t = kt
            elif kt <= shot_t + 500:
                if st == "down" and key in crouch_keys and crouch_down_t is None:
                    crouch_down_t = kt
            else:
                break

        # A/D や W/S の同時押し（カウンターストレイフによる速度相殺）は移動中とみなさない
        moving_x = ("A" in pressed) != ("D" in pressed)
        moving_y = ("W" in pressed) != ("S" in pressed)
        is_moving_at_shot = moving_x or moving_y
        stop_to_shot_ms: Optional[int] = None
        if is_moving_at_shot:
            moving_shot_count += 1
            stop_to_shot_ms = -10  # 移動中発射（走り撃ち）
        elif last_stop_t is not None and (shot_t - last_stop_t) <= 1000:
            stop_to_shot_ms = shot_t - last_stop_t
            stop_deltas.append(float(stop_to_shot_ms))
            if 0 <= stop_to_shot_ms <= 150:
                optimal_stop_count += 1
            elif stop_to_shot_ms > 150:
                wait_loss_count += 1

        shot_to_crouch_ms: Optional[int] = None
        if crouch_down_t is not None:
            shot_to_crouch_ms = crouch_down_t - shot_t
            crouch_deltas.append(float(shot_to_crouch_ms))
            if -100 <= shot_to_crouch_ms <= 150:
                instant_crouch_count += 1

        bursts_out.append(
            {
                "burst_index": idx + 1,
                "timestamp_ms": shot_t,
                "is_moving_shot": is_moving_at_shot,
                "stop_to_shot_ms": stop_to_shot_ms,
                "shot_to_crouch_ms": shot_to_crouch_ms,
                "last_move_key": last_move_down_key,
            }
        )

    n = len(first_shots)
    # ストッピング差分ヒストグラム（6ビン）
    stop_bins = [
        {"label": "走り撃ち(<0ms)", "count": moving_shot_count},
        {"label": "0-50ms", "count": sum(1 for d in stop_deltas if 0 <= d < 50)},
        {"label": "50-100ms", "count": sum(1 for d in stop_deltas if 50 <= d < 100)},
        {"label": "100-150ms", "count": sum(1 for d in stop_deltas if 100 <= d <= 150)},
        {"label": "150-250ms", "count": sum(1 for d in stop_deltas if 150 < d <= 250)},
        {"label": "250ms+", "count": sum(1 for d in stop_deltas if d > 250)},
    ]
    crouch_bins = [
        {"label": "撃つ前(<0ms)", "count": sum(1 for d in crouch_deltas if d < 0)},
        {"label": "0-80ms", "count": sum(1 for d in crouch_deltas if 0 <= d < 80)},
        {"label": "80-150ms", "count": sum(1 for d in crouch_deltas if 80 <= d <= 150)},
        {"label": "150-300ms", "count": sum(1 for d in crouch_deltas if 150 < d <= 300)},
        {"label": "300-500ms", "count": sum(1 for d in crouch_deltas if d > 300)},
    ]

    return {
        "ready": True,
        "burst_count": n,
        "moving_shot_rate_pct": round(moving_shot_count / n * 100.0, 1),
        "optimal_stop_rate_pct": round(optimal_stop_count / n * 100.0, 1),
        "wait_loss_rate_pct": round(wait_loss_count / n * 100.0, 1),
        "median_stop_to_shot_ms": round(float(np.median(stop_deltas)), 1) if stop_deltas else None,
        "instant_crouch_rate_pct": round(instant_crouch_count / n * 100.0, 1),
        "crouch_usage_rate_pct": round(len(crouch_deltas) / n * 100.0, 1),
        "median_shot_to_crouch_ms": round(float(np.median(crouch_deltas)), 1) if crouch_deltas else None,
        "stop_histogram": stop_bins,
        "crouch_histogram": crouch_bins,
        "bursts": bursts_out[:100],
    }


def extract_burst_clip(
    video_path: Path | str,
    burst_ts_ms: int,
    video_start_ms: Optional[int] = None,
    margin_sec: float = 3.0,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    全フレーム解析を行わず、録画開始時刻と射撃バースト時刻の差分から
    前後 margin_sec 秒（既定3秒）のみをオンデマンド抽出して MP4 クリップを書き出す。
    """
    meta = inspect_valorant_video(video_path)
    src = Path(video_path)
    inferred_start_ms = (
        int(video_start_ms)
        if video_start_ms is not None
        else int(src.stat().st_mtime * 1000 - meta.duration_sec * 1000)
    )
    center_sec = (int(burst_ts_ms) - inferred_start_ms) / 1000.0
    if center_sec < 0 or center_sec > meta.duration_sec:
        raise ValueError(
            f"指定バースト時刻は録画範囲外です（算出位置: {center_sec:.1f}s / 動画長: {meta.duration_sec:.1f}s）。"
        )

    start_sec = max(0.0, center_sec - margin_sec)
    end_sec = min(meta.duration_sec, center_sec + margin_sec)

    import cv2  # type: ignore

    clips_dir = output_dir or (DATA_DIR / "clips")
    clips_dir.mkdir(parents=True, exist_ok=True)
    out_path = clips_dir / f"clip_{src.stem[:20]}_{int(center_sec)}s.mp4"

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けませんでした: {src}")

    try:
        fps = meta.fps if meta.fps > 0 else 60.0
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (meta.width, meta.height))
        written = 0
        try:
            cur = start_frame
            while cur <= end_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                written += 1
                cur += 1
        finally:
            writer.release()
    finally:
        cap.release()

    return {
        "clip_path": str(out_path),
        "center_sec": round(center_sec, 2),
        "start_sec": round(start_sec, 2),
        "end_sec": round(end_sec, 2),
        "frames_written": written,
    }


@dataclass
class VideoMetadata:
    """録画ファイルの基本メタ情報"""

    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


def inspect_valorant_video(video_path: Path | str) -> VideoMetadata:
    """
    OpenCV (cv2) を用いて VALORANT 録画のメタ情報（解像度・FPS・長さ）を取得する。
    Phase 3 でキルログ検出や撃ち合い区間切り出しを行う際のエントリーポイントとなる。
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"録画ファイルが見つかりません: {path}")

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "録画解析には opencv-python が必要です（pip install opencv-python）。"
        ) from exc

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"動画ファイルを開けませんでした: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=str(path),
            fps=round(fps, 2),
            frame_count=frame_count,
            width=width,
            height=height,
            duration_sec=round(duration_sec, 2),
        )
    finally:
        cap.release()


def infer_movement_context_at_shot(
    key_events: list[dict[str, Any]],
    shot_ts_ms: int,
    stop_window_ms: float = 120.0,
) -> dict[str, Optional[bool]]:
    """
    Raw Input のキーログ（WASD / CTRL）から、射撃時の実戦コンテキストを自動判定する。
    - stopped_before_shot: 射撃直前に移動キー（W/A/S/D）が離されているか
    - crouched: 射撃時にしゃがみキー（CTRL / LCTRL / C）が押下中か
    """
    move_keys = {"W", "A", "S", "D"}
    crouch_keys = {"CTRL", "LCTRL", "C"}

    pressed: set[str] = set()
    last_move_release_ms: Optional[int] = None

    for ev in key_events:
        t = ev.get("t", 0)
        if t > shot_ts_ms:
            break
        key = ev.get("key", "")
        state = ev.get("state", "")
        if state == "down":
            pressed.add(key)
        elif state == "up":
            pressed.discard(key)
            if key in move_keys:
                last_move_release_ms = t

    is_moving = any(k in pressed for k in move_keys)
    crouched = any(k in pressed for k in crouch_keys)

    if is_moving:
        stopped_before_shot = False
    elif last_move_release_ms is not None and (shot_ts_ms - last_move_release_ms) <= stop_window_ms * 5:
        stopped_before_shot = True
    else:
        stopped_before_shot = True if key_events else None

    return {
        "stopped_before_shot": stopped_before_shot,
        "crouched": crouched if key_events else None,
    }


class ValorantVideoAdapter(BaseIngestAdapter):
    """
    Phase 3 用 VALORANT 録画＆Raw Input統合アダプター。
    現在は動画メタ情報読み込み＋Raw Inputキー状態からのストッピング/しゃがみ判定基盤を提供。
    将来的にキルログOCR・敵検出による交戦距離(distance_band)・命中判定をここに追加する。
    """

    source_name = "valorant_match"

    def parse_file(
        self,
        file_path: Path,
        session_id: str,
        raw_samples: Optional[list[dict[str, Any]]] = None,
        tags: Optional[ConditionTags] = None,
    ) -> tuple[RunRecord, list[UnifiedAimEvent]]:
        meta = inspect_valorant_video(file_path)
        started_ms = int(file_path.stat().st_mtime * 1000 - meta.duration_sec * 1000)
        run = RunRecord(
            run_id=f"val_{file_path.stem[:16]}_{started_ms % 100000}",
            session_id=session_id,
            source=self.source_name,
            scenario=f"VALORANT:{file_path.stem}",
            started_at_ms=started_ms,
            duration_sec=meta.duration_sec,
            score=0.0,
            extra={
                "video_meta": {
                    "fps": meta.fps,
                    "width": meta.width,
                    "height": meta.height,
                    "duration_sec": meta.duration_sec,
                },
                "status": "phase3_ready",
            },
        )
        # Raw Inputが紐づいている場合は分析エンジンでイベント化可能（Phase 3で動画フレーム同期を拡張）
        return run, []
