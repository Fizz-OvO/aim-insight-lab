"""動作セグメンテーションモジュール（Ballistic / Micro-Correction / Confirm の3フェーズ分割）"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

from aim_analyzer.config import ANALYSIS_PARAMS


@dataclass
class AimSegment:
    """1回のエイム動作（1ms等間隔リサンプリング済み）"""

    start_ts_ms: int
    shot_ts_ms: int
    end_ts_ms: int
    # 1ms間隔の配列（長さ N）
    t_ms: np.ndarray  # 相対時刻 0 .. N-1 (ms)
    x: np.ndarray  # 累積相対位置 X (px)
    y: np.ndarray  # 累積相対位置 Y (px)
    vx: np.ndarray  # 速度 X (px/s)
    vy: np.ndarray  # 速度 Y (px/s)
    speed: np.ndarray  # 速さ (px/s)
    ax: np.ndarray  # 加速度 X (px/s^2)
    ay: np.ndarray  # 加速度 Y (px/s^2)
    jx: np.ndarray  # 躍度 X (px/s^3)
    jy: np.ndarray  # 躍度 Y (px/s^3)
    # フェーズ境界インデックス
    peak_idx: int
    ballistic_end_idx: int
    shot_idx: int
    is_tracking: bool = False


def _smooth_1d(
    arr: np.ndarray,
    method: str = "savgol",
    window_ms: int = 9,
    polyorder: int = 3,
    cutoff_hz: float = 35.0,
) -> np.ndarray:
    """
    1msサンプリング配列に対し、高周波量子化ノイズを除去する平滑化フィルタを適用する。
    - savgol: Savitzky-Golay フィルタ（既定：窓幅9ms・次数3）
    - butter: 2次ゼロ位相 Butterworth ローパスフィルタ（filtfilt）
    """
    n = len(arr)
    if n < 5:
        return arr

    if method == "butter" and n >= 15:
        nyq = 500.0  # 1000Hz / 2
        wn = min(0.95, max(0.01, cutoff_hz / nyq))
        b, a = butter(2, wn, btype="low")
        return filtfilt(b, a, arr)

    # Savitzky-Golay（窓幅は必ず奇数かつ polyorder < window <= n）
    w = int(window_ms)
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if n % 2 == 1 else n - 1
    p = min(int(polyorder), w - 1)
    if w < 3 or p < 1:
        return arr
    return savgol_filter(arr, window_length=w, polyorder=p, mode="interp")


def _resample_moves_1ms(
    moves: list[dict[str, Any]],
    start_ms: int,
    end_ms: int,
    smoothing_method: str = "savgol",
    savgol_window_ms: int = 9,
    savgol_polyorder: int = 3,
    butter_cutoff_hz: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """不均等間隔の (t, dx, dy) を 1ms 等間隔グリッドへ集計・平滑化し、位置/速度/加速度/躍度を算出する。"""
    length = max(2, int(end_ms - start_ms) + 1)
    dx_grid = np.zeros(length, dtype=np.float64)
    dy_grid = np.zeros(length, dtype=np.float64)

    for m in moves:
        idx = int(m["t"] - start_ms)
        if 0 <= idx < length:
            dx_grid[idx] += float(m.get("dx", 0.0))
            dy_grid[idx] += float(m.get("dy", 0.0))

    # 累積座標
    x = np.cumsum(dx_grid)
    y = np.cumsum(dy_grid)
    t_ms = np.arange(length, dtype=np.float64)

    # 1段目平滑化（位置）
    x_s = _smooth_1d(x, smoothing_method, savgol_window_ms, savgol_polyorder, butter_cutoff_hz)
    y_s = _smooth_1d(y, smoothing_method, savgol_window_ms, savgol_polyorder, butter_cutoff_hz)

    dt_sec = 0.001
    vx = np.gradient(x_s, dt_sec)
    vy = np.gradient(y_s, dt_sec)
    speed = np.hypot(vx, vy)

    # 2段目平滑化（速度 -> 加速度・躍度の高周波ノイズ増幅を抑止）
    vx_s = _smooth_1d(vx, smoothing_method, min(7, savgol_window_ms), min(2, savgol_polyorder), butter_cutoff_hz)
    vy_s = _smooth_1d(vy, smoothing_method, min(7, savgol_window_ms), min(2, savgol_polyorder), butter_cutoff_hz)

    ax = np.gradient(vx_s, dt_sec)
    ay = np.gradient(vy_s, dt_sec)

    ax_s = _smooth_1d(ax, smoothing_method, min(7, savgol_window_ms), min(2, savgol_polyorder), butter_cutoff_hz)
    ay_s = _smooth_1d(ay, smoothing_method, min(7, savgol_window_ms), min(2, savgol_polyorder), butter_cutoff_hz)

    jx = np.gradient(ax_s, dt_sec)
    jy = np.gradient(ay_s, dt_sec)

    return t_ms, x, y, vx, vy, speed, ax, ay, jx, jy


def _find_ballistic_end(
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    speed: np.ndarray,
    shot_idx: int,
    velocity_ratio: float,
) -> tuple[int, int]:
    """
    初動フェーズ（Ballistic）のピーク速度点と終了点を特定する。
    ピーク速度を経た後、速度が peak * velocity_ratio 以下になるか、
    初動主軸方向に対して逆向き（内積 < 0）へ転じた点を初動終了とする。
    """
    if shot_idx <= 2:
        return 0, shot_idx

    pre_speed = speed[: shot_idx + 1]
    peak_idx = int(np.argmax(pre_speed))
    peak_v = float(pre_speed[peak_idx])

    if peak_v <= 1e-6:
        return 0, shot_idx

    # 初動の主方向ベクトル（始点 -> ピーク点）
    main_dx = x[peak_idx] - x[0]
    main_dy = y[peak_idx] - y[0]
    norm = float(np.hypot(main_dx, main_dy))
    if norm > 1e-6:
        ux, uy = main_dx / norm, main_dy / norm
    else:
        ux, uy = vx[peak_idx] / peak_v, vy[peak_idx] / peak_v

    threshold = peak_v * velocity_ratio
    ballistic_end_idx = shot_idx

    for i in range(peak_idx + 1, shot_idx + 1):
        proj_v = vx[i] * ux + vy[i] * uy
        if speed[i] <= threshold or proj_v < 0.0:
            ballistic_end_idx = i
            break

    return peak_idx, ballistic_end_idx


def extract_fire_events(
    sorted_samples: list[dict[str, Any]],
    fire_triggers: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    設定された射撃トリガー（LMB / RMB / SPACE 等の任意キー）から射撃押下イベントを抽出する。
    キーボードのOS自動リピート（upを挟まない連続down）は除外する。
    """
    triggers = {t.upper() for t in (fire_triggers or ["LMB"])}
    shots: list[dict[str, Any]] = []
    pressed_keys: set[str] = set()

    for s in sorted_samples:
        ev_type = s.get("type")
        if ev_type == "click":
            btn = str(s.get("btn", "")).lower()
            st = s.get("state")
            if st == "down":
                if btn == "left" and "LMB" in triggers:
                    shots.append(s)
                elif btn == "right" and "RMB" in triggers:
                    shots.append(s)
        elif ev_type == "key":
            k = str(s.get("key", "")).upper()
            st = s.get("state")
            if k in triggers:
                if st == "down" and k not in pressed_keys:
                    pressed_keys.add(k)
                    shots.append(s)
                elif st == "up":
                    pressed_keys.discard(k)
    return shots


def segment_raw_input(
    raw_samples: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
    fire_triggers: list[str] | None = None,
) -> list[AimSegment]:
    """
    連続するRaw Inputサンプル列を「1回のエイム動作（AimSegment）」へ分割する。
    クリック／設定射撃キー（LMB, SPACE等）を主軸とし、
    射撃トリガーが少ないトラッキング区間もフォールバックでセグメント化する。
    """
    cfg = {**ANALYSIS_PARAMS, **(params or {})}
    if not raw_samples:
        return []

    sorted_samples = sorted(raw_samples, key=lambda s: s.get("t", 0))
    moves = [s for s in sorted_samples if s.get("type") == "move"]
    shots = extract_fire_events(sorted_samples, fire_triggers=fire_triggers)

    if not moves:
        return []

    move_ts = [int(m["t"]) for m in moves]

    on_shot_win = int(cfg["on_shot_window_ms"])
    max_lookback = int(cfg["max_event_lookback_ms"])
    min_dist = float(cfg["min_event_distance_px"])
    idle_v = float(cfg["idle_velocity_px_per_sec"])
    bal_ratio = float(cfg["ballistic_end_velocity_ratio"])
    smooth_method = str(cfg.get("smoothing_method", "savgol"))
    sg_win = int(cfg.get("savgol_window_ms", 9))
    sg_poly = int(cfg.get("savgol_polyorder", 3))
    butter_hz = float(cfg.get("butter_cutoff_hz", 35.0))

    segments: list[AimSegment] = []

    # 1) クリック（射撃）ベースのイベント切り出し
    if shots:
        prev_shot_end = int(moves[0]["t"])
        for shot in shots:
            shot_ts = int(shot["t"])
            window_start = max(prev_shot_end, shot_ts - max_lookback)
            window_end = shot_ts + on_shot_win

            i0 = bisect_left(move_ts, window_start)
            i1 = bisect_right(move_ts, window_end)
            sub_moves = moves[i0:i1]
            if len(sub_moves) < 2:
                prev_shot_end = shot_ts + on_shot_win
                continue

            # 1ms等間隔へリサンプリング＆ゼロ位相平滑化
            t_ms, x, y, vx, vy, speed, ax, ay, jx, jy = _resample_moves_1ms(
                sub_moves,
                window_start,
                window_end,
                smoothing_method=smooth_method,
                savgol_window_ms=sg_win,
                savgol_polyorder=sg_poly,
                butter_cutoff_hz=butter_hz,
            )
            shot_idx = min(len(t_ms) - 1, max(1, shot_ts - window_start))

            # 射撃点からさかのぼって実際の動き出し点（静止状態が終わった点）を検出
            active_indices = np.where(speed[:shot_idx] > idle_v)[0]
            if len(active_indices) == 0:
                prev_shot_end = shot_ts + on_shot_win
                continue

            # 最初の有意な動き出し点（ただし途中に120ms以上の静止があればその直後から）
            start_offset = int(active_indices[0])
            for k in range(len(active_indices) - 1, 0, -1):
                if active_indices[k] - active_indices[k - 1] > 120:
                    start_offset = int(active_indices[k])
                    break

            # 開始点を基準にスライスし直し、座標を0起点に正規化
            actual_start_ts = window_start + start_offset
            x_seg = x[start_offset:] - x[start_offset]
            y_seg = y[start_offset:] - y[start_offset]
            t_seg = np.arange(len(x_seg), dtype=np.float64)
            vx_seg = vx[start_offset:]
            vy_seg = vy[start_offset:]
            sp_seg = speed[start_offset:]
            ax_seg = ax[start_offset:]
            ay_seg = ay[start_offset:]
            jx_seg = jx[start_offset:]
            jy_seg = jy[start_offset:]
            shot_rel_idx = min(len(t_seg) - 1, max(1, shot_ts - actual_start_ts))

            # 移動距離が小さすぎる誤クリック・連打は除外
            total_dist = float(np.sum(np.hypot(np.diff(x_seg[: shot_rel_idx + 1]), np.diff(y_seg[: shot_rel_idx + 1]))))
            if total_dist < min_dist:
                prev_shot_end = shot_ts + on_shot_win
                continue

            peak_idx, bal_end_idx = _find_ballistic_end(
                x_seg, y_seg, vx_seg, vy_seg, sp_seg, shot_rel_idx, bal_ratio
            )

            segments.append(
                AimSegment(
                    start_ts_ms=actual_start_ts,
                    shot_ts_ms=shot_ts,
                    end_ts_ms=window_end,
                    t_ms=t_seg,
                    x=x_seg,
                    y=y_seg,
                    vx=vx_seg,
                    vy=vy_seg,
                    speed=sp_seg,
                    ax=ax_seg,
                    ay=ay_seg,
                    jx=jx_seg,
                    jy=jy_seg,
                    peak_idx=peak_idx,
                    ballistic_end_idx=bal_end_idx,
                    shot_idx=shot_rel_idx,
                    is_tracking=False,
                )
            )
            prev_shot_end = shot_ts + on_shot_win

    # 2) トラッキング系シナリオ（クリックが0〜1回かつ移動区間が1.5秒以上の場合）の固定窓セグメント化
    #    単発クリック2回以上の短いタップランはクリック由来イベントをそのまま保持する
    total_move_span_ms = int(moves[-1]["t"]) - int(moves[0]["t"]) if len(moves) >= 2 else 0
    should_use_tracking_windows = (len(segments) == 0) or (
        len(segments) <= 1 and total_move_span_ms >= 1500
    )
    if should_use_tracking_windows:
        tracking_segments: list[AimSegment] = []
        first_t = int(moves[0]["t"])
        last_t = int(moves[-1]["t"])
        win_ms = 800
        cursor = first_t
        while cursor + win_ms <= last_t:
            i0 = bisect_left(move_ts, cursor)
            i1 = bisect_right(move_ts, cursor + win_ms)
            sub = moves[i0:i1]
            if len(sub) >= 10:
                t_ms, x, y, vx, vy, speed, ax, ay, jx, jy = _resample_moves_1ms(
                    sub,
                    cursor,
                    cursor + win_ms,
                    smoothing_method=smooth_method,
                    savgol_window_ms=sg_win,
                    savgol_polyorder=sg_poly,
                    butter_cutoff_hz=butter_hz,
                )
                total_dist = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
                if total_dist >= min_dist * 2:
                    shot_idx = len(t_ms) - 1
                    peak_idx, bal_end_idx = _find_ballistic_end(
                        x, y, vx, vy, speed, shot_idx, bal_ratio
                    )
                    tracking_segments.append(
                        AimSegment(
                            start_ts_ms=cursor,
                            shot_ts_ms=cursor + win_ms,
                            end_ts_ms=cursor + win_ms,
                            t_ms=t_ms,
                            x=x,
                            y=y,
                            vx=vx,
                            vy=vy,
                            speed=speed,
                            ax=ax,
                            ay=ay,
                            jx=jx,
                            jy=jy,
                            peak_idx=peak_idx,
                            ballistic_end_idx=bal_end_idx,
                            shot_idx=shot_idx,
                            is_tracking=True,
                        )
                    )
            cursor += win_ms
        if tracking_segments:
            segments = tracking_segments

    return segments
