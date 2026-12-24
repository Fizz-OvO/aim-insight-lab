"""手元カメラ × Raw Input 突合 ＆ ホーム内外5ゾーン比較・手首vs腕比率・仮想パッド2Dマップ分析エンジン"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from aim_analyzer.analysis.factor_finder import METRIC_CATALOG, _extract_metric_value
from aim_analyzer.models import UnifiedAimEvent

ZONE_LABELS: dict[str, str] = {
    "home": "ホーム内",
    "off_home": "ホーム外（合計）",
    "left": "ホーム外：左",
    "right": "ホーム外：右",
    "forward": "ホーム外：奥",
    "back": "ホーム外：手前",
}

STYLE_LABELS: dict[str, str] = {
    "wrist": "手首メイン (>=65%)",
    "hybrid": "ハイブリッド (35-65%)",
    "arm": "腕メイン (<=35%)",
}


def _estimate_wrist_ratio(window_samples: list[dict[str, Any]]) -> tuple[Optional[float], Optional[str]]:
    """
    1エイム動作区間内の手元カメラサンプル列から、
    - 腕の並進移動量（手首ジョイント点の総移動距離）
    - 手首回転の寄与量（手長 × |Δθ_wrist|）
    を分解し、手首寄与率 (0..100%) とスタイル ('wrist' | 'hybrid' | 'arm') を算出する。
    """
    if len(window_samples) < 2:
        return None, None

    arm_move = 0.0
    wrist_rot_move = 0.0
    for i in range(1, len(window_samples)):
        p0, p1 = window_samples[i - 1], window_samples[i]
        wx0, wy0 = p0.get("wx"), p0.get("wy")
        wx1, wy1 = p1.get("wx"), p1.get("wy")
        wdeg0, wdeg1 = p0.get("wrist_deg"), p1.get("wrist_deg")
        x1, y1 = float(p1.get("x", 0.5)), float(p1.get("y", 0.5))

        if wx0 is not None and wy0 is not None and wx1 is not None and wy1 is not None:
            arm_move += math.hypot(float(wx1) - float(wx0), float(wy1) - float(wy0))
            hand_len = max(0.05, math.hypot(x1 - float(wx1), y1 - float(wy1)))
        else:
            # 手首座標が未取得のフレームは全体移動量からフォールバック
            x0, y0 = float(p0.get("x", 0.5)), float(p0.get("y", 0.5))
            arm_move += math.hypot(x1 - x0, y1 - y0) * 0.5
            hand_len = 0.10

        if wdeg0 is not None and wdeg1 is not None:
            d_rad = abs(math.radians(float(wdeg1) - float(wdeg0)))
            wrist_rot_move += hand_len * d_rad

    total = arm_move + wrist_rot_move
    if total < 1e-4:
        return None, None

    ratio = max(0.0, min(100.0, (wrist_rot_move / total) * 100.0))
    if ratio >= 65.0:
        style = "wrist"
    elif ratio <= 35.0:
        style = "arm"
    else:
        style = "hybrid"
    return round(ratio, 1), style


def _build_raw_cumsum(
    raw_samples: Optional[list[dict[str, Any]]],
) -> tuple[list[int], list[float], list[float]]:
    """Raw Input サンプル列から時刻ソート済みの累積 (dx, dy) 配列を O(N) で構築する。"""
    if not raw_samples:
        return [], [], []
    ordered_raw = sorted(raw_samples, key=lambda s: int(s.get("t", 0)))
    ts: list[int] = []
    cx: list[float] = []
    cy: list[float] = []
    ax = 0.0
    ay = 0.0
    for s in ordered_raw:
        ax += float(s.get("dx", 0.0) or 0.0)
        ay += float(s.get("dy", 0.0) or 0.0)
        ts.append(int(s.get("t", 0)))
        cx.append(ax)
        cy.append(ay)
    return ts, cx, cy


def _raw_delta_between(
    raw_ts: list[int],
    raw_cx: list[float],
    raw_cy: list[float],
    t0: int,
    t1: int,
) -> tuple[float, float]:
    """時刻区間 [t0, t1] における Raw Input の合計移動量 (dx, dy) を O(log N) で返す。"""
    if not raw_ts or t1 <= t0:
        return 0.0, 0.0
    i0 = bisect.bisect_right(raw_ts, t0) - 1
    i1 = bisect.bisect_right(raw_ts, t1) - 1
    x0 = raw_cx[i0] if i0 >= 0 else 0.0
    y0 = raw_cy[i0] if i0 >= 0 else 0.0
    x1 = raw_cx[i1] if i1 >= 0 else 0.0
    y1 = raw_cy[i1] if i1 >= 0 else 0.0
    return x1 - x0, y1 - y0


def _fit_raw_to_cam_matrix(
    ordered_hc: list[dict[str, Any]],
    raw_ts: list[int],
    raw_cx: list[float],
    raw_cy: list[float],
) -> Optional[np.ndarray]:
    """
    検出できている区間の (raw_dx, raw_dy) -> (cam_dx, cam_dy) ペアから、
    カメラの向き・反転・DPI・感度を自動吸収する 2x2 線形変換行列 M を最小二乗法で学習する。
    """
    if len(ordered_hc) < 8 or not raw_ts:
        return None
    X_list: list[list[float]] = []
    Y_list: list[list[float]] = []
    for i in range(1, len(ordered_hc)):
        s0, s1 = ordered_hc[i - 1], ordered_hc[i]
        t0, t1 = int(s0.get("t", 0)), int(s1.get("t", 0))
        dt = t1 - t0
        if dt < 20 or dt > 250:
            continue
        rdx, rdy = _raw_delta_between(raw_ts, raw_cx, raw_cy, t0, t1)
        if abs(rdx) + abs(rdy) < 5.0:
            continue
        cdx = float(s1.get("x", 0.5)) - float(s0.get("x", 0.5))
        cdy = float(s1.get("y", 0.5)) - float(s0.get("y", 0.5))
        # 外れ値（検出ジャンプ）を除外
        if abs(cdx) > 0.25 or abs(cdy) > 0.25:
            continue
        X_list.append([rdx, rdy])
        Y_list.append([cdx, cdy])

    if len(X_list) < 6:
        return None
    X = np.asarray(X_list, dtype=np.float64)
    Y = np.asarray(Y_list, dtype=np.float64)
    try:
        # 正則化付き最小二乗 (Ridge) で特異行列を防止
        XtX = X.T @ X + np.eye(2, dtype=np.float64) * 1e-4
        M = np.linalg.solve(XtX, X.T @ Y)  # shape (2, 2)
        if not np.all(np.isfinite(M)):
            return None
        return M
    except np.linalg.LinAlgError:
        return None


def _classify_interpolated_zone(
    x: float,
    y: float,
    home_x: float,
    home_y: float,
    home_radius: float,
    orientation_deg: int = 0,
    aspect: float = 16.0 / 9.0,
) -> tuple[str, float, bool]:
    """補完したカメラ正規化座標 (x, y) をプレイヤー視点＋アスペクト比補正でゾーン分類する。"""
    from aim_analyzer.logger.handcam import rotate_point_to_player_view

    vx, vy = rotate_point_to_player_view(x, y, orientation_deg)
    vhx, vhy = rotate_point_to_player_view(home_x, home_y, orientation_deg)
    rot = int(orientation_deg) % 360
    scale_x = 1.0 if rot in (90, 270) else aspect
    scale_y = aspect if rot in (90, 270) else 1.0
    dx = (vx - vhx) * scale_x
    dy = (vy - vhy) * scale_y
    dist = math.hypot(dx, dy)
    r = max(0.02, float(home_radius))
    offset = round(dist / r, 3)
    if offset <= 1.0:
        return "home", offset, True
    if abs(dx) >= abs(dy):
        return ("right" if dx > 0 else "left"), offset, False
    return ("forward" if dy < 0 else "back"), offset, False


def attach_handcam_to_events(
    events: list[UnifiedAimEvent],
    handcam_samples: list[dict[str, Any]],
    max_gap_ms: int = 250,
    raw_samples: Optional[list[dict[str, Any]]] = None,
    max_occlusion_ms: int = 5000,
    orientation_deg: Optional[int] = None,
) -> int:
    """
    UnifiedAimEvent 列に対し、手元カメラログから射撃時刻の位置・ゾーン・手首角度と、
    動作区間内の手首 vs 腕寄与率（wrist_ratio_pct / aim_style）を突合して context に付与する。
    モニターの影などで手が未検出になった区間（max_gap_ms 超〜max_occlusion_ms 以内）は、
    直前・直後の検出点と Raw Input (dx, dy) の 2x2 アフィン変換＋ブリッジ補正で自動補完する。
    """
    if not events or not handcam_samples:
        return 0

    detected_only = [s for s in handcam_samples if s.get("detected", True)]
    if not detected_only:
        return 0

    ordered = sorted(detected_only, key=lambda s: int(s.get("t", 0)))
    ts_list = [int(s.get("t", 0)) for s in ordered]

    # モニター隠れ時の Raw Input 補完準備
    raw_ts, raw_cx, raw_cy = _build_raw_cumsum(raw_samples)
    M_raw_to_cam = _fit_raw_to_cam_matrix(ordered, raw_ts, raw_cx, raw_cy)

    # カメラ回転角の解決（引数未指定なら設定ファイルから取得）
    if orientation_deg is None:
        try:
            from aim_analyzer.settings import load_settings

            hc_cfg = load_settings().get("handcam_config") or {}
            orient_deg = int(hc_cfg.get("orientation_deg", 0)) % 360
        except Exception:
            orient_deg = 0
    else:
        orient_deg = int(orientation_deg) % 360

    matched_count = 0

    for ev in events:
        t_shot = int(ev.meta.timestamp_ms)
        dur_ms = int(ev.input_metrics.total_duration_ms or 250)
        t_start = t_shot - max(150, min(1200, dur_ms))

        idx = bisect.bisect_left(ts_list, t_shot)
        best: Optional[dict[str, Any]] = None
        best_diff = max_gap_ms + 1

        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < len(ordered):
                diff = abs(ts_list[cand_i] - t_shot)
                if diff < best_diff:
                    best_diff = diff
                    best = ordered[cand_i]

        if best is not None and best_diff <= max_gap_ms:
            ev.context.hand_x = float(best.get("x", 0.5))
            ev.context.hand_y = float(best.get("y", 0.5))
            ev.context.hand_offset = float(best.get("offset", 0.0))
            ev.context.hand_zone = str(best.get("zone", "home"))
            ev.context.in_home_position = bool(best.get("in_home", True))
            ev.context.hand_tremor = float(best.get("tremor", 0.0))
            if best.get("wrist_deg") is not None:
                ev.context.wrist_angle_deg = float(best["wrist_deg"])

            # 動作区間内のサンプルから手首 vs 腕比率を算出
            i0 = bisect.bisect_left(ts_list, t_start - 50)
            i1 = bisect.bisect_right(ts_list, t_shot + 50)
            w_ratio, style = _estimate_wrist_ratio(ordered[i0:i1])
            ev.context.wrist_ratio_pct = w_ratio
            ev.context.aim_style = style
            matched_count += 1
            continue

        # --- 未検出区間（モニター裏オクルージョン等）の Raw Input 自動補完 ---
        prev_s = ordered[idx - 1] if idx - 1 >= 0 else None
        next_s = ordered[idx] if idx < len(ordered) else None
        t_prev = int(prev_s.get("t", 0)) if prev_s is not None else None
        t_next = int(next_s.get("t", 0)) if next_s is not None else None

        est_x: Optional[float] = None
        est_y: Optional[float] = None
        ref_s: Optional[dict[str, Any]] = None

        if (
            prev_s is not None
            and next_s is not None
            and t_prev is not None
            and t_next is not None
            and 0 < (t_next - t_prev) <= max_occlusion_ms
        ):
            ref_s = prev_s
            x0, y0 = float(prev_s.get("x", 0.5)), float(prev_s.get("y", 0.5))
            x1, y1 = float(next_s.get("x", 0.5)), float(next_s.get("y", 0.5))
            alpha = max(0.0, min(1.0, (t_shot - t_prev) / float(t_next - t_prev)))
            if M_raw_to_cam is not None and raw_ts:
                rdx1, rdy1 = _raw_delta_between(raw_ts, raw_cx, raw_cy, t_prev, t_shot)
                rdx_all, rdy_all = _raw_delta_between(raw_ts, raw_cx, raw_cy, t_prev, t_next)
                d_fwd = np.array([rdx1, rdy1], dtype=np.float64) @ M_raw_to_cam
                d_all = np.array([rdx_all, rdy_all], dtype=np.float64) @ M_raw_to_cam
                # 終点誤差を経過時間比でブリッジ補正し、始点・終点に段差なく接続
                err_x = x1 - (x0 + float(d_all[0]))
                err_y = y1 - (y0 + float(d_all[1]))
                est_x = x0 + float(d_fwd[0]) + alpha * err_x
                est_y = y0 + float(d_fwd[1]) + alpha * err_y
            elif (t_next - t_prev) <= 2500:
                est_x = x0 + (x1 - x0) * alpha
                est_y = y0 + (y1 - y0) * alpha
        elif (
            prev_s is not None
            and t_prev is not None
            and 0 < (t_shot - t_prev) <= min(2500, max_occlusion_ms)
            and M_raw_to_cam is not None
            and raw_ts
        ):
            ref_s = prev_s
            x0, y0 = float(prev_s.get("x", 0.5)), float(prev_s.get("y", 0.5))
            rdx1, rdy1 = _raw_delta_between(raw_ts, raw_cx, raw_cy, t_prev, t_shot)
            d_fwd = np.array([rdx1, rdy1], dtype=np.float64) @ M_raw_to_cam
            est_x = x0 + float(d_fwd[0])
            est_y = y0 + float(d_fwd[1])

        if est_x is not None and est_y is not None and ref_s is not None:
            est_x = max(0.0, min(1.0, round(est_x, 4)))
            est_y = max(0.0, min(1.0, round(est_y, 4)))
            hx = float(ref_s.get("home_x", 0.5))
            hy = float(ref_s.get("home_y", 0.55))
            hr = float(ref_s.get("home_radius", 0.08))
            zone, offset, in_home = _classify_interpolated_zone(
                est_x, est_y, hx, hy, hr, orientation_deg=orient_deg
            )
            ev.context.hand_x = est_x
            ev.context.hand_y = est_y
            ev.context.hand_offset = offset
            ev.context.hand_zone = zone
            ev.context.in_home_position = in_home
            ev.context.hand_tremor = float(ref_s.get("tremor", 0.0))
            matched_count += 1

    return matched_count


def _mean(vals: list[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 2) if vals else None


def compute_handcam_analytics(
    events: list[dict[str, Any]],
    unit_mode: str = "deg",
    pad_roi: Optional[list[float]] = None,
    orientation_deg: int = 0,
    grid_w: int = 10,
    grid_h: int = 8,
) -> dict[str, Any]:
    """
    手元カメラ座標が付与されたイベント群から、
    1. ホーム内 vs ホーム外（5ゾーン）比較
    2. 仮想マウスパッド上の 2D ヒートマップ（命中率 / テンションJerk / 射撃時ブレ / 手首比率）
    3. 手首 vs 腕（Arm / Wrist）エイム比率分析（スタイル別比較 ＆ フリック距離帯別）
    を算出する。
    """
    hc_events = [
        e for e in events
        if (e.get("context") or {}).get("hand_zone") is not None
    ]
    if not hc_events:
        return {
            "ready": False,
            "event_count": 0,
            "zones": [],
            "grid": {"w": grid_w, "h": grid_h, "cells": [], "overall_hit_rate": None},
            "arm_vs_wrist": {"ready": False, "styles": [], "by_distance": []},
        }

    jerk_meta = next(m for m in METRIC_CATALOG if m["key"] == "jerk_rms")
    total_n = len(hc_events)

    # 1) ゾーン別グルーピング
    zone_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in hc_events:
        ctx = e.get("context") or {}
        z = str(ctx.get("hand_zone") or "home")
        zone_groups[z].append(e)
        if z != "home":
            zone_groups["off_home"].append(e)

    def _agg_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "count": 0,
                "share_pct": 0.0,
                "hit_rate_pct": None,
                "path_efficiency": None,
                "overshoot_pct": None,
                "micro_correction_ms": None,
                "on_shot_drift_px": None,
                "jerk_rms": None,
                "wrist_angle_deg": None,
                "wrist_ratio_pct": None,
            }
        hits = []
        for i in items:
            ev_acc = (i.get("context") or {}).get("event_accuracy")
            if ev_acc is not None:
                hits.append(float(ev_acc))
            elif i.get("hit") is not None:
                hits.append(1.0 if i["hit"] else 0.0)
        pes = [float(i["path_efficiency"]) for i in items if i.get("path_efficiency") is not None]
        oss = [float(i["overshoot_ratio"]) * 100.0 for i in items if i.get("overshoot_ratio") is not None]
        mcs = [float(i["micro_correction_ms"]) for i in items if i.get("micro_correction_ms") is not None]
        drs = [float(i["on_shot_drift_px"]) for i in items if i.get("on_shot_drift_px") is not None]
        jerks = [
            v for i in items
            for v, _ in [_extract_metric_value(i, jerk_meta, unit_mode=unit_mode)]
            if v is not None
        ]
        wrists = [
            float((i.get("context") or {}).get("wrist_angle_deg"))
            for i in items
            if (i.get("context") or {}).get("wrist_angle_deg") is not None
        ]
        w_ratios = [
            float((i.get("context") or {}).get("wrist_ratio_pct"))
            for i in items
            if (i.get("context") or {}).get("wrist_ratio_pct") is not None
        ]
        return {
            "count": len(items),
            "share_pct": round(len(items) / total_n * 100.0, 1),
            "hit_rate_pct": round(float(np.mean(hits)) * 100.0, 1) if hits else None,
            "path_efficiency": round(float(np.mean(pes)), 3) if pes else None,
            "overshoot_pct": _mean(oss),
            "micro_correction_ms": _mean(mcs),
            "on_shot_drift_px": _mean(drs),
            "jerk_rms": _mean(jerks),
            "wrist_angle_deg": _mean(wrists),
            "wrist_ratio_pct": _mean(w_ratios),
        }

    zones_out = [
        {"zone": zk, "label": ZONE_LABELS[zk], **_agg_metrics(zone_groups.get(zk, []))}
        for zk in ("home", "off_home", "left", "right", "forward", "back")
    ]

    # 2) 仮想マウスパッド 2D ヒートマップ（pad_roi 正規化 ＋ カメラ向き補正でプレイヤー視点へ回転）
    from aim_analyzer.logger.handcam import rotate_point_to_player_view

    rx0, ry0, rx1, ry1 = pad_roi if (pad_roi and len(pad_roi) == 4) else (0.0, 0.0, 1.0, 1.0)
    rw = max(0.05, rx1 - rx0)
    rh = max(0.05, ry1 - ry0)

    cell_buckets: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for e in hc_events:
        ctx = e.get("context") or {}
        hx, hy = ctx.get("hand_x"), ctx.get("hand_y")
        if hx is None or hy is None:
            continue
        px = max(0.0, min(1.0, (float(hx) - rx0) / rw))
        py = max(0.0, min(1.0, (float(hy) - ry0) / rh))
        vx, vy = rotate_point_to_player_view(px, py, orientation_deg)
        gx = max(0, min(grid_w - 1, int(vx * grid_w)))
        gy = max(0, min(grid_h - 1, int(vy * grid_h)))
        cell_buckets[(gx, gy)].append(e)

    all_hits = []
    for e in hc_events:
        ev_acc = (e.get("context") or {}).get("event_accuracy")
        if ev_acc is not None:
            all_hits.append(float(ev_acc))
        elif e.get("hit") is not None:
            all_hits.append(1.0 if e["hit"] else 0.0)
    overall_hit_rate = round(float(np.mean(all_hits)) * 100.0, 1) if all_hits else None

    raw_cells = []
    for (gx, gy), items in cell_buckets.items():
        agg = _agg_metrics(items)
        raw_cells.append(
            {
                "gx": gx,
                "gy": gy,
                "count": agg["count"],
                "jerk_mean": agg["jerk_rms"] or 0.0,
                "drift_mean": agg["on_shot_drift_px"] or 0.0,
                "hit_rate_pct": agg["hit_rate_pct"],
                "wrist_angle_deg": agg["wrist_angle_deg"],
                "wrist_ratio_pct": agg["wrist_ratio_pct"],
            }
        )

    max_jerk = max((c["jerk_mean"] for c in raw_cells), default=1.0) or 1.0
    max_drift = max((c["drift_mean"] for c in raw_cells), default=1.0) or 1.0
    cells_out = []
    for c in raw_cells:
        is_weak = bool(
            c["count"] >= 2
            and c["hit_rate_pct"] is not None
            and overall_hit_rate is not None
            and c["hit_rate_pct"] <= overall_hit_rate - 10.0
        )
        cells_out.append(
            {
                **c,
                "jerk_norm": round(min(1.0, c["jerk_mean"] / max_jerk), 3),
                "drift_norm": round(min(1.0, c["drift_mean"] / max_drift), 3),
                "is_weak_spot": is_weak,
            }
        )

    # 3) 手首 vs 腕（Arm / Wrist）エイム比率分析
    style_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_w_ratios: list[float] = []
    for e in hc_events:
        ctx = e.get("context") or {}
        st = ctx.get("aim_style")
        wr = ctx.get("wrist_ratio_pct")
        if wr is not None:
            all_w_ratios.append(float(wr))
        if st in STYLE_LABELS:
            style_groups[st].append(e)

    styles_out = [
        {"style": sk, "label": STYLE_LABELS[sk], **_agg_metrics(style_groups.get(sk, []))}
        for sk in ("wrist", "hybrid", "arm")
    ]

    # フリック距離帯（小 / 中 / 大）ごとの手首 vs 腕比率
    dist_buckets: dict[str, list[float]] = {"small": [], "mid": [], "large": []}
    for e in hc_events:
        wr = (e.get("context") or {}).get("wrist_ratio_pct")
        if wr is None:
            continue
        dist_deg = e.get("total_distance_deg")
        dist_px = float(e.get("total_distance_px") or 0.0)
        if dist_deg is not None:
            d = float(dist_deg)
            band = "small" if d < 6.0 else ("mid" if d < 16.0 else "large")
        else:
            band = "small" if dist_px < 120.0 else ("mid" if dist_px < 320.0 else "large")
        dist_buckets[band].append(float(wr))

    dist_labels = {"small": "小フリック", "mid": "中フリック", "large": "大フリック"}
    by_distance = []
    for bk in ("small", "mid", "large"):
        vals = dist_buckets[bk]
        w_pct = round(float(np.mean(vals)), 1) if vals else None
        by_distance.append(
            {
                "band": bk,
                "label": dist_labels[bk],
                "count": len(vals),
                "wrist_pct": w_pct,
                "arm_pct": round(100.0 - w_pct, 1) if w_pct is not None else None,
            }
        )

    arm_vs_wrist = {
        "ready": len(all_w_ratios) > 0,
        "avg_wrist_pct": round(float(np.mean(all_w_ratios)), 1) if all_w_ratios else None,
        "avg_arm_pct": round(100.0 - float(np.mean(all_w_ratios)), 1) if all_w_ratios else None,
        "styles": styles_out,
        "by_distance": by_distance,
    }

    return {
        "ready": True,
        "event_count": total_n,
        "zones": zones_out,
        "grid": {
            "w": grid_w,
            "h": grid_h,
            "overall_hit_rate": overall_hit_rate,
            "cells": cells_out,
        },
        "arm_vs_wrist": arm_vs_wrist,
    }
