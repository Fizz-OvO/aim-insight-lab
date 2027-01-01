"""マウスパッド使用域マップ: handcam射撃位置から使用域・偏り・端張り付きを定量化する。

- 入力は射撃時刻の手位置（イベント）であり、滞在時間ではない。その旨を note に明示する。
- 座標は pad_roi で正規化し、カメラ向き補正でプレイヤー視点（左が左、上が奥）に揃える。
- パッド実寸（cm）が設定されている場合のみ cm 換算する。未設定なら割合のみ。
- 感度との関係は「180度振り向きに必要な横移動量」に対する目安であり、断定しない。
  リフト前提の操作では使用域が狭くても問題とは限らない。
- サンプルが少ない場合は判定せず「データ不足」と明示する。
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Iterable, Optional

JST = timezone(timedelta(hours=9))

MIN_EVENTS = 30
EDGE_BAND = 0.10  # 外周10%を「端」とみなす
GRID_W = 10
GRID_H = 8


def _finite(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _points(
    events: Iterable[dict[str, Any]],
    pad_roi: Optional[list[float]],
    orientation_deg: int,
) -> tuple[list[tuple[float, float, Optional[int]]], int]:
    """イベントからプレイヤー視点の正規化座標 (x, y, timestamp_ms) を抽出する。"""
    from aim_analyzer.logger.handcam import rotate_point_to_player_view

    if int(orientation_deg) % 90 != 0:
        orientation_deg = 0

    if pad_roi and len(pad_roi) == 4 and all(_finite(v) is not None for v in pad_roi):
        rx0, ry0, rx1, ry1 = (float(v) for v in pad_roi)
    else:
        rx0, ry0, rx1, ry1 = 0.0, 0.0, 1.0, 1.0
    rw = max(0.05, rx1 - rx0)
    rh = max(0.05, ry1 - ry0)

    pts: list[tuple[float, float, Optional[int]]] = []
    out_of_roi = [0]  # ROI外でクランプされた件数（呼び出し側が参照）
    for e in events:
        ctx = e.get("context") or {}
        hx = _finite(ctx.get("hand_x"))
        hy = _finite(ctx.get("hand_y"))
        if hx is None or hy is None:
            continue
        raw_px = (hx - rx0) / rw
        raw_py = (hy - ry0) / rh
        if raw_px < 0.0 or raw_px > 1.0 or raw_py < 0.0 or raw_py > 1.0:
            out_of_roi[0] += 1
        px = max(0.0, min(1.0, raw_px))
        py = max(0.0, min(1.0, raw_py))
        vx, vy = rotate_point_to_player_view(px, py, orientation_deg)
        ts = e.get("timestamp_ms")
        try:
            ts_i: Optional[int] = (
                int(ts) if ts is not None and not isinstance(ts, bool) else None
            )
        except (TypeError, ValueError):
            ts_i = None
        pts.append((max(0.0, min(1.0, vx)), max(0.0, min(1.0, vy)), ts_i))
    return pts, out_of_roi[0]


def _summarize(
    pts: list[tuple[float, float, Optional[int]]],
    pad_width_cm: Optional[float],
    pad_height_cm: Optional[float],
) -> dict[str, Any]:
    n = len(pts)
    if n == 0:
        raise ValueError("_summarize requires at least one point")
    xs = sorted(p[0] for p in pts)
    ys = sorted(p[1] for p in pts)
    x_lo, x_hi = _percentile(xs, 0.05), _percentile(xs, 0.95)
    y_lo, y_hi = _percentile(ys, 0.05), _percentile(ys, 0.95)
    eff_w = x_hi - x_lo
    eff_h = y_hi - y_lo
    cx = median(xs)
    cy = median(ys)

    def share(pred) -> float:
        return round(sum(1 for p in pts if pred(p)) / n * 100.0, 1) if n else 0.0

    cells: dict[tuple[int, int], int] = defaultdict(int)
    for x, y, _ in pts:
        gx = max(0, min(GRID_W - 1, int(x * GRID_W)))
        gy = max(0, min(GRID_H - 1, int(y * GRID_H)))
        cells[(gx, gy)] += 1

    out: dict[str, Any] = {
        "event_count": n,
        "median_pos": {"x": round(cx, 3), "y": round(cy, 3)},
        # 中央値の中心からのずれ（パッド幅比%）。+x=右寄り、+y=手前寄り
        "bias_pct": {
            "x": round((cx - 0.5) * 100.0, 1),
            "y": round((cy - 0.5) * 100.0, 1),
        },
        "effective_range": {
            "x_lo": round(x_lo, 3),
            "x_hi": round(x_hi, 3),
            "y_lo": round(y_lo, 3),
            "y_hi": round(y_hi, 3),
            "width_pct": round(eff_w * 100.0, 1),
            "height_pct": round(eff_h * 100.0, 1),
            "width_cm": round(eff_w * pad_width_cm, 1) if pad_width_cm else None,
            "height_cm": round(eff_h * pad_height_cm, 1) if pad_height_cm else None,
        },
        "thirds_share_pct": {
            "left": share(lambda p: p[0] < 1.0 / 3.0),
            "center_x": share(lambda p: 1.0 / 3.0 <= p[0] < 2.0 / 3.0),
            "right": share(lambda p: p[0] >= 2.0 / 3.0),
            "far": share(lambda p: p[1] < 1.0 / 3.0),
            "center_y": share(lambda p: 1.0 / 3.0 <= p[1] < 2.0 / 3.0),
            "near": share(lambda p: p[1] >= 2.0 / 3.0),
        },
        "edge_share_pct": {
            "any": share(
                lambda p: p[0] < EDGE_BAND or p[0] > 1.0 - EDGE_BAND
                or p[1] < EDGE_BAND or p[1] > 1.0 - EDGE_BAND
            ),
            "left": share(lambda p: p[0] < EDGE_BAND),
            "right": share(lambda p: p[0] > 1.0 - EDGE_BAND),
            "far": share(lambda p: p[1] < EDGE_BAND),
            "near": share(lambda p: p[1] > 1.0 - EDGE_BAND),
        },
        # カバー率はサンプル数に依存する（上限 min(n,80)/80）。比較は同程度のn同士で。
        "coverage_pct": round(len(cells) / (GRID_W * GRID_H) * 100.0, 1),
        "_eff_width_frac": eff_w,
        "grid": {
            "w": GRID_W,
            "h": GRID_H,
            "cells": [
                {
                    "gx": gx,
                    "gy": gy,
                    "count": c,
                    "share_pct": round(c / n * 100.0, 1) if n else 0.0,
                }
                for (gx, gy), c in sorted(cells.items())
            ],
        },
    }
    return out


def compute_pad_usage(
    events: Iterable[dict[str, Any]],
    pad_roi: Optional[list[float]] = None,
    orientation_deg: int = 0,
    pad_width_cm: Optional[float] = None,
    pad_height_cm: Optional[float] = None,
    cm_per_360: Optional[float] = None,
) -> dict[str, Any]:
    """マウスパッド使用域の集計を返す（純粋関数）。"""
    pw = _finite(pad_width_cm)
    ph = _finite(pad_height_cm)
    pw = pw if pw and pw > 0 else None
    ph = ph if ph and ph > 0 else None
    cm360 = _finite(cm_per_360)
    cm360 = cm360 if cm360 and cm360 > 0 else None

    pts, out_of_roi_count = _points(events, pad_roi, orientation_deg)
    n = len(pts)
    base: dict[str, Any] = {
        "ready": n >= MIN_EVENTS,
        "event_count": n,
        "criteria": {"min_events": MIN_EVENTS, "edge_band_pct": EDGE_BAND * 100.0},
        "pad_size_cm": {"width": pw, "height": ph},
        "note": (
            "射撃時刻の手位置ベース（滞在時間ではない。手首支点操作では"
            "マウス実移動量より小さく出ることがある）。"
            "実効幅・高さは縦横それぞれの5–95パーセンタイル（矩形包含率は90%未満になり得る）。"
            "偏りは中央値の中心からのずれ（パッド幅比、最大±50%）。"
            "感度との比較は目安で、リフト前提なら使用域が狭くても問題とは限らない。"
        ),
    }
    if n < MIN_EVENTS:
        base["status"] = "insufficient"
        base["explanation"] = f"判定には{MIN_EVENTS}イベント以上必要（現在{n}件）"
        return base

    summary = _summarize(pts, pw, ph)
    eff_width_frac = summary.pop("_eff_width_frac")
    summary["out_of_roi_count"] = out_of_roi_count
    summary["out_of_roi_pct"] = round(out_of_roi_count / n * 100.0, 1) if n else 0.0
    base.update(summary)
    base["status"] = "ok"

    # 感度との関係（目安）: 180度振り向きに必要な横移動量 = cm/360 の半分
    guide: dict[str, Any] = {"cm_per_360": cm360}
    if cm360:
        need_180 = cm360 / 2.0
        guide["need_180_cm"] = round(need_180, 1)
        if pw:
            eff_w_cm_raw = eff_width_frac * pw
            guide["effective_width_cm"] = round(eff_w_cm_raw, 1)
            guide["effective_vs_need_pct"] = round(eff_w_cm_raw / need_180 * 100.0, 1)
        if pw:
            guide["pad_width_cm"] = pw
            guide["pad_vs_need_pct"] = round(pw / need_180 * 100.0, 1)
        if not pw:
            guide["explanation"] = "パッド実寸（横cm）が未設定のためcm比較はできない"
    else:
        guide["explanation"] = "cm/360が未設定のため感度比較はできない"
    base["sensitivity_guide"] = guide

    # セッション（日）間比較: 直近日 vs その前の日（どちらもMIN_EVENTS以上）
    by_day: dict[Any, list[tuple[float, float, Optional[int]]]] = defaultdict(list)
    for p in pts:
        if p[2] is None:
            continue
        try:
            day = datetime.fromtimestamp(p[2] / 1000.0, tz=JST).date()
        except (OverflowError, OSError, ValueError):
            continue
        by_day[day].append(p)
    days = sorted(d for d, v in by_day.items() if len(v) >= MIN_EVENTS)
    if len(days) >= 2:
        prev_day, last_day = days[-2], days[-1]
        prev = _summarize(by_day[prev_day], pw, ph)
        last = _summarize(by_day[last_day], pw, ph)
        base["day_comparison"] = {
            "prev_day": prev_day.isoformat(),
            "last_day": last_day.isoformat(),
            "gap_days": (last_day - prev_day).days,
            "prev_event_count": prev["event_count"],
            "last_event_count": last["event_count"],
            "median_x_delta_pct": round(
                (last["median_pos"]["x"] - prev["median_pos"]["x"]) * 100.0, 1
            ),
            "median_y_delta_pct": round(
                (last["median_pos"]["y"] - prev["median_pos"]["y"]) * 100.0, 1
            ),
            "effective_width_pct_delta": round(
                last["effective_range"]["width_pct"]
                - prev["effective_range"]["width_pct"],
                1,
            ),
            "edge_any_share_delta_pct": round(
                last["edge_share_pct"]["any"] - prev["edge_share_pct"]["any"], 1
            ),
        }
    else:
        base["day_comparison"] = None

    return base
