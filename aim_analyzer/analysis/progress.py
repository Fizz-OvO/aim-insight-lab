"""伸び悩み検知: シナリオ別の日単位スコア推移から成長傾向を判定する。

- 1日を1サンプルとして扱い、同日の大量ランに判定を支配させない。
- 日ごとの log(score) 中央値に Theil–Sen 回帰をかけ、傾きの95%区間を出す。
- 「有意な上昇が見えない」ことを停滞の証明とは扱わない。区間の上限が
  意味のある成長率（既定 週+0.5%）を下回るときだけ「停滞疑い」とする。
- データが足りない場合は判定せず「データ不足」と明示する。
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Iterable, Optional

JST = timezone(timedelta(hours=9))

MIN_DAYS = 10
MIN_SPAN_DAYS = 21
MEANINGFUL_WEEKLY_GROWTH = 0.005  # 週+0.5%

_LABEL_ORDER = {
    "plateau_suspected": 0,
    "slowing": 1,
    "hold": 2,
    "growing": 3,
    "insufficient": 4,
}


def _theil_sen(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Theil–Sen 傾きと95%区間（Sen の順位法）を返す。"""
    n = len(xs)
    slopes: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx > 0:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0, 0.0, 0.0
    slopes.sort()
    slope = median(slopes)
    # Sen (1968): Kendall's S の分散から順位の幅を求める
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    c = 1.959964 * math.sqrt(var_s)
    m = len(slopes)
    lo_rank = max(0, int(math.floor((m - 1 - c) / 2.0)))
    hi_rank = min(m - 1, int(math.ceil((m - 1 + c) / 2.0)))
    return slope, slopes[lo_rank], slopes[hi_rank]


def _weekly_pct(slope_per_day: float) -> float:
    return (math.expm1(max(-1.0, min(1.0, slope_per_day * 7.0)))) * 100.0


def _assess_scenario(scenario: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_day: dict[Any, list[float]] = defaultdict(list)
    for r in runs:
        try:
            score = float(r["score"])
            ts_ms = int(r["started_at_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(score) or score <= 0:
            continue
        try:
            day = datetime.fromtimestamp(ts_ms / 1000.0, tz=JST).date()
        except (OverflowError, OSError, ValueError):
            continue
        by_day[day].append(score)

    all_days = sorted(by_day)
    # 直近84日で評価する（過去の成長に引っ張られて最近の停滞を見逃さないため）
    days = [d for d in all_days if all_days and (all_days[-1] - d).days <= 83]
    by_day = {d: by_day[d] for d in days}
    n_runs = sum(len(v) for v in by_day.values())
    base: dict[str, Any] = {
        "scenario": scenario,
        "run_count": n_runs,
        "day_count": len(days),
        "span_days": (days[-1] - days[0]).days if len(days) >= 2 else 0,
        "first_day": days[0].isoformat() if days else None,
        "last_day": days[-1].isoformat() if days else None,
        "recent_median_score": (
            round(median([median(by_day[d]) for d in days[-7:]]), 2) if days else None
        ),
        "slope_pct_per_week": None,
        "ci95_pct_per_week": None,
    }
    if len(days) < 4:
        base.update(
            status="insufficient",
            label="データ不足",
            explanation=f"判定には最低{MIN_DAYS}日分・{MIN_SPAN_DAYS}日以上の期間が必要です（現在{len(days)}日分）。",
        )
        return base

    x0 = days[0]
    xs = [float((d - x0).days) for d in days]
    ys = [median([math.log(s) for s in by_day[d]]) for d in days]
    slope, lo, hi = _theil_sen(xs, ys)
    base["slope_pct_per_week"] = round(_weekly_pct(slope), 2)
    base["ci95_pct_per_week"] = [round(_weekly_pct(lo), 2), round(_weekly_pct(hi), 2)]

    if len(days) < MIN_DAYS or base["span_days"] < MIN_SPAN_DAYS:
        base.update(
            status="insufficient",
            label="データ不足",
            explanation=(
                f"傾向の参考値のみ表示しています。判定には{MIN_DAYS}日分・"
                f"{MIN_SPAN_DAYS}日以上の期間が必要です（現在{len(days)}日分・{base['span_days']}日間）。"
            ),
        )
        return base

    meaningful = math.log1p(MEANINGFUL_WEEKLY_GROWTH) / 7.0
    # 前半／後半の傾き（鈍化の検出用）
    mid_x = xs[-1] / 2.0
    early_idx = [i for i, x in enumerate(xs) if x <= mid_x]
    late_idx = [i for i, x in enumerate(xs) if x > mid_x]
    early_slope, _, _ = (
        _theil_sen([xs[i] for i in early_idx], [ys[i] for i in early_idx])
        if len(early_idx) >= 3 else (slope, slope, slope)
    )
    late_slope, late_lo, late_hi = (
        _theil_sen([xs[i] for i in late_idx], [ys[i] for i in late_idx])
        if len(late_idx) >= 3 else (slope, lo, hi)
    )
    base["early_slope_pct_per_week"] = round(_weekly_pct(early_slope), 2)
    base["late_slope_pct_per_week"] = round(_weekly_pct(late_slope), 2)

    if hi < meaningful:
        status, label = "plateau_suspected", "停滞疑い"
        if hi < 0:
            explanation = "傾きの95%区間がマイナス側にあります。低下傾向の疑いです。原因はスコアだけでは特定できません。"
        else:
            explanation = (
                f"傾きの95%区間の上限が週+{MEANINGFUL_WEEKLY_GROWTH * 100:.1f}%未満です。"
                "意味のある成長が見えない状態ですが、停滞の証明ではありません。"
            )
    elif (
        early_slope > meaningful
        and late_slope < early_slope - meaningful
        and late_hi < meaningful
    ):
        status, label = "slowing", "鈍化"
        explanation = (
            f"前半（週{_weekly_pct(early_slope):+.2f}%）より後半"
            f"（週{_weekly_pct(late_slope):+.2f}%）の傾きが弱く、後半は意味のある成長が見えません。"
        )
    elif lo > 0:
        status, label = "growing", "成長中"
        explanation = "傾きの95%区間が0より上です。日単位中央値で成長が確認できます。"
    else:
        status, label = "hold", "判定保留"
        explanation = "ばらつきに対して期間が足りず、成長とも停滞とも言えません。データを増やして再評価してください。"

    base.update(status=status, label=label, explanation=explanation)
    return base


def compute_progress(runs: Iterable[dict[str, Any]], limit: int = 30) -> dict[str, Any]:
    """ラン一覧からシナリオ別の伸び悩み判定を返す（純粋関数）。"""
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        scenario = str(r.get("scenario") or "").strip()
        if scenario:
            by_scenario[scenario].append(r)

    rows = [_assess_scenario(name, rs) for name, rs in by_scenario.items()]
    rows.sort(
        key=lambda r: (
            _LABEL_ORDER.get(r["status"], 9),
            -int(r["day_count"]),
            str(r["scenario"]),
        )
    )
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    return {
        "rows": rows[:limit],
        "scenario_count": len(rows),
        "counts": dict(counts),
        "criteria": {
            "min_days": MIN_DAYS,
            "min_span_days": MIN_SPAN_DAYS,
            "meaningful_weekly_growth_pct": MEANINGFUL_WEEKLY_GROWTH * 100.0,
        },
        "note": (
            "直近84日の日単位中央値のTheil–Sen傾きによる判定です（絞り込み条件によらず全シナリオ対象）。"
            "「停滞疑い」は停滞の証明ではなく、多数のシナリオを同時に見ると誤判定が混ざります。"
        ),
    }
