"""Phase 3 高度分析エンジン：ラン内3分割・30分自動セッション区切り・カテゴリ横断推移・KovaaK's vs VALORANT比較"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

import numpy as np

from aim_analyzer.analysis.factor_finder import METRIC_CATALOG, _extract_metric_value
from aim_analyzer.analysis.insights import CATEGORY_LABELS, classify_aim_category


def _mean(vals: list[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 2) if vals else None


def compute_in_run_segments(
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
    target_run_id: Optional[str] = None,
    unit_mode: str = "deg",
) -> dict[str, Any]:
    """
    1ラン（またはフィルタ対象全ラン）を 序盤(0-20s) / 中盤(20-40s) / 終盤(40-60s) に3分割し、
    各区間のイベントペース・直線率・オーバーシュート率・微調整時間・Jerk(deg) を比較算出する。
    """
    if not runs or not events:
        return {"ready": False, "segments": []}

    run_map = {r["run_id"]: r for r in runs}
    target_evs = (
        [e for e in events if e.get("run_id") == target_run_id]
        if target_run_id
        else events
    )
    if not target_evs:
        return {"ready": False, "segments": []}

    buckets: dict[str, list[dict[str, Any]]] = {
        "early": [],   # 0-20s
        "mid": [],     # 20-40s
        "late": [],    # 40-60s+
    }
    for e in target_evs:
        r = run_map.get(e.get("run_id", ""))
        if not r:
            continue
        rel_sec = (int(e["timestamp_ms"]) - int(r["started_at_ms"])) / 1000.0
        dur = max(1.0, float(r.get("duration_sec") or 60.0))
        # 60秒標準は 0-20 / 20-40 / 40-60s、それ以外のラン長は 1/3 ずつ比率分割
        t1 = 20.0 if 50.0 <= dur <= 70.0 else dur / 3.0
        t2 = 40.0 if 50.0 <= dur <= 70.0 else (dur * 2.0) / 3.0
        if rel_sec < t1:
            buckets["early"].append(e)
        elif rel_sec < t2:
            buckets["mid"].append(e)
        else:
            buckets["late"].append(e)

    jerk_meta = next(m for m in METRIC_CATALOG if m["key"] == "jerk_rms")
    labels_jp = {"early": "序盤 (0-20s)", "mid": "中盤 (20-40s)", "late": "終盤 (40-60s)"}
    out = []
    for k in ("early", "mid", "late"):
        items = buckets[k]
        jerks = [
            v for i in items
            for v, _ in [_extract_metric_value(i, jerk_meta, unit_mode=unit_mode)]
            if v is not None
        ]
        pes = [float(i["path_efficiency"]) for i in items if i.get("path_efficiency") is not None]
        oss = [float(i["overshoot_ratio"]) * 100.0 for i in items if i.get("overshoot_ratio") is not None]
        mcs = [float(i["micro_correction_ms"]) for i in items if i.get("micro_correction_ms") is not None]
        out.append(
            {
                "key": k,
                "label": labels_jp[k],
                "event_count": len(items),
                "path_efficiency": round(float(np.mean(pes)), 3) if pes else None,
                "overshoot_pct": _mean(oss),
                "micro_correction_ms": _mean(mcs),
                "jerk_rms": _mean(jerks),
            }
        )

    return {
        "ready": any(s["event_count"] > 0 for s in out),
        "scope": target_run_id or "all",
        "segments": out,
    }


def compute_auto_session_curve(
    runs: list[dict[str, Any]],
    gap_minutes: float = 30.0,
    bucket_minutes: float = 10.0,
) -> dict[str, Any]:
    """
    ラン間の間隔が gap_minutes（既定30分）以上空いた箇所で自動的にセッションを区切り、
    セッション開始からの経過時間（10分刻み）ごとの相対スコア（シナリオ平均比%）を算出する。
    """
    if len(runs) < 3:
        return {"ready": False, "session_count": 0, "buckets": []}

    ordered = sorted(runs, key=lambda r: int(r.get("started_at_ms") or 0))
    # シナリオ別平均スコア
    sc_scores: dict[str, list[float]] = defaultdict(list)
    for r in ordered:
        sc_scores[r["scenario"]].append(float(r["score"]))
    sc_avg = {sc: float(np.mean(vs)) for sc, vs in sc_scores.items() if len(vs) >= 2}

    # 30分ギャップでセッション自動分割
    gap_ms = int(gap_minutes * 60 * 1000)
    auto_sessions: list[list[dict[str, Any]]] = []
    cur_sess: list[dict[str, Any]] = []
    for r in ordered:
        if not cur_sess:
            cur_sess = [r]
        else:
            prev_ts = int(cur_sess[-1]["started_at_ms"])
            if int(r["started_at_ms"]) - prev_ts >= gap_ms:
                auto_sessions.append(cur_sess)
                cur_sess = [r]
            else:
                cur_sess.append(r)
    if cur_sess:
        auto_sessions.append(cur_sess)

    # 経過時間バケットごとにシナリオ平均比(%)を集計
    b_map: dict[int, list[float]] = defaultdict(list)
    b_counts: dict[int, int] = defaultdict(int)
    for sess in auto_sessions:
        s_start = int(sess[0]["started_at_ms"])
        for r in sess:
            el_min = max(0.0, (int(r["started_at_ms"]) - s_start) / 60000.0)
            b_idx = min(6, int(el_min // bucket_minutes))  # 最大60分+バケット
            b_counts[b_idx] += 1
            base = sc_avg.get(r["scenario"])
            if base and base > 1e-6:
                b_map[b_idx].append((float(r["score"]) - base) / base * 100.0)

    buckets_out = []
    for b_idx in sorted(b_counts.keys()):
        label = (
            f"{int(b_idx * bucket_minutes)}分+"
            if b_idx == 6
            else f"{int(b_idx * bucket_minutes)}-{int((b_idx + 1) * bucket_minutes)}分"
        )
        vals = b_map.get(b_idx, [])
        buckets_out.append(
            {
                "bucket_index": b_idx,
                "label": label,
                "run_count": b_counts[b_idx],
                "rel_score_pct": round(float(np.mean(vals)), 2) if vals else None,
            }
        )

    return {
        "ready": len(buckets_out) >= 2,
        "gap_minutes": gap_minutes,
        "session_count": len(auto_sessions),
        "buckets": buckets_out,
    }


def compute_category_skill_profile(
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
    granularity: str = "weekly",
    unit_mode: str = "deg",
) -> dict[str, Any]:
    """
    [Track] / [Switch] / [Click] カテゴリ単位で、週次（または月次）の
    ラン数・平均命中率・Raw Input 指標（直線率・Jerk・オーバー率）推移を集計する。
    """
    if not runs:
        return {"ready": False, "granularity": granularity, "periods": [], "categories": {}}

    def _period_key(ts_ms: int) -> str:
        dt = datetime.fromtimestamp(ts_ms / 1000.0)
        if granularity == "monthly":
            return dt.strftime("%Y-%m")
        iso = dt.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"

    run_by_cat_period: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    ev_by_cat_period: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    all_periods: set[str] = set()

    for r in runs:
        cat = classify_aim_category(r["scenario"], run=r)
        pk = _period_key(int(r["started_at_ms"]))
        all_periods.add(pk)
        run_by_cat_period[cat][pk].append(r)

    for e in events:
        cat = classify_aim_category(e["scenario"])
        pk = _period_key(int(e["timestamp_ms"]))
        all_periods.add(pk)
        ev_by_cat_period[cat][pk].append(e)

    periods = sorted(all_periods)[-12:]
    jerk_meta = next(m for m in METRIC_CATALOG if m["key"] == "jerk_rms")
    categories_out: dict[str, Any] = {}

    for cat in ("tracking", "switching", "clicking"):
        rows = []
        for pk in periods:
            r_items = run_by_cat_period[cat].get(pk, [])
            e_items = ev_by_cat_period[cat].get(pk, [])
            accs = [float(r["accuracy"]) * 100.0 for r in r_items if r.get("accuracy") is not None]
            pes = [float(e["path_efficiency"]) for e in e_items if e.get("path_efficiency") is not None]
            jerks = [
                v for e in e_items
                for v, _ in [_extract_metric_value(e, jerk_meta, unit_mode=unit_mode)]
                if v is not None
            ]
            rows.append(
                {
                    "period": pk,
                    "run_count": len(r_items),
                    "event_count": len(e_items),
                    "avg_accuracy": _mean(accs),
                    "avg_path_efficiency": round(float(np.mean(pes)), 3) if pes else None,
                    "avg_jerk_rms": _mean(jerks),
                }
            )
        categories_out[cat] = {
            "label": CATEGORY_LABELS[cat],
            "series": rows,
        }

    return {
        "ready": len(periods) > 0,
        "granularity": granularity,
        "periods": periods,
        "categories": categories_out,
    }


def compute_trainer_vs_valorant_gap(
    all_events: list[dict[str, Any]],
    unit_mode: str = "deg",
) -> dict[str, Any]:
    """
    KovaaK's（aim_trainer）と VALORANT（valorant_match）の操作品質を主要指標で横並び比較する。
    """
    trainer_evs = [e for e in all_events if e.get("source") == "aim_trainer"]
    val_evs = [e for e in all_events if e.get("source") == "valorant_match"]

    compare_keys = [
        "path_efficiency",
        "peak_velocity",
        "jerk_rms",
        "micro_correction_ms",
        "on_shot_drift_px",
        "on_shot_drift_dynamic",
    ]
    catalog_map = {m["key"]: m for m in METRIC_CATALOG}
    rows = []
    for k in compare_keys:
        meta = catalog_map[k]
        t_vals = [
            v for e in trainer_evs
            for v, _ in [_extract_metric_value(e, meta, unit_mode=unit_mode)]
            if v is not None
        ]
        v_vals = [
            v for e in val_evs
            for v, _ in [_extract_metric_value(e, meta, unit_mode=unit_mode)]
            if v is not None
        ]
        unit = str(meta.get("deg_unit", meta["unit"])) if (unit_mode == "deg" and meta.get("deg_key")) else str(meta["unit"])
        t_m = _mean(t_vals)
        v_m = _mean(v_vals)
        rows.append(
            {
                "key": k,
                "label": meta["label"],
                "unit": unit,
                "trainer_mean": t_m,
                "valorant_mean": v_m,
                "diff": round(v_m - t_m, 2) if (t_m is not None and v_m is not None) else None,
            }
        )

    return {
        "ready": len(trainer_evs) > 0 and len(val_evs) > 0,
        "trainer_count": len(trainer_evs),
        "valorant_count": len(val_evs),
        "rows": rows,
    }


def compute_daily_heatmap(
    runs: list[dict[str, Any]],
    days: int = 84,
) -> dict[str, Any]:
    """
    直近 days 日間（既定84日＝12週間）の日別練習ヒートマップ用データを生成する。
    各日のラン数・シナリオ平均比スコア(%)・ヒートマップ濃度レベル(0〜4)を返す。
    """
    from datetime import timedelta

    if not runs:
        return {"ready": False, "days": []}

    # シナリオ別全体平均
    sc_scores: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        sc_scores[r["scenario"]].append(float(r["score"]))
    sc_avg = {sc: float(np.mean(vs)) for sc, vs in sc_scores.items() if len(vs) >= 2}

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    max_ts = max(int(r["started_at_ms"]) for r in runs)
    end_date = max(datetime.now().date(), datetime.fromtimestamp(max_ts / 1000.0).date())

    for r in runs:
        d_str = datetime.fromtimestamp(int(r["started_at_ms"]) / 1000.0).strftime("%Y-%m-%d")
        by_day[d_str].append(r)

    max_daily_runs = max((len(v) for v in by_day.values()), default=1)
    days_out = []
    start_date = end_date - timedelta(days=days - 1)
    for i in range(days):
        cur_d = start_date + timedelta(days=i)
        d_str = cur_d.strftime("%Y-%m-%d")
        items = by_day.get(d_str, [])
        cnt = len(items)
        rels = []
        for r in items:
            base = sc_avg.get(r["scenario"])
            if base and base > 1e-6:
                rels.append((float(r["score"]) - base) / base * 100.0)
        rel_pct = round(float(np.mean(rels)), 1) if rels else None

        if cnt == 0:
            level = 0
        elif cnt <= max(2, max_daily_runs * 0.25):
            level = 1
        elif cnt <= max(5, max_daily_runs * 0.5):
            level = 2
        elif cnt <= max(10, max_daily_runs * 0.75):
            level = 3
        else:
            level = 4

        days_out.append(
            {
                "date": d_str,
                "weekday": cur_d.weekday(),  # 0=Mon .. 6=Sun
                "run_count": cnt,
                "rel_score_pct": rel_pct,
                "level": level,
            }
        )

    active_days = sum(1 for d in days_out if d["run_count"] > 0)
    return {
        "ready": True,
        "active_days": active_days,
        "total_days": days,
        "days": days_out,
    }
