"""Phase 2 分析エンジン：好調要因自動特定（Cohen's d）＆ 崩れ始め検知（先行指標）＆ 8方向バイアス"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy import stats

from aim_analyzer.analysis.metrics import SECTORS_8

# 分析対象の9指標定義（キー、deg正規化キー、日本語ラベル、単位、deg単位、高い方が良いか）
METRIC_CATALOG: list[dict[str, Any]] = [
    {"key": "path_efficiency", "label": "直線率", "unit": "", "higher_is_better": True},
    {"key": "overshoot_ratio", "label": "オーバーシュート率", "unit": "%", "higher_is_better": False, "scale": 100.0},
    {"key": "undershoot_ratio", "label": "アンダーシュート率", "unit": "%", "higher_is_better": False, "scale": 100.0},
    {"key": "micro_correction_ms", "label": "微調整時間", "unit": "ms", "higher_is_better": False},
    {"key": "reversal_count", "label": "微調整往復回数", "unit": "回", "higher_is_better": False},
    {"key": "jerk_rms", "deg_key": "jerk_rms_deg", "label": "躍度 (Jerk RMS)", "unit": "", "deg_unit": "deg/s³", "higher_is_better": False},
    {"key": "on_shot_drift_px", "label": "射撃時ブレ (静的)", "unit": "px", "higher_is_better": False},
    {"key": "on_shot_drift_dynamic", "label": "射撃時ブレ (動的)", "unit": "deg/s", "higher_is_better": False},
    {"key": "confirm_time_ms", "label": "確認猶予", "unit": "ms", "higher_is_better": None},
    {"key": "reversal_latency_ms", "label": "切り返し遅延", "unit": "ms", "higher_is_better": False},
    {"key": "tracking_velocity_sd", "label": "速度安定度 (SD)", "unit": "px/s", "higher_is_better": False},
    {"key": "peak_velocity", "deg_key": "peak_velocity_deg", "label": "初動ピーク速度", "unit": "px/s", "deg_unit": "deg/s", "higher_is_better": None},
]


def _extract_metric_value(event: dict[str, Any], meta: dict[str, Any], unit_mode: str = "deg") -> tuple[float | None, str]:
    """unit_mode に応じて物理単位(deg)またはカウント単位(px)の値を安全に取り出す。"""
    scale = float(meta.get("scale", 1.0))
    if unit_mode == "deg" and meta.get("deg_key"):
        deg_v = event.get(meta["deg_key"])
        if deg_v is not None:
            return float(deg_v) * scale, str(meta.get("deg_unit", meta["unit"]))
    raw_v = event.get(meta["key"])
    if raw_v is None:
        return None, str(meta["unit"])
    return float(raw_v) * scale, str(meta["unit"])


def _safe_mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def compute_summary_metrics(
    events: list[dict[str, Any]],
    unit_mode: str = "deg",
) -> dict[str, Any]:
    """フィルタ対象イベント群の9指標サマリー平均を算出する。"""
    if not events:
        return {
            "event_count": 0,
            "hit_rate": None,
            "avg_score": None,
            "avg_ttk_ms": None,
            "unit_mode": unit_mode,
            "metrics": {},
        }

    summary: dict[str, Any] = {}
    for m in METRIC_CATALOG:
        key = m["key"]
        vals: list[float] = []
        used_unit = str(m["unit"])
        for e in events:
            v, u = _extract_metric_value(e, m, unit_mode=unit_mode)
            if v is not None:
                vals.append(v)
                used_unit = u
        summary[key] = {
            "label": m["label"],
            "unit": used_unit,
            "mean": round(float(np.mean(vals)), 2) if vals else None,
            "sd": round(float(np.std(vals)), 2) if vals else None,
            "n": len(vals),
        }

    hits = [1.0 if e["hit"] else 0.0 for e in events if e.get("hit") is not None]
    scores = [float(e["run_score"]) for e in events if e.get("run_score") is not None]
    ttks = [float(e["ttk_ms"]) for e in events if e.get("ttk_ms") is not None]

    return {
        "event_count": len(events),
        "hit_rate": round(float(np.mean(hits)) * 100.0, 1) if hits else None,
        "avg_score": round(float(np.mean(scores)), 2) if scores else None,
        "avg_ttk_ms": round(float(np.mean(ttks)), 1) if ttks else None,
        "unit_mode": unit_mode,
        "metrics": summary,
    }


SECTORS_16 = [
    "E", "ENE", "NE", "NNE",
    "N", "NNW", "NW", "WNW",
    "W", "WSW", "SW", "SSW",
    "S", "SSE", "SE", "ESE",
]


def _make_direction_labels(num_bins: int) -> list[str]:
    if num_bins == 8:
        return list(SECTORS_8)
    if num_bins == 16:
        return list(SECTORS_16)
    step = 360.0 / num_bins
    cardinal = {0: "右", 90: "上", 180: "左", 270: "下"}
    labels: list[str] = []
    for i in range(num_bins):
        deg = int(round(i * step)) % 360
        c = cardinal.get(deg)
        labels.append(f"{deg}°({c})" if c else f"{deg}°")
    return labels


def compute_8dir_bias(
    events: list[dict[str, Any]],
    num_bins: int = 8,
    min_samples: int = 5,
) -> dict[str, Any]:
    """
    指定分割数（8 / 16 方向）ごとにオーバーシュート率・到達時間・直線率・命中率を集計する。
    min_samples 未満の方向には insufficient=True を付与して視覚的に区別できるようにする。
    """
    bins = 16 if num_bins == 16 else 8
    labels = _make_direction_labels(bins)
    step = 360.0 / bins
    buckets: dict[str, list[dict[str, Any]]] = {lb: [] for lb in labels}

    for e in events:
        deg = e.get("direction_deg")
        if deg is not None:
            norm = (float(deg) + 360.0) % 360.0
            idx = int(((norm + step / 2.0) % 360.0) // step) % bins
            buckets[labels[idx]].append(e)
        elif bins == 8:
            sec = e.get("direction_sector")
            if sec in buckets:
                buckets[sec].append(e)

    sectors_out = []
    worst_overshoot_sec = None
    worst_overshoot_val = -1.0
    has_good_bad_split = False

    for sec in labels:
        items = buckets[sec]
        insufficient = len(items) < min_samples
        if not items:
            sectors_out.append(
                {
                    "sector": sec,
                    "count": 0,
                    "insufficient": True,
                    "overshoot_rate_pct": 0.0,
                    "good_overshoot_pct": None,
                    "bad_overshoot_pct": None,
                    "avg_duration_ms": 0.0,
                    "avg_path_efficiency": 0.0,
                    "avg_micro_ms": 0.0,
                    "hit_rate_pct": None,
                }
            )
            continue

        os_rate = float(np.mean([float(i.get("overshoot_ratio") or 0.0) for i in items])) * 100.0
        dur = float(np.mean([float(i.get("total_duration_ms") or 0.0) for i in items]))
        pe = float(np.mean([float(i.get("path_efficiency") or 0.0) for i in items]))
        micro = float(np.mean([float(i.get("micro_correction_ms") or 0.0) for i in items]))
        hits = [1.0 if i["hit"] else 0.0 for i in items if i.get("hit") is not None]

        # 好調群(上位20%) vs 不調群(下位20%) の方向別オーバーシュート率
        g_items = [
            i for i in items
            if i.get("run_score_percentile") is not None and float(i["run_score_percentile"]) >= 0.80
        ]
        b_items = [
            i for i in items
            if i.get("run_score_percentile") is not None and float(i["run_score_percentile"]) <= 0.20
        ]
        g_os = (
            round(float(np.mean([float(i.get("overshoot_ratio") or 0.0) for i in g_items])) * 100.0, 1)
            if g_items
            else None
        )
        b_os = (
            round(float(np.mean([float(i.get("overshoot_ratio") or 0.0) for i in b_items])) * 100.0, 1)
            if b_items
            else None
        )
        if g_os is not None and b_os is not None:
            has_good_bad_split = True

        if (not insufficient) and os_rate > worst_overshoot_val:
            worst_overshoot_val = os_rate
            worst_overshoot_sec = sec

        sectors_out.append(
            {
                "sector": sec,
                "count": len(items),
                "insufficient": insufficient,
                "overshoot_rate_pct": round(os_rate, 1),
                "good_overshoot_pct": g_os,
                "bad_overshoot_pct": b_os,
                "avg_duration_ms": round(dur, 1),
                "avg_path_efficiency": round(pe, 3),
                "avg_micro_ms": round(micro, 1),
                "hit_rate_pct": round(float(np.mean(hits)) * 100.0, 1) if hits else None,
            }
        )

    insight = (
        f"最大オーバーシュート方向: {worst_overshoot_sec}（平均 {worst_overshoot_val:.1f}% / 閾値 n>={min_samples}）"
        if worst_overshoot_sec
        else f"n>={min_samples} を満たす方向データが不足しています。"
    )
    return {
        "num_bins": bins,
        "min_samples": min_samples,
        "has_good_bad_split": has_good_bad_split,
        "sectors": sectors_out,
        "insight": insight,
    }


def _filter_events_for_cohens_mode(
    scored_events: list[dict[str, Any]],
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """
    Cohen's d 比較モードに応じて対象イベントと各ランの比較スコア（残差モード時は移動平均からの残差）を返す。
    mode: "all" | "recent_30d" | "recent_50" | "residual"
    """
    if not scored_events:
        return [], {}

    if mode == "recent_30d":
        max_ts = max(int(e.get("timestamp_ms") or 0) for e in scored_events)
        cutoff = max_ts - 30 * 24 * 3600 * 1000
        filtered = [e for e in scored_events if int(e.get("timestamp_ms") or 0) >= cutoff]
        return filtered, {}

    if mode == "recent_50":
        # ランIDごとの最新時刻で直近50ランを抽出
        run_ts: dict[str, int] = {}
        for e in scored_events:
            rid = str(e.get("run_id") or e.get("event_id"))
            ts = int(e.get("timestamp_ms") or 0)
            if rid not in run_ts or ts > run_ts[rid]:
                run_ts[rid] = ts
        top_50_runs = {
            rid for rid, _ in sorted(run_ts.items(), key=lambda x: x[1], reverse=True)[:50]
        }
        filtered = [
            e for e in scored_events if str(e.get("run_id") or e.get("event_id")) in top_50_runs
        ]
        return filtered, {}

    if mode == "residual":
        # 同一シナリオのランを時系列順に並べ、直近5ラン移動平均からの残差（上振れ/下振れ）を算出
        sc_runs: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)
        for e in scored_events:
            sc = str(e.get("scenario") or "")
            rid = str(e.get("run_id") or e.get("event_id"))
            ts = int(e.get("timestamp_ms") or 0)
            sc_val = float(e.get("run_score") or 0.0)
            if rid not in sc_runs[sc]:
                sc_runs[sc][rid] = (ts, sc_val)

        residual_by_run: dict[str, float] = {}
        for sc, rmap in sc_runs.items():
            ordered = sorted(rmap.items(), key=lambda kv: kv[1][0])
            scores = [kv[1][1] for kv in ordered]
            for idx, (rid, (_, val)) in enumerate(ordered):
                # 現在ラン自身を含めない過去最大5ランの移動平均（先頭2ラン未満は過去不足として除外）
                if idx < 2:
                    continue
                w_start = max(0, idx - 5)
                trend = float(np.mean(scores[w_start:idx]))
                denom = max(abs(trend), 1.0)
                residual_by_run[rid] = (val - trend) / denom
        filtered = [
            e for e in scored_events
            if str(e.get("run_id") or e.get("event_id")) in residual_by_run
        ]
        return filtered, residual_by_run

    return scored_events, {}


def _compute_run_normalized_scores(
    run_records: dict[str, dict[str, Any]],
    mode: str,
    residual_map: dict[str, float],
) -> dict[str, float]:
    """
    各ランの比較スコアを算出する。
    複数シナリオが混在する場合でも生スコアの尺度差が交絡しないよう、
    同一シナリオ内の順位パーセンタイル（0.0〜1.0）へ正規化する。
    """
    if mode == "residual" and residual_map:
        return {rid: residual_map.get(rid, 0.0) for rid in run_records}

    scenarios = {r["scenario"] for r in run_records.values()}
    if mode == "all" and all(r["percentile"] is not None for r in run_records.values()):
        return {rid: float(r["percentile"]) for rid, r in run_records.items()}

    if len(scenarios) <= 1:
        return {rid: float(r["score"]) for rid, r in run_records.items()}

    norm_scores: dict[str, float] = {}
    by_sc: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for rid, r in run_records.items():
        by_sc[r["scenario"]].append((rid, float(r["score"])))
    for sc, items in by_sc.items():
        items.sort(key=lambda x: x[1])
        n = len(items)
        for idx, (rid, _) in enumerate(items):
            norm_scores[rid] = (idx / (n - 1)) if n > 1 else 0.5
    return norm_scores


def compute_good_vs_bad_factors(
    events: list[dict[str, Any]],
    percentile: float = 0.20,
    mode: str = "all",
    unit_mode: str = "deg",
) -> dict[str, Any]:
    """
    好調群（上位20%）vs 不調群（下位20%）を比較し、
    全指標の効果量（Cohen's d）とWelch's t検定のp値を算出して絶対値順にランキングする。
    同一ラン内イベントの疑似反復を防ぐため、ラン単位（1ラン＝1サンプル）に集約して検定する。
    """
    scored_all = [e for e in events if e.get("run_score") is not None]
    scored, residual_map = _filter_events_for_cohens_mode(scored_all, mode)

    run_records: dict[str, dict[str, Any]] = {}
    for e in scored:
        rid = str(e.get("run_id") or e.get("event_id"))
        if rid not in run_records:
            run_records[rid] = {
                "scenario": str(e.get("scenario") or ""),
                "score": float(e.get("run_score") or 0.0),
                "percentile": (
                    float(e["run_score_percentile"])
                    if e.get("run_score_percentile") is not None
                    else None
                ),
                "events": [],
            }
        run_records[rid]["events"].append(e)

    if len(run_records) < 6:
        return {
            "ready": False,
            "mode": mode,
            "unit_level": "run",
            "message": "比較にはスコア付きランが6ラン以上必要です。",
            "good_count": 0,
            "bad_count": 0,
            "low_sample_warning": True,
            "ranking": [],
        }

    high_cut = 1.0 - percentile
    low_cut = percentile
    norm_score_map = _compute_run_normalized_scores(run_records, mode, residual_map)
    vals_arr = np.array(list(norm_score_map.values()), dtype=np.float64)
    if float(np.ptp(vals_arr)) <= 1e-9:
        return {
            "ready": False,
            "mode": mode,
            "unit_level": "run",
            "message": "ラン間のスコア差（分散）がないため好調群・不調群を比較できません。",
            "good_count": 0,
            "bad_count": 0,
            "low_sample_warning": True,
            "ranking": [],
        }

    q_high = float(np.quantile(vals_arr, high_cut))
    q_low = float(np.quantile(vals_arr, low_cut))
    if q_high <= q_low:
        return {
            "ready": False,
            "mode": mode,
            "unit_level": "run",
            "message": "同点スコアが多いため好調群・不調群を明確に分離できません。",
            "good_count": 0,
            "bad_count": 0,
            "low_sample_warning": True,
            "ranking": [],
        }

    good_run_ids = [rid for rid, v in norm_score_map.items() if v >= q_high]
    bad_run_ids = [rid for rid, v in norm_score_map.items() if v <= q_low]
    if len(good_run_ids) < 3 or len(bad_run_ids) < 3:
        # 6〜14ラン規模では上位30%〜下位30%（最小3ラン、ただし厳密に好調>不調の境界を満たす場合のみ）へ緩和
        ordered_items = sorted(norm_score_map.items(), key=lambda kv: kv[1])
        k = max(3, int(round(len(ordered_items) * percentile)))
        if k * 2 <= len(ordered_items) and ordered_items[-k][1] > ordered_items[k - 1][1]:
            bad_run_ids = [rid for rid, _ in ordered_items[:k]]
            good_run_ids = [rid for rid, _ in ordered_items[-k:]]
        else:
            return {
                "ready": False,
                "mode": mode,
                "unit_level": "run",
                "message": "好調群・不調群それぞれ3ラン以上を重複なく確保できません。",
                "good_count": len(good_run_ids),
                "bad_count": len(bad_run_ids),
                "low_sample_warning": True,
                "ranking": [],
            }

    good_event_count = sum(len(run_records[rid]["events"]) for rid in good_run_ids)
    bad_event_count = sum(len(run_records[rid]["events"]) for rid in bad_run_ids)

    ranking: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for m in METRIC_CATALOG:
        key = m["key"]
        g_list: list[float] = []
        b_list: list[float] = []
        used_unit = str(m["unit"])

        for rid in good_run_ids:
            ev_vals: list[float] = []
            for e in run_records[rid]["events"]:
                v, u = _extract_metric_value(e, m, unit_mode=unit_mode)
                if v is not None:
                    ev_vals.append(v)
                    used_unit = u
            if ev_vals:
                g_list.append(float(np.mean(ev_vals)))

        for rid in bad_run_ids:
            ev_vals = []
            for e in run_records[rid]["events"]:
                v, u = _extract_metric_value(e, m, unit_mode=unit_mode)
                if v is not None:
                    ev_vals.append(v)
                    used_unit = u
            if ev_vals:
                b_list.append(float(np.mean(ev_vals)))

        g_vals = np.array(g_list, dtype=np.float64)
        b_vals = np.array(b_list, dtype=np.float64)
        if len(g_vals) < 3 or len(b_vals) < 3:
            continue

        mean_g = float(np.mean(g_vals))
        mean_b = float(np.mean(b_vals))
        var_g = float(np.var(g_vals, ddof=1))
        var_b = float(np.var(b_vals, ddof=1))

        denom_df = len(g_vals) + len(b_vals) - 2
        pooled_sd = math.sqrt(
            ((len(g_vals) - 1) * var_g + (len(b_vals) - 1) * var_b) / max(1, denom_df)
        )
        cohens_d = (mean_g - mean_b) / pooled_sd if pooled_sd > 1e-9 else 0.0
        # Hedges & Olkin 近似による 95% 信頼区間
        n1, n2 = len(g_vals), len(b_vals)
        se_d = math.sqrt((n1 + n2) / (n1 * n2) + (cohens_d**2) / (2.0 * (n1 + n2)))
        ci_low = cohens_d - 1.96 * se_d
        ci_high = cohens_d + 1.96 * se_d

        _, p_val = stats.ttest_ind(g_vals, b_vals, equal_var=False)
        p_val_f = float(p_val) if not math.isnan(float(p_val)) else 1.0

        abs_d = abs(cohens_d)
        if abs_d >= 0.8:
            effect_label = "大"
        elif abs_d >= 0.5:
            effect_label = "中"
        elif abs_d >= 0.2:
            effect_label = "小"
        else:
            effect_label = "微小"

        low_n = min(n1, n2) < 5
        raw_p_values.append(p_val_f)
        ranking.append(
            {
                "key": key,
                "label": m["label"],
                "unit": used_unit,
                "cohens_d": round(cohens_d, 3),
                "ci_low": round(ci_low, 3),
                "ci_high": round(ci_high, 3),
                "abs_d": round(abs_d, 3),
                "effect_size": effect_label,
                "p_value": round(p_val_f, 4),
                "q_value": round(p_val_f, 4),
                "good_mean": round(mean_g, 2),
                "bad_mean": round(mean_b, 2),
                "good_n": int(n1),
                "bad_n": int(n2),
                "low_sample": low_n,
                "diff": round(mean_g - mean_b, 2),
            }
        )

    # Benjamini-Hochberg 法による多重比較補正（丸め前の生 p 値から算出）
    if ranking:
        m_cnt = len(ranking)
        p_order = sorted(range(m_cnt), key=lambda idx: raw_p_values[idx])
        prev_q = 1.0
        for rank_rev in range(m_cnt - 1, -1, -1):
            orig_i = p_order[rank_rev]
            raw_q = raw_p_values[orig_i] * m_cnt / (rank_rev + 1)
            adj_q = min(prev_q, min(1.0, raw_q))
            ranking[orig_i]["q_value"] = round(adj_q, 4)
            prev_q = adj_q

    ranking.sort(key=lambda r: r["abs_d"], reverse=True)
    overall_low = min(len(good_run_ids), len(bad_run_ids)) < 5
    good_tail_pct = int(round((len(good_run_ids) / max(1, len(run_records))) * 100.0))
    bad_tail_pct = int(round((len(bad_run_ids) / max(1, len(run_records))) * 100.0))
    mode_labels = {
        "all": "全期間",
        "recent_30d": "直近30日",
        "recent_50": "直近50ラン",
        "residual": "成長トレンド残差",
    }
    top_summary = (
        f"[{mode_labels.get(mode, mode)}] 最大効果量: {ranking[0]['label']} "
        f"(d = {ranking[0]['cohens_d']:+.2f} / 上位{good_tail_pct}% {len(good_run_ids)}ラン vs 下位{bad_tail_pct}% {len(bad_run_ids)}ラン)"
        + (" ※参考値(ラン数<5)" if overall_low else "")
        if ranking
        else "有意な差分が検出されませんでした。"
    )

    return {
        "ready": len(ranking) > 0,
        "mode": mode,
        "unit_level": "run",
        "unit_mode": unit_mode,
        "total_runs": len(run_records),
        "effective_tail_pct": good_tail_pct,
        "good_tail_pct": good_tail_pct,
        "bad_tail_pct": bad_tail_pct,
        "good_count": len(good_run_ids),
        "bad_count": len(bad_run_ids),
        "good_event_count": good_event_count,
        "bad_event_count": bad_event_count,
        "low_sample_warning": overall_low,
        "top_summary": top_summary,
        "ranking": ranking,
    }


def compute_fatigue_leading_indicators(
    events: list[dict[str, Any]],
    bucket_minutes: float = 10.0,
) -> dict[str, Any]:
    """
    経過時間（10分刻み）×コンディションタグでクロス集計し、
    スコア低下より先に悪化する「崩れ始めの先行指標」を自動検知する。
    """
    if not events:
        return {
            "ready": False,
            "buckets": [],
            "leading_indicators": [],
            "condition_breakdown": {},
        }

    # 1) 10分刻みバケット集計
    bucket_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        el = max(0.0, float(e.get("elapsed_min") or 0.0))
        b_idx = int(el // bucket_minutes)
        bucket_map[b_idx].append(e)

    sorted_b_keys = sorted(bucket_map.keys())
    tracked_keys = [
        ("jerk_rms", "躍度 (Jerk RMS)", False),
        ("on_shot_drift_px", "射撃時ブレ", False),
        ("micro_correction_ms", "微調整時間", False),
        ("overshoot_ratio", "オーバーシュート率", False),
        ("path_efficiency", "直線率", True),
        ("confirm_time_ms", "確認猶予", False),
    ]

    # 全体平均・標準偏差を算出してZスコア化
    global_stats: dict[str, tuple[float, float]] = {}
    for k, _, _ in tracked_keys + [("run_score", "スコア", True)]:
        vals = [float(e[k]) for e in events if e.get(k) is not None]
        if len(vals) >= 2:
            sd = float(np.std(vals))
            global_stats[k] = (float(np.mean(vals)), sd if sd > 1e-6 else 1.0)
        else:
            global_stats[k] = (0.0, 1.0)

    buckets_out: list[dict[str, Any]] = []
    score_drop_bucket: int | None = None
    baseline_score_z: float | None = None

    for b_idx in sorted_b_keys:
        items = bucket_map[b_idx]
        label = f"{int(b_idx * bucket_minutes)}-{int((b_idx + 1) * bucket_minutes)}分"
        sc_vals = [float(i["run_score"]) for i in items if i.get("run_score") is not None]
        avg_sc = float(np.mean(sc_vals)) if sc_vals else None
        sc_mean, sc_sd = global_stats["run_score"]
        sc_z = ((avg_sc - sc_mean) / sc_sd) if avg_sc is not None else 0.0

        if baseline_score_z is None:
            baseline_score_z = sc_z
        elif score_drop_bucket is None and (sc_z - baseline_score_z) <= -0.35:
            score_drop_bucket = b_idx

        metrics_b: dict[str, Any] = {}
        for k, _, higher_good in tracked_keys:
            vals = [float(i[k]) for i in items if i.get(k) is not None]
            if not vals:
                metrics_b[k] = {"mean": None, "degradation_z": 0.0}
                continue
            m_val = float(np.mean(vals))
            g_mean, g_sd = global_stats[k]
            z = (m_val - g_mean) / g_sd
            # 悪化方向を正の Z 値に統一
            deg_z = -z if higher_good else z
            metrics_b[k] = {
                "mean": round(m_val * (100.0 if k == "overshoot_ratio" else 1.0), 2),
                "degradation_z": round(deg_z, 2),
            }

        buckets_out.append(
            {
                "bucket_index": b_idx,
                "label": label,
                "event_count": len(items),
                "avg_score": round(avg_sc, 2) if avg_sc is not None else None,
                "score_z": round(sc_z, 2),
                "metrics": metrics_b,
            }
        )

    # 2) 先行指標の特定（スコア低下バケット以前、または最初に悪化Z >= 0.45 となる指標）
    leading_indicators: list[dict[str, Any]] = []
    if len(buckets_out) >= 2:
        base_b = buckets_out[0]
        for k, jp_name, _ in tracked_keys:
            base_deg = base_b["metrics"][k]["degradation_z"]
            first_warn_bucket = None
            max_delta = 0.0
            for b in buckets_out[1:]:
                delta = b["metrics"][k]["degradation_z"] - base_deg
                if delta > max_delta:
                    max_delta = delta
                if first_warn_bucket is None and delta >= 0.45:
                    first_warn_bucket = b["bucket_index"]

            if first_warn_bucket is not None:
                is_leading = (
                    score_drop_bucket is not None and first_warn_bucket <= score_drop_bucket
                ) or (score_drop_bucket is None)
                leading_indicators.append(
                    {
                        "key": k,
                        "label": jp_name,
                        "first_degrade_bucket": f"{int(first_warn_bucket * bucket_minutes)}-{int((first_warn_bucket + 1) * bucket_minutes)}分",
                        "score_drop_bucket": (
                            f"{int(score_drop_bucket * bucket_minutes)}-{int((score_drop_bucket + 1) * bucket_minutes)}分"
                            if score_drop_bucket is not None
                            else "未低下"
                        ),
                        "is_leading": is_leading,
                        "max_degradation_z": round(max_delta, 2),
                        "message": (
                            f"「{jp_name}」は {int(first_warn_bucket * bucket_minutes)}分頃から悪化が始まります"
                            + (
                                f"（スコア低下の {int(score_drop_bucket * bucket_minutes)}分頃より先行/同時）。"
                                if score_drop_bucket is not None
                                else "。"
                            )
                        ),
                    }
                )
        leading_indicators.sort(key=lambda x: (not x["is_leading"], -x["max_degradation_z"]))

    # 3) コンディションタグ別クロス集計（hand_feel / eye_fatigue / warmup）
    def _group_by_tag(tag_name: str) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in events:
            t_dict = e.get("tags") or {}
            val = t_dict.get(tag_name)
            if val is None:
                continue
            groups[str(val)].append(e)
        rows = []
        for g_val, items in sorted(groups.items()):
            sc = [float(i["run_score"]) for i in items if i.get("run_score") is not None]
            jk = [float(i["jerk_rms"]) for i in items if i.get("jerk_rms") is not None]
            dr = [float(i["on_shot_drift_px"]) for i in items if i.get("on_shot_drift_px") is not None]
            mc = [float(i["micro_correction_ms"]) for i in items if i.get("micro_correction_ms") is not None]
            rows.append(
                {
                    "tag_value": g_val,
                    "event_count": len(items),
                    "avg_score": round(_safe_mean(sc), 2) if sc else None,
                    "avg_jerk_rms": round(_safe_mean(jk), 2) if jk else None,
                    "avg_on_shot_drift_px": round(_safe_mean(dr), 2) if dr else None,
                    "avg_micro_ms": round(_safe_mean(mc), 1) if mc else None,
                }
            )
        return rows

    condition_breakdown = {
        "hand_feel": _group_by_tag("hand_feel"),
        "eye_fatigue": _group_by_tag("eye_fatigue"),
        "warmup": _group_by_tag("warmup"),
        "focus_tag": _group_by_tag("focus_tag"),
    }

    return {
        "ready": True,
        "buckets": buckets_out,
        "score_drop_bucket_index": score_drop_bucket,
        "leading_indicators": leading_indicators,
        "condition_breakdown": condition_breakdown,
    }
