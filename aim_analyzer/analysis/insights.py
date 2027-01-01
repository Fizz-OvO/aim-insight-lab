"""最新プレイ比較・今日の調子自動診断・1行アドバイス・感度/FOV/クロスヘア別比較エンジン"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from aim_analyzer.analysis.factor_finder import METRIC_CATALOG, compute_8dir_bias
from aim_analyzer.parsers.sensitivity import to_cm360

# カテゴリ別日本語ラベル
CATEGORY_LABELS: dict[str, str] = {
    "tracking": "Tracking系",
    "switching": "Switching系",
    "clicking": "Clicking系",
}

# カテゴリ別に意味のある比較指標キー
CATEGORY_METRIC_KEYS: dict[str, set[str]] = {
    "tracking": {
        "tracking_velocity_sd",
        "reversal_latency_ms",
        "jerk_rms",
        "on_shot_drift_dynamic",
        "peak_velocity",
    },
    "switching": {
        "path_efficiency",
        "overshoot_ratio",
        "undershoot_ratio",
        "micro_correction_ms",
        "reversal_count",
        "jerk_rms",
        "peak_velocity",
    },
    "clicking": {
        "path_efficiency",
        "overshoot_ratio",
        "undershoot_ratio",
        "micro_correction_ms",
        "reversal_count",
        "jerk_rms",
        "on_shot_drift_px",
        "confirm_time_ms",
        "peak_velocity",
    },
}

# "1w6ts" / "1w4tes" 等の "1 wall X targets small" 系（Clicking）を判定する正規表現
_STATIC_WALL_RE = re.compile(r"\b\d+w\d+t[a-z]*\b|1wall", re.IGNORECASE)
# Switching系（Target Switch）キーワード
_SWITCHING_RE = re.compile(
    r"switch|pokeball|voxtarget|pattarget|kintarget|\b\w+ts\b|\bts\b", re.IGNORECASE
)
# Tracking系キーワード
_TRACKING_KEYWORDS = (
    "track", "smooth", "sphere", "control", "strafe", "reactive",
    "air", "pgti", "syw", "tsk", "centering", "plaza", "orb",
    "whisphere", "fuglaa", "cata", "close fast", "close long", "thin",
)
# Clicking系キーワード
_CLICKING_KEYWORDS = (
    "popcorn", "pasu", "piano", "click", "static", "reflex", "floating",
    "farskeet", "widewall", "6targets", "4targets", "taf", "ogg",
)


def classify_aim_category(
    scenario: str = "",
    events: Optional[list[dict[str, Any]]] = None,
    run: Optional[dict[str, Any]] = None,
) -> str:
    """
    シナリオ名・Raw Inputの押しっぱなし実測・ランのキル数/ヒット数から
    'tracking' / 'switching' / 'clicking' の3カテゴリを自動判定する。
    """
    sc = (scenario or "").strip()
    sc_lower = sc.lower()

    # 1) 明確な Static / Clicking パターン（例: 1w6ts, 1w4tes, Popcorn, Piano Tiles）
    if _STATIC_WALL_RE.search(sc_lower):
        return "clicking"

    # 2) 明確な Switching パターン（switch / *TS など。ただし TSK は Tracking）
    if "switch" in sc_lower:
        return "switching"
    if _SWITCHING_RE.search(sc_lower) and not sc_lower.startswith("tsk"):
        return "switching"

    # 3) 明確な Tracking パターン
    if any(kw in sc_lower for kw in _TRACKING_KEYWORDS):
        return "tracking"

    # 4) 明確な Clicking パターン
    if any(kw in sc_lower for kw in _CLICKING_KEYWORDS):
        return "clicking"

    # 5) 名前で判別できない場合は Raw Input（押しっぱなし）＋ キル数から推定
    is_hold = False
    if events:
        explicit_flags = [
            bool((e.get("context") or {}).get("is_hold_fire"))
            for e in events
            if (e.get("context") or {}).get("is_hold_fire") is not None
        ]
        if explicit_flags:
            is_hold = sum(explicit_flags) / len(explicit_flags) >= 0.5

    if is_hold:
        kills = int((run or {}).get("kills") or 0)
        duration = float((run or {}).get("duration_sec") or 60.0)
        kpm = kills / max(duration / 60.0, 0.1)
        return "switching" if kpm >= 25.0 else "tracking"

    return "clicking"


def _mean(vals: list[float]) -> Optional[float]:
    return float(np.mean(vals)) if vals else None


def compute_latest_run_comparison(
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
    unit_mode: str = "deg",
    target_run_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    対象ラン（既定は直近の1ラン、またはクリック選択された run_id）を、
    同一シナリオの過去平均・自己ベスト・好調帯(上位20%)と比較する。
    """
    if not runs:
        return {"ready": False, "message": "比較対象のランがまだありません。"}

    from aim_analyzer.analysis.factor_finder import _extract_metric_value

    sorted_runs = sorted(runs, key=lambda r: int(r.get("started_at_ms") or 0), reverse=True)
    latest = next((r for r in sorted_runs if r["run_id"] == target_run_id), None) if target_run_id else None
    if latest is None:
        latest = sorted_runs[0]
    scenario = latest["scenario"]
    same_sc_runs = [r for r in sorted_runs if r["scenario"] == scenario]
    past_runs = [r for r in same_sc_runs if r["run_id"] != latest["run_id"]]

    latest_score = float(latest["score"])
    all_scores = [float(r["score"]) for r in same_sc_runs]
    best_score = max(all_scores)
    past_avg_score = _mean([float(r["score"]) for r in past_runs])

    latest_acc = float(latest["accuracy"]) * 100.0 if latest.get("accuracy") is not None else None
    past_accs = [float(r["accuracy"]) * 100.0 for r in past_runs if r.get("accuracy") is not None]
    past_avg_acc = _mean(past_accs)

    latest_ttk = float(latest["avg_ttk_ms"]) if latest.get("avg_ttk_ms") is not None else None
    past_ttks = [float(r["avg_ttk_ms"]) for r in past_runs if r.get("avg_ttk_ms") is not None]
    past_avg_ttk = _mean(past_ttks)

    # Raw Input イベントの比較（対象ラン vs 同一シナリオ過去イベント）
    latest_evs = [e for e in events if e.get("run_id") == latest["run_id"]]
    past_evs = [
        e for e in events if e.get("scenario") == scenario and e.get("run_id") != latest["run_id"]
    ]
    baseline_scope = "same_scenario"
    if not past_evs:
        past_evs = [e for e in events if e.get("run_id") != latest["run_id"]]
        baseline_scope = "all_scenarios"

    # 好調帯（上位20%）イベントを抽出し、ダイバージングバーの「右＝好調方向」基準に使う
    good_evs = [
        e for e in past_evs
        if e.get("run_score_percentile") is not None and float(e["run_score_percentile"]) >= 0.80
    ]

    aim_category = classify_aim_category(scenario, latest_evs, latest)
    is_hold_fire = aim_category in ("tracking", "switching")
    allowed_keys = CATEGORY_METRIC_KEYS[aim_category]
    metric_diffs: list[dict[str, Any]] = []
    if latest_evs:
        for m in METRIC_CATALOG:
            key = m["key"]
            if key not in allowed_keys:
                continue
            cur_vals: list[float] = []
            used_unit = str(m["unit"])
            for e in latest_evs:
                v, u = _extract_metric_value(e, m, unit_mode=unit_mode)
                if v is not None:
                    cur_vals.append(v)
                    used_unit = u
            if not cur_vals:
                continue
            cur_mean = float(np.mean(cur_vals))

            base_vals = [
                v for e in past_evs
                for v, _ in [_extract_metric_value(e, m, unit_mode=unit_mode)]
                if v is not None
            ]
            base_mean = float(np.mean(base_vals)) if base_vals else None
            base_sd = float(np.std(base_vals)) if len(base_vals) >= 2 else None
            diff = (cur_mean - base_mean) if base_mean is not None else None
            z_score = (
                (diff / base_sd)
                if (diff is not None and base_sd is not None and base_sd > 1e-6)
                else None
            )

            # 好調帯平均（上位20%）から「右＝好調方向」の符号を決定
            good_vals = [
                v for e in good_evs
                for v, _ in [_extract_metric_value(e, m, unit_mode=unit_mode)]
                if v is not None
            ]
            good_mean = float(np.mean(good_vals)) if len(good_vals) >= 3 else None

            good_sign = 1.0
            if good_mean is not None and base_mean is not None and abs(good_mean - base_mean) > 1e-6:
                good_sign = 1.0 if (good_mean > base_mean) else -1.0
            elif m["higher_is_better"] is not None:
                good_sign = 1.0 if m["higher_is_better"] else -1.0

            toward_good_z = round(z_score * good_sign, 2) if z_score is not None else None

            status = "neutral"
            if toward_good_z is not None:
                if toward_good_z >= 0.25:
                    status = "better"
                elif toward_good_z <= -0.25:
                    status = "worse"

            metric_diffs.append(
                {
                    "key": key,
                    "label": m["label"],
                    "unit": used_unit,
                    "latest": round(cur_mean, 2),
                    "past_avg": round(base_mean, 2) if base_mean is not None else None,
                    "past_sd": round(base_sd, 2) if base_sd is not None else None,
                    "good_band_mean": round(good_mean, 2) if good_mean is not None else None,
                    "diff": round(diff, 2) if diff is not None else None,
                    "z_score": round(z_score, 2) if z_score is not None else None,
                    "toward_good_z": toward_good_z,
                    "highlight_rank": None,
                    "status": status,
                }
            )

        # ±1.0 SD 以上変化した上位2指標にハイライト順位を付与
        sig_indices = sorted(
            [i for i, x in enumerate(metric_diffs) if x["z_score"] is not None and abs(x["z_score"]) >= 1.0],
            key=lambda i: abs(metric_diffs[i]["z_score"]),
            reverse=True,
        )[:2]
        for rank_i, idx in enumerate(sig_indices, start=1):
            metric_diffs[idx]["highlight_rank"] = rank_i

    # 同一シナリオの直近30ラン推移（古い順）をグラフ用に同梱
    history_runs = [
        {
            "run_id": r["run_id"],
            "started_at_ms": r["started_at_ms"],
            "score": round(float(r["score"]), 2),
            "accuracy": round(float(r["accuracy"]) * 100.0, 1) if r.get("accuracy") is not None else None,
            "avg_ttk_ms": round(float(r["avg_ttk_ms"]), 1) if r.get("avg_ttk_ms") is not None else None,
            "is_latest": r["run_id"] == latest["run_id"],
        }
        for r in reversed(same_sc_runs[:30])
    ]

    return {
        "ready": True,
        "run_id": latest["run_id"],
        "scenario": scenario,
        "aim_category": aim_category,
        "aim_category_label": CATEGORY_LABELS[aim_category],
        "is_hold_fire": is_hold_fire,
        "started_at_ms": latest["started_at_ms"],
        "scenario_run_count": len(same_sc_runs),
        "latest_event_count": len(latest_evs),
        "baseline_scope": baseline_scope,
        "history_runs": history_runs,
        "score": {
            "latest": round(latest_score, 2),
            "past_avg": round(past_avg_score, 2) if past_avg_score is not None else None,
            "diff": round(latest_score - past_avg_score, 2) if past_avg_score is not None else None,
            "best": round(best_score, 2),
            "gap_to_best": round(latest_score - best_score, 2),
            "is_new_best": latest_score >= best_score - 1e-6 and len(same_sc_runs) >= 2,
        },
        "accuracy": {
            "latest": round(latest_acc, 1) if latest_acc is not None else None,
            "past_avg": round(past_avg_acc, 1) if past_avg_acc is not None else None,
            "diff": round(latest_acc - past_avg_acc, 1)
            if (latest_acc is not None and past_avg_acc is not None)
            else None,
        },
        "ttk_ms": {
            "latest": round(latest_ttk, 1) if latest_ttk is not None else None,
            "past_avg": round(past_avg_ttk, 1) if past_avg_ttk is not None else None,
            "diff": round(latest_ttk - past_avg_ttk, 1)
            if (latest_ttk is not None and past_avg_ttk is not None)
            else None,
        },
        "metric_diffs": metric_diffs,
    }


def compute_daily_diagnosis(
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    今日のプレイ群（直近6時間以内）と過去平均を比較し、
    「今日の調子」と「休憩タイミング（疲労サイン）」を自動診断する。
    """
    if not runs:
        return {
            "ready": False,
            "badge": "データ不足",
            "level": "neutral",
            "headline": "まだプレイ履歴がありません。",
            "details": [],
            "rest_alert": None,
        }

    sorted_runs = sorted(runs, key=lambda r: int(r.get("started_at_ms") or 0), reverse=True)
    latest_ts = int(sorted_runs[0]["started_at_ms"])
    # 最新プレイから2時間以内のラン群を「今日の直近セッション」とみなす
    session_window_ms = 2 * 3600 * 1000
    today_runs = [
        r for r in sorted_runs if latest_ts - int(r.get("started_at_ms") or 0) <= session_window_ms
    ]
    today_runs_asc = list(reversed(today_runs))

    # シナリオ別の過去平均に対するスコア比率（％）を算出
    sc_scores: dict[str, list[float]] = defaultdict(list)
    for r in sorted_runs:
        sc_scores[r["scenario"]].append(float(r["score"]))

    rel_perfs: list[float] = []
    for r in today_runs_asc:
        sc_all = sc_scores[r["scenario"]]
        if len(sc_all) >= 2:
            avg_sc = float(np.mean(sc_all))
            if avg_sc > 1e-6:
                rel_perfs.append((float(r["score"]) - avg_sc) / avg_sc * 100.0)

    avg_rel_pct = float(np.mean(rel_perfs)) if rel_perfs else 0.0
    session_span_min = (
        (int(today_runs_asc[-1]["started_at_ms"]) - int(today_runs_asc[0]["started_at_ms"])) / 60000.0
        if len(today_runs_asc) >= 2
        else 0.0
    )

    # 疲労・休憩サイン判定（連続プレイ時間 ＆ 直近3ランの低下傾向）
    rest_alert: Optional[str] = None
    fatigue_score = 0
    if session_span_min >= 35.0:
        fatigue_score += 2
        rest_alert = f"連続セッションが約 {int(session_span_min)}分 経過しています。目の休憩（5〜10分）を挟むと精度が維持しやすくなります。"
    if len(rel_perfs) >= 4:
        early_perf = float(np.mean(rel_perfs[: len(rel_perfs) // 2]))
        late_perf = float(np.mean(rel_perfs[len(rel_perfs) // 2 :]))
        if late_perf - early_perf <= -4.5:
            fatigue_score += 2
            rest_alert = (
                f"セッション後半で平均比スコアが {late_perf - early_perf:+.1f}% 低下しています。"
                "集中力・手の疲労サインが出始めているため、小休止がおすすめです。"
            )

    # Raw Input イベントの傾向（直近セッション分）
    today_run_ids = {r["run_id"] for r in today_runs}
    today_evs = [e for e in events if e.get("run_id") in today_run_ids]
    details: list[str] = [
        f"直近セッション：{len(today_runs)}ラン（経過 約{int(session_span_min)}分）",
    ]
    if rel_perfs:
        details.append(f"過去平均比スコア：{avg_rel_pct:+.1f}%")

    if today_evs:
        today_cat = classify_aim_category(
            sorted_runs[0].get("scenario", ""), today_evs, sorted_runs[0]
        )
        avg_drift = float(np.mean([float(e.get("on_shot_drift_px") or 0.0) for e in today_evs]))
        avg_os = float(np.mean([float(e.get("overshoot_ratio") or 0.0) for e in today_evs])) * 100.0
        avg_pe = float(np.mean([float(e.get("path_efficiency") or 0.0) for e in today_evs]))
        vel_sds = [
            float(e["tracking_velocity_sd"])
            for e in today_evs
            if e.get("tracking_velocity_sd") is not None
        ]
        rev_lats = [
            float(e["reversal_latency_ms"])
            for e in today_evs
            if e.get("reversal_latency_ms") is not None
        ]

        if today_cat == "tracking":
            sd_str = f"速度安定度SD {np.mean(vel_sds):.0f}px/s" if vel_sds else "速度安定度算出中"
            rev_str = f" / 切り返し遅延 {np.mean(rev_lats):.0f}ms" if rev_lats else ""
            details.append(f"操作コンディション（Tracking系）：{sd_str}{rev_str}")
        elif today_cat == "switching":
            details.append(
                f"操作コンディション（Switching系）：直線率 {avg_pe:.2f} / オーバーシュート {avg_os:.1f}%"
            )
            if avg_os >= 25.0:
                details.append("初動フリックがやや強め（オーバーシュート多め）なので、減速ポイントを少し手前に意識すると安定します。")
        else:
            details.append(
                f"操作コンディション（Clicking系）：直線率 {avg_pe:.2f} / オーバーシュート {avg_os:.1f}% / 射撃時ブレ {avg_drift:.1f}px"
            )
            if avg_os >= 25.0:
                details.append("初動がやや強め（オーバーシュート多め）なので、減速ポイントを少し手前に意識すると安定します。")
            if avg_drift >= 6.0:
                details.append("クリック時のブレが少し大きめです。マウスの握り込み（力み）を抜くのが効果的です。")

    # 総合診断ラベル
    if fatigue_score >= 2:
        badge, level = "疲労・休憩サイン", "warn"
        headline = "後半にかけてパフォーマンス低下または長時間プレイの兆候があります。"
    elif avg_rel_pct >= 3.0:
        badge, level = "絶好調（スピード＆精度◎）", "good"
        headline = f"過去平均より {avg_rel_pct:+.1f}% 高い水準です！自己ベスト更新を狙えるコンディションです。"
    elif avg_rel_pct <= -3.5:
        badge, level = "やや不調・ウォームアップ推奨", "warn"
        headline = f"過去平均より {avg_rel_pct:+.1f}% 低めです。スピードを落として丁寧なマイクロ調整から整えるのがおすすめです。"
    else:
        badge, level = "安定・良好", "info"
        headline = "過去平均並みの安定したコンディションで推移しています。"

    return {
        "ready": True,
        "badge": badge,
        "level": level,
        "headline": headline,
        "today_run_count": len(today_runs),
        "session_span_min": round(session_span_min, 1),
        "avg_rel_pct": round(avg_rel_pct, 1),
        "details": details,
        "rest_alert": rest_alert,
    }


def compute_next_play_advice(
    latest_comp: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """
    直前ランの比較結果・9指標・8方向バイアスから、次の1プレイで意識すべき「1行アドバイス」を最大3件生成する。
    """
    advices: list[dict[str, str]] = []
    if not latest_comp.get("ready"):
        return advices

    run_id = latest_comp["run_id"]
    scenario = latest_comp.get("scenario", "")
    latest_evs = [e for e in events if e.get("run_id") == run_id]
    target_evs = latest_evs if latest_evs else events[-60:]
    aim_category = latest_comp.get("aim_category") or classify_aim_category(
        scenario, target_evs
    )

    if target_evs:
        # ==============================================================
        # A. Tracking系（追いエイム専用フィードバック）
        # ==============================================================
        if aim_category == "tracking":
            vel_sds = [float(e["tracking_velocity_sd"]) for e in target_evs if e.get("tracking_velocity_sd") is not None]
            if vel_sds:
                avg_sd = float(np.mean(vel_sds))
                if avg_sd >= 750.0:
                    advices.append(
                        {
                            "tag": "滑らかさ",
                            "text": f"トラッキング速度のばらつき（SD {avg_sd:.0f}px/s）がやや大きめです。ターゲットの速度に一定のペースで合わせる（ガクつかせない）意識が有効です。",
                        }
                    )
                else:
                    advices.append(
                        {
                            "tag": "滑らかさ◎",
                            "text": f"トラッキング速度が安定しています（SD {avg_sd:.0f}px/s）。今の脱力した一定の追いペースを維持しましょう。",
                        }
                    )

            rev_lats = [float(e["reversal_latency_ms"]) for e in target_evs if e.get("reversal_latency_ms") is not None]
            if rev_lats:
                avg_rev = float(np.mean(rev_lats))
                if avg_rev >= 45.0:
                    advices.append(
                        {
                            "tag": "切り返し",
                            "text": f"方向反転への切り返し遅延が平均 {avg_rev:.0f}ms です。ターゲットが減速・反転する兆しを見てから素早く逆方向へ切り返す意識で命中率が伸びます。",
                        }
                    )

            jerks = [float(e["jerk_rms"]) for e in target_evs if e.get("jerk_rms") is not None]
            if jerks and float(np.mean(jerks)) >= 6000.0 and len(advices) < 3:
                advices.append(
                    {
                        "tag": "力み軽減",
                        "text": f"躍度（Jerk RMS {np.mean(jerks):.0f}）が高めです。マウスを強く握り込みすぎず、腕全体で滑らかに追うとトラッキングが安定します。",
                    }
                )

        # ==============================================================
        # B. Switching系（押しっぱなし切替専用：クリック系は完全除外）
        # ==============================================================
        elif aim_category == "switching":
            os_vals = [float(e["overshoot_ratio"]) * 100.0 for e in target_evs if e.get("overshoot_ratio") is not None]
            us_vals = [float(e["undershoot_ratio"]) * 100.0 for e in target_evs if e.get("undershoot_ratio") is not None]
            if os_vals and us_vals:
                avg_os = float(np.mean(os_vals))
                avg_us = float(np.mean(us_vals))
                if avg_us > avg_os + 10.0 and avg_us >= 25.0:
                    advices.append(
                        {
                            "tag": "初動距離",
                            "text": f"アンダーシュート（{avg_us:.1f}%）が多めです。次のターゲットへの初動フリックをあと1割大きく振り切ると切替が速くなります。",
                        }
                    )
                elif avg_os >= 22.0:
                    advices.append(
                        {
                            "tag": "減速制御",
                            "text": f"オーバーシュート率が高め（{avg_os:.1f}%）です。ターゲット間のブレーキを少し手前でかけると切替が安定します。",
                        }
                    )

            bias = compute_8dir_bias(target_evs)
            valid_secs = [s for s in bias["sectors"] if s["count"] >= 3]
            if valid_secs:
                worst = max(valid_secs, key=lambda s: s["overshoot_rate_pct"])
                if worst["overshoot_rate_pct"] >= 25.0:
                    advices.append(
                        {
                            "tag": "方向癖",
                            "text": f"「{worst['sector']}」方向への切替でオーバーシュートが多発（{worst['overshoot_rate_pct']:.1f}%）しています。この方向だけ丁寧めに止める意識が有効です。",
                        }
                    )

            pes = [float(e["path_efficiency"]) for e in target_evs if e.get("path_efficiency") is not None]
            if pes and float(np.mean(pes)) < 0.72 and len(advices) < 3:
                advices.append(
                    {
                        "tag": "軌跡効率",
                        "text": f"直線率が {np.mean(pes):.2f} とやや蛇行気味です。ターゲット間を最短直線でつなぐ意識でタイムが縮まります。",
                    }
                )

        # ==============================================================
        # C. Clicking系（単発タップ専用：確認猶予・射撃時ブレ含む）
        # ==============================================================
        else:
            confirms = [float(e["confirm_time_ms"]) for e in target_evs if e.get("confirm_time_ms") is not None]
            if confirms:
                avg_c = float(np.mean(confirms))
                if avg_c < 18.0:
                    advices.append(
                        {
                            "tag": "確認猶予",
                            "text": f"確認猶予が {avg_c:.0f}ms と短く焦り撃ち気味です。次は「敵の上で一瞬ピタッと止めてからクリック」を意識してみてください。",
                        }
                    )
                elif avg_c > 75.0:
                    advices.append(
                        {
                            "tag": "確認猶予",
                            "text": f"確認猶予が {avg_c:.0f}ms とやや長め（見すぎ）です。ターゲットに合ったらテンポよく撃つ意識でスコアが伸びます。",
                        }
                    )

            os_vals = [float(e["overshoot_ratio"]) * 100.0 for e in target_evs if e.get("overshoot_ratio") is not None]
            us_vals = [float(e["undershoot_ratio"]) * 100.0 for e in target_evs if e.get("undershoot_ratio") is not None]
            if os_vals and us_vals:
                avg_os = float(np.mean(os_vals))
                avg_us = float(np.mean(us_vals))
                if avg_us > avg_os + 10.0 and avg_us >= 25.0:
                    advices.append(
                        {
                            "tag": "初動距離",
                            "text": f"アンダーシュート（{avg_us:.1f}%）がオーバー（{avg_os:.1f}%）より多めです。初動フリックをあと1割だけ大きく振り切ると微調整時間が縮まります。",
                        }
                    )
                elif avg_os >= 22.0:
                    advices.append(
                        {
                            "tag": "減速制御",
                            "text": f"オーバーシュート率が高め（{avg_os:.1f}%）です。初動の最高速を少し抑えてブレーキを手前でかけると安定します。",
                        }
                    )

            bias = compute_8dir_bias(target_evs)
            valid_secs = [s for s in bias["sectors"] if s["count"] >= 3]
            if valid_secs:
                worst = max(valid_secs, key=lambda s: s["overshoot_rate_pct"])
                if worst["overshoot_rate_pct"] >= 25.0 and len(advices) < 3:
                    advices.append(
                        {
                            "tag": "方向癖",
                            "text": f"「{worst['sector']}」方向でオーバーシュートが多発（{worst['overshoot_rate_pct']:.1f}%）しています。この方向へのフリックだけ丁寧めに止める意識が有効です。",
                        }
                    )

            drifts = [float(e["on_shot_drift_px"]) for e in target_evs if e.get("on_shot_drift_px") is not None]
            if drifts and float(np.mean(drifts)) >= 5.5 and len(advices) < 3:
                advices.append(
                    {
                        "tag": "射撃ブレ",
                        "text": f"射撃前後±25msのブレが平均 {np.mean(drifts):.1f}px あります。クリック瞬間に指先へ力が入りすぎないよう脱力を意識しましょう。",
                    }
                )

    # Raw Inputがまだない場合もスコア・命中率から1行アドバイス
    if not advices:
        sc = latest_comp["score"]
        if sc.get("is_new_best"):
            advices.append(
                {
                    "tag": "自己ベスト",
                    "text": f"「{latest_comp['scenario']}」で自己ベスト（{sc['latest']}）達成！今の姿勢・グリップ・コンディションを10秒入力で記録しておくと再現性が高まります。",
                }
            )
        elif sc.get("diff") is not None and sc["diff"] >= 0:
            advices.append(
                {
                    "tag": "好調維持",
                    "text": f"過去平均より +{sc['diff']} 高いスコアです。次は自己ベスト（{sc['best']}）まであと {abs(sc['gap_to_best']):.1f} です。",
                }
            )
        else:
            advices.append(
                {
                    "tag": "リズム調整",
                    "text": "まずは1〜2ラン丁寧に命中率を上げてからスピードを戻すと、スコアが安定して伸びやすくなります。",
                }
            )

    return advices[:3]


def compute_settings_comparison(
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    KovaaK's CSV のサマリー（Horiz Sens / Sens Scale / DPI / FOV / Crosshair）から、
    感度・FOV・クロスヘアごとの成績（スコア・命中率・TTK・Raw Input指標）を集計する。
    """
    if not runs:
        return {"sensitivity": [], "fov": [], "crosshair": []}

    # run_id -> events マップ
    evs_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        rid = e.get("run_id")
        if rid:
            evs_by_run[rid].append(e)

    def _aggregate(extractor) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in runs:
            summary = (r.get("extra") or {}).get("summary") or {}
            key = extractor(summary)
            if key:
                groups[key].append(r)

        rows = []
        for label, g_runs in groups.items():
            scores = [float(r["score"]) for r in g_runs]
            accs = [float(r["accuracy"]) * 100.0 for r in g_runs if r.get("accuracy") is not None]
            ttks = [float(r["avg_ttk_ms"]) for r in g_runs if r.get("avg_ttk_ms") is not None]
            g_evs = [ev for r in g_runs for ev in evs_by_run.get(r["run_id"], [])]
            pe = _mean([float(e["path_efficiency"]) for e in g_evs if e.get("path_efficiency") is not None])
            os_r = _mean([float(e["overshoot_ratio"]) * 100.0 for e in g_evs if e.get("overshoot_ratio") is not None])
            rows.append(
                {
                    "setting": label,
                    "run_count": len(g_runs),
                    "event_count": len(g_evs),
                    "avg_score": round(float(np.mean(scores)), 2),
                    "avg_accuracy": round(float(np.mean(accs)), 1) if accs else None,
                    "avg_ttk_ms": round(float(np.mean(ttks)), 1) if ttks else None,
                    "avg_path_efficiency": round(pe, 3) if pe is not None else None,
                    "avg_overshoot_pct": round(os_r, 1) if os_r is not None else None,
                }
            )
        rows.sort(key=lambda x: x["run_count"], reverse=True)
        return rows[:12]

    def _sens_label(s: dict[str, str]) -> Optional[str]:
        hs = s.get("Horiz Sens")
        if not hs:
            return None
        scale = s.get("Sens Scale", "")
        dpi = s.get("DPI", "")
        cm360 = to_cm360(s)
        if cm360 is not None:
            base = f"{cm360:.2f} cm/360"
            if scale and "cm/360" not in scale.lower() and scale.lower() != "cm360":
                base += f" ({scale} {hs})"
            return base + (f" (DPI {dpi})" if dpi else "")
        return f"{hs} {scale}".strip() + (f" (DPI {dpi})" if dpi else "")

    def _fov_label(s: dict[str, str]) -> Optional[str]:
        fov = s.get("FOV")
        if not fov:
            return None
        fov_scale = s.get("FOVScale", "")
        return f"{fov} ({fov_scale})" if fov_scale else fov

    def _crosshair_label(s: dict[str, str]) -> Optional[str]:
        ch = s.get("Crosshair")
        return ch.strip() if ch else None

    return {
        "sensitivity": _aggregate(_sens_label),
        "fov": _aggregate(_fov_label),
        "crosshair": _aggregate(_crosshair_label),
    }
