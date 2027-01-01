"""感度候補の提示: 「最適値」は断定せず、次にA/Bで試す候補を出す。

観察データでは感度の因果は言えない（上達・シナリオ構成・時期が混ざる）。
そのため本モジュールは:

- 現在感度（cm/360）を感度履歴から特定し、履歴上の他感度との
  シナリオ調整済みスコア差（観察値・区間付き）を出す。
- Raw Inputイベントのオーバー/アンダーシュート比率から、
  方向の仮説（下げる/上げる）だけを立てる。
- 候補は現在感度に対する ±5% / ±10%（cm/360）で、根拠・期待される
  変化・判定方法（必要ラン数・日数・ABBA順序）を添える。
  候補はそのまま感度A/Bテスト（6）の条件として使える形にする。
- データが足りない場合は候補を出さず、必要なデータ量を明示する。
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median, pstdev
from typing import Any, Iterable, Optional

from aim_analyzer.parsers.sensitivity import to_cm360

JST = timezone(timedelta(hours=9))

CLUSTER_TOLERANCE = 0.015  # cm/360 が1.5%以内なら同一感度とみなす
MIN_CURRENT_RUNS = 10
MIN_CURRENT_DAYS = 3
MIN_HISTORY_RUNS = 10
MIN_HISTORY_DAYS = 3
MIN_SCENARIO_RUNS = 3  # シナリオ調整に使う1シナリオあたりの最低ラン数
MIN_EVENTS_FOR_SIGNAL = 50
SHOOT_SIGNAL_RATIO = 0.15  # オーバー/アンダーシュート中央値比率の目安
HISTORY_EFFECT_PCT = 2.0  # 履歴差がこの%以上で区間が0を跨がなければ方向仮説
DETECTABLE_DIFF_PCT = 3.0  # A/Bで見たい最小のスコア差
CANDIDATE_STEPS_PCT = (5.0, 10.0)


def _ts_ms(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        ts = int(float(value)) if isinstance(value, str) else int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # 1970年以前と、現在から1日以上未来の破損タイムスタンプは弾く
    now_ms = int(datetime.now(tz=JST).timestamp() * 1000)
    if ts <= 0 or ts > now_ms + 86400000:
        return None
    return ts


def _day(ts_ms: Any) -> Optional[Any]:
    ts = _ts_ms(ts_ms)
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(ts / 1000.0, tz=JST).date()
    except (OverflowError, OSError, ValueError):
        return None


def _parse_runs(runs: Iterable[dict[str, Any]], default_dpi: Optional[float]) -> tuple[list[dict[str, Any]], int]:
    parsed: list[dict[str, Any]] = []
    unknown = 0
    if isinstance(default_dpi, bool) or not isinstance(default_dpi, (int, float)) \
            or not math.isfinite(float(default_dpi)) or float(default_dpi) <= 0:
        default_dpi = None
    for r in runs or []:
        if not isinstance(r, dict):
            continue
        extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
        summary = extra.get("summary") if isinstance(extra.get("summary"), dict) else {}
        cm360 = to_cm360(summary, default_dpi=default_dpi)
        raw_score = r.get("score")
        try:
            score = float("nan") if isinstance(raw_score, bool) else float(raw_score)
        except (TypeError, ValueError):
            score = float("nan")
        ts_ms = _ts_ms(r.get("started_at_ms"))
        day = _day(ts_ms)
        if not str(r.get("scenario") or "").strip():
            continue
        if cm360 is None or not math.isfinite(cm360) or cm360 <= 0:
            unknown += 1
            continue
        if not math.isfinite(score) or score <= 0 or day is None:
            continue
        raw_sens = None
        scale = str(summary.get("Sens Scale") or "").strip().lower()
        if scale == "valorant":
            try:
                v = float(str(summary.get("Horiz Sens")).strip())
                raw_sens = v if math.isfinite(v) and v > 0 else None
            except (TypeError, ValueError):
                raw_sens = None
        parsed.append(
            {
                "run_id": r.get("run_id"),
                "scenario": str(r.get("scenario") or "").strip(),
                "score": score,
                "day": day,
                "ts_ms": ts_ms or 0,
                "cm360": cm360,
                "valorant_sens": raw_sens,
            }
        )
    return parsed, unknown


def _cluster(parsed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for run in sorted(parsed, key=lambda x: x["cm360"]):
        if clusters and run["cm360"] <= clusters[-1]["_min"] * (1.0 + CLUSTER_TOLERANCE):
            clusters[-1]["runs"].append(run)
        else:
            clusters.append({"runs": [run], "_min": run["cm360"]})
    for c in clusters:
        rs = c["runs"]
        c["cm360"] = median([r["cm360"] for r in rs])
        c["run_count"] = len(rs)
        c["day_count"] = len({r["day"] for r in rs})
        c["first_day"] = min(r["day"] for r in rs)
        c["last_day"] = max(r["day"] for r in rs)
        c["scenarios"] = sorted({r["scenario"] for r in rs if r["scenario"]})
        # DPI変更が混ざると中央値が不正になるため、直近ランの設定を基準にする
        latest_vs = max(
            (r for r in rs if r["valorant_sens"] is not None),
            key=lambda r: r["ts_ms"], default=None,
        )
        c["valorant_sens"] = latest_vs["valorant_sens"] if latest_vs else None
        c["valorant_cm360"] = latest_vs["cm360"] if latest_vs else None
        del c["_min"]
    return clusters


def _adjusted_diff(
    target: dict[str, Any], reference: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """target感度とreference感度のシナリオ調整済みlogスコア差（観察値）。"""
    def by_scenario(cluster: dict[str, Any]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = defaultdict(list)
        for r in cluster["runs"]:
            if r["scenario"]:
                out[r["scenario"]].append(math.log(r["score"]))
        return out

    t_map, r_map = by_scenario(target), by_scenario(reference)
    diffs: list[tuple[float, float, float]] = []  # (diff, weight, within_var)
    for scenario in sorted(set(t_map) & set(r_map)):
        t_vals, r_vals = t_map[scenario], r_map[scenario]
        if len(t_vals) < MIN_SCENARIO_RUNS or len(r_vals) < MIN_SCENARIO_RUNS:
            continue
        weight = 1.0 / (1.0 / len(t_vals) + 1.0 / len(r_vals))
        # 中央値の漸近分散は平均の pi/2 倍。シナリオ内分散を下限として合算する
        def _median_var(vals: list[float]) -> float:
            if len(vals) < 2:
                return 0.0
            med = median(vals)
            mad = median([abs(v - med) for v in vals]) * 1.4826
            return (math.pi / 2.0) * mad * mad / len(vals)

        within_var = _median_var(t_vals) + _median_var(r_vals)
        diffs.append((median(t_vals) - median(r_vals), weight, within_var))
    if not diffs:
        return None
    total_w = sum(w for _, w, _ in diffs)
    mean_diff = sum(d * w for d, w, _ in diffs) / total_w
    ci = None
    if len(diffs) >= 2:
        k = len(diffs)
        # シナリオ間分散（不偏補正）とシナリオ内分散を、有効重みで合算
        between_var = sum(w * (d - mean_diff) ** 2 for d, w, _ in diffs) / total_w
        between_var *= k / (k - 1)
        weight_sq = sum((w / total_w) ** 2 for _, w, _ in diffs)
        within = sum((w / total_w) ** 2 * v for _, w, v in diffs)
        se = math.sqrt(between_var * weight_sq + within)
        t_crit = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228]
        crit = t_crit[k - 2] if k - 2 < len(t_crit) else 1.959964
        def _pct(x: float) -> float:
            return round(math.expm1(max(-20.0, min(20.0, x))) * 100.0, 2)

        ci = [_pct(mean_diff - crit * se), _pct(mean_diff + crit * se)]
    return {
        "diff_pct": round(math.expm1(max(-20.0, min(20.0, mean_diff))) * 100.0, 2),
        "ci95_pct": ci,
        "scenario_count": len(diffs),
    }


def _shoot_signal(
    current_runs: list[dict[str, Any]], events: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    run_day = {
        (type(r["run_id"]), r["run_id"]): r["day"]
        for r in current_runs
        if r.get("run_id") is not None and not isinstance(r.get("run_id"), bool)
        and isinstance(r.get("run_id"), (str, int))
    }
    overs: list[float] = []
    unders: list[float] = []
    seen_runs: set = set()
    seen_days: set = set()
    for e in events or []:
        if not isinstance(e, dict):
            continue
        rid = e.get("run_id")
        if rid is None or isinstance(rid, bool) or not isinstance(rid, (str, int)):
            continue
        key = (type(rid), rid)
        if key not in run_day:
            continue
        pair: list[float] = []
        for name in ("overshoot_ratio", "undershoot_ratio"):
            v = e.get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                pair = []
                break
            fv = float(v)
            if not math.isfinite(fv) or fv < 0:
                pair = []
                break
            pair.append(fv)
        if len(pair) != 2:
            continue
        overs.append(pair[0])
        unders.append(pair[1])
        seen_runs.add(key)
        seen_days.add(run_day[key])
    n = len(overs)
    signal: dict[str, Any] = {
        "event_count": n,
        "run_count": len(seen_runs),
        "day_count": len(seen_days),
        "overshoot_ratio": round(median(overs), 3) if overs else None,
        "undershoot_ratio": round(median(unders), 3) if unders else None,
        "direction": None,
        "fact": None,
        "explanation": None,
    }
    if n < MIN_EVENTS_FOR_SIGNAL or len(seen_runs) < 3 or len(seen_days) < 2:
        signal["explanation"] = (
            f"オーバー/アンダーシュート判定には現在感度のイベント{MIN_EVENTS_FOR_SIGNAL}件以上・"
            f"3ラン以上・2日分以上が必要です（現在{n}件・{len(seen_runs)}ラン・{len(seen_days)}日分）。"
        )
        signal["fact"] = signal["explanation"]
        return signal
    over, under = median(overs), median(unders)
    fact = f"オーバーシュート中央値{over:.2f}／アンダーシュート中央値{under:.2f}（{n}イベント）。"
    signal["fact"] = fact
    if over >= SHOOT_SIGNAL_RATIO and over > under * 1.5:
        signal["direction"] = "lower_sensitivity"
        signal["explanation"] = fact + "止めきれていない仮説が立ちます。感度を下げる（cm/360を増やす）方向の候補を優先します。"
    elif under >= SHOOT_SIGNAL_RATIO and under > over * 1.5:
        signal["direction"] = "higher_sensitivity"
        signal["explanation"] = fact + "届いていない仮説が立ちます。感度を上げる（cm/360を減らす）方向の候補を優先します。"
    else:
        signal["explanation"] = fact + "方向を決めるほどの偏りはありません。"
    return signal


def _required_runs_per_condition(current_runs: list[dict[str, Any]]) -> tuple[int, Optional[str]]:
    """シナリオ内logスコアのばらつきから、差DETECTABLE_DIFF_PCT%を見る必要ラン数。

    判定は中央値差のため、平均差の式に pi/2 係数を掛ける。
    戻り値は (必要ラン数, 注記)。推定不能・上限到達時は注記で明示する。
    """
    by_scenario: dict[str, list[float]] = defaultdict(list)
    for r in current_runs:
        if r["scenario"]:
            by_scenario[r["scenario"]].append(math.log(r["score"]))
    residuals: list[float] = []
    for vals in by_scenario.values():
        if len(vals) >= MIN_SCENARIO_RUNS:
            med = median(vals)
            residuals.extend(v - med for v in vals)
    if len(residuals) < 10:
        return 40, "ばらつきを推定できるデータが不足しているため、必要ラン数は仮の40ランです。"
    mad = median([abs(v - median(residuals)) for v in residuals]) * 1.4826
    if mad <= 0:
        return 20, None
    effect = math.log1p(DETECTABLE_DIFF_PCT / 100.0)
    n = (math.pi / 2.0) * 2.0 * (1.959964 + 0.841621) ** 2 * mad * mad / (effect * effect)
    if n > 200:
        return 200, (
            f"推定上の必要ラン数は約{math.ceil(n)}ランで上限200を超えています。"
            "200ランでは差3%の検出は保証できません。"
        )
    return int(max(20, math.ceil(n))), None


def compute_sensitivity_candidates(
    runs: Iterable[dict[str, Any]],
    events: Iterable[dict[str, Any]] = (),
    default_dpi: Optional[float] = None,
) -> dict[str, Any]:
    """感度履歴から次に試す候補を返す（純粋関数）。最適値は断定しない。"""
    parsed, unknown_count = _parse_runs(runs, default_dpi)
    base: dict[str, Any] = {
        "status": "insufficient",
        "current": None,
        "history": [],
        "shoot_signal": None,
        "candidates": [],
        "ab_test": None,
        "unknown_sensitivity_runs": unknown_count,
        "criteria": {
            "min_current_runs": MIN_CURRENT_RUNS,
            "min_current_days": MIN_CURRENT_DAYS,
            "min_history_runs": MIN_HISTORY_RUNS,
            "min_history_days": MIN_HISTORY_DAYS,
            "detectable_diff_pct": DETECTABLE_DIFF_PCT,
        },
        "note": (
            "観察データでは感度の因果は言えません。候補は「次にA/Bで試す値」であり最適値の断定ではありません。"
            "感度変更直後は慣れの影響が混ざるため、判定はABBA順序で日を分けて行ってください。"
        ),
        "explanation": None,
    }
    if not parsed:
        base["explanation"] = (
            "感度（cm/360）を判別できるランがありません。KovaaK's CSVの感度表記が換算できる形式か、"
            "設定のDPIを確認してください。"
        )
        return base

    clusters = _cluster(parsed)
    latest_day = max(c["last_day"] for c in clusters)
    # 現在感度 = 直近20ランで最も多く使った感度（感度変更に追従。同点は新しい方）
    run_cluster = {id(r): c for c in clusters for r in c["runs"]}
    recent20 = sorted(parsed, key=lambda r: r["ts_ms"])[-20:]
    counts: dict[int, int] = defaultdict(int)
    for r in recent20:
        counts[id(run_cluster[id(r)])] += 1
    current = max(
        clusters,
        key=lambda c: (counts.get(id(c), 0), max(r["ts_ms"] for r in c["runs"])),
    )
    # 現在感度の集計は直近90日に限る（古い同一感度データで判定を通さない）
    current_runs = [r for r in current["runs"] if (latest_day - r["day"]).days <= 89]
    current_day_count = len({r["day"] for r in current_runs})
    base["current"] = {
        "cm360": round(current["cm360"], 2),
        "valorant_sens": (
            round(current["valorant_sens"], 4) if current["valorant_sens"] is not None else None
        ),
        "run_count": len(current_runs),
        "day_count": current_day_count,
        "first_day": current["first_day"].isoformat(),
        "last_day": current["last_day"].isoformat(),
        "scenario_count": len(current["scenarios"]),
    }

    history_rows = []
    for c in clusters:
        if c is current:
            continue
        sufficient = c["run_count"] >= MIN_HISTORY_RUNS and c["day_count"] >= MIN_HISTORY_DAYS
        diff = _adjusted_diff(c, current) if sufficient else None
        history_rows.append(
            {
                "cm360": round(c["cm360"], 2),
                "delta_pct_vs_current": round((c["cm360"] / current["cm360"] - 1.0) * 100.0, 1),
                "run_count": c["run_count"],
                "day_count": c["day_count"],
                "first_day": c["first_day"].isoformat(),
                "last_day": c["last_day"].isoformat(),
                "sufficient": sufficient,
                "adjusted_diff_pct": diff["diff_pct"] if diff else None,
                "adjusted_ci95_pct": diff["ci95_pct"] if diff else None,
                "compared_scenarios": diff["scenario_count"] if diff else 0,
                "_cluster": c,
                "_diff": diff,
            }
        )
    history_rows.sort(key=lambda h: abs(h["delta_pct_vs_current"]))
    base["history"] = [
        {k: v for k, v in h.items() if not k.startswith("_")} for h in history_rows
    ]

    if len(current_runs) < MIN_CURRENT_RUNS or current_day_count < MIN_CURRENT_DAYS:
        base["explanation"] = (
            f"現在感度（{current['cm360']:.2f} cm/360）の直近90日のデータが不足しています"
            f"（{len(current_runs)}ラン・{current_day_count}日分）。"
            f"候補提示には{MIN_CURRENT_RUNS}ラン以上・{MIN_CURRENT_DAYS}日分以上が必要です。"
            "感度を変えた直後なら、まず現在感度でデータを貯めてください。"
        )
        return base

    signal = _shoot_signal(current_runs, events)
    base["shoot_signal"] = signal

    # 履歴信号: 十分なデータのある他感度が、シナリオ調整済みで明確に上回る場合
    history_direction: Optional[str] = None
    history_reason: Optional[str] = None
    matched: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for h in history_rows:
        diff = h["_diff"]
        if not diff or diff["ci95_pct"] is None:
            continue
        if diff["diff_pct"] >= HISTORY_EFFECT_PCT and diff["ci95_pct"][0] > 0:
            d = (
                "lower_sensitivity"
                if h["_cluster"]["cm360"] > current["cm360"]
                else "higher_sensitivity"
            )
            if d not in matched:
                matched[d] = (h, diff)
    if len(matched) == 1:
        history_direction, (h, diff) = next(iter(matched.items()))
        history_reason = (
            f"履歴上の{h['cm360']:.2f} cm/360（現在比{h['delta_pct_vs_current']:+.1f}%、"
            f"{h['run_count']}ラン・{h['day_count']}日分）はシナリオ調整済みスコアが"
            f"現在感度より{diff['diff_pct']:+.1f}%（95%区間[{diff['ci95_pct'][0]:+.1f}, {diff['ci95_pct'][1]:+.1f}]）でした。"
            "時期・上達の交絡がある観察値なので、A/Bで確かめる価値があるという意味です。"
        )
    elif len(matched) > 1:
        history_reason = "履歴上は両方向の感度で現在より高い観察値があり、方向は決められません。"

    direction = signal["direction"] or history_direction
    if signal["direction"] and history_direction and signal["direction"] != history_direction:
        direction = None
        base["explanation"] = (
            "オーバー/アンダーシュート信号と感度履歴の信号が逆方向のため、方向は決めず両方向の候補を出します。"
        )

    required, required_note = _required_runs_per_condition(current_runs)
    top_scenarios = sorted(
        ((sum(1 for r in current_runs if r["scenario"] == s), s) for s in current["scenarios"]),
        reverse=True,
    )[:3]
    ab_scenarios = [s for _, s in top_scenarios]

    def candidate(step_pct: float, sign: int, priority: str, reason: str) -> dict[str, Any]:
        cm = current["cm360"] * (1.0 + sign * step_pct / 100.0)
        vs = None
        if current["valorant_sens"] is not None and current.get("valorant_cm360"):
            vs = round(current["valorant_sens"] * current["valorant_cm360"] / cm, 4)
        return {
            "cm360": round(cm, 2),
            "delta_pct": round(sign * step_pct, 1),
            "direction": "lower_sensitivity" if sign > 0 else "higher_sensitivity",
            "valorant_sens": vs,
            "priority": priority,
            "reason": reason,
            "expected_change": (
                "一般には止めやすさ（オーバーシュート減）が期待される一方、大きな振り向きに必要な手元移動量が増える傾向があります（実際の変化はA/Bで確認してください）。"
                if sign > 0
                else "一般には大きな振り向きに必要な手元移動量が減る一方、止めにくさ（オーバーシュート増）が出やすくなる傾向があります（実際の変化はA/Bで確認してください）。"
            ),
            "ab_condition": {
                "condition_a_cm360": round(current["cm360"], 2),
                "condition_b_cm360": round(cm, 2),
                "order": "ABBA（日ごとにA→B→B→Aを繰り返す）",
                "scenarios": ab_scenarios,
                "min_runs_per_condition": required,
                "min_days": 4,
                "judge": (
                    f"提示シナリオ群で条件ごとに合計{required}ラン以上（各シナリオ同数ずつ）・合計4日以上集め、"
                    f"シナリオ調整済みスコア差が{DETECTABLE_DIFF_PCT:.0f}%以上で区間が0を跨がなければ採用を検討。"
                    "差が小さい場合は慣れている現在感度を維持する方が無難です。"
                ),
            },
        }

    candidates: list[dict[str, Any]] = []
    if direction:
        sign = 1 if direction == "lower_sensitivity" else -1
        reasons = [r for r in (signal["explanation"] if signal["direction"] == direction else None,
                               history_reason if history_direction == direction else None) if r]
        reason = " ".join(reasons)
        candidates.append(candidate(CANDIDATE_STEPS_PCT[0], sign, "primary", reason))
        candidates.append(candidate(
            CANDIDATE_STEPS_PCT[1], sign, "exploratory",
            f"方向が合っていた場合の探索用です。まず{sign * CANDIDATE_STEPS_PCT[0]:+.0f}%側のA/B結果を見てから試してください。",
        ))
        base["status"] = "ready"
        if not base["explanation"]:
            base["explanation"] = (
                f"現在感度{current['cm360']:.2f} cm/360に対して、"
                f"{'感度を下げる' if sign > 0 else '感度を上げる'}方向の候補を優先します（仮説であり最適値の断定ではありません）。"
            )
    else:
        reason_parts = [signal.get("fact") or signal["explanation"]]
        if history_reason:
            reason_parts.append(history_reason)
        if not history_rows or all(not h["sufficient"] for h in history_rows):
            reason_parts.append(
                f"比較できる感度履歴が不足しています（他感度で{MIN_HISTORY_RUNS}ラン以上・{MIN_HISTORY_DAYS}日分以上あると履歴比較ができます）。"
            )
        reason = " ".join(p for p in reason_parts if p)
        for sign in (1, -1):
            candidates.append(candidate(CANDIDATE_STEPS_PCT[0], sign, "exploratory", reason))
        base["status"] = "exploratory"
        if not base["explanation"]:
            base["explanation"] = (
                f"現在感度{current['cm360']:.2f} cm/360から方向を決める根拠が弱いため、"
                "両方向±5%を探索候補として出します。変える必要があるという意味ではありません。"
            )

    base["candidates"] = candidates
    base["ab_test"] = {
        "condition_a_cm360": round(current["cm360"], 2),
        "candidate_cm360": [c["cm360"] for c in candidates],
        "order": "ABBA（日ごとにA→B→B→Aを繰り返す）",
        "scenarios": ab_scenarios,
        "min_runs_per_condition": required,
        "min_days": 4,
        "detectable_diff_pct": DETECTABLE_DIFF_PCT,
        "required_runs_note": required_note,
    }
    return base
