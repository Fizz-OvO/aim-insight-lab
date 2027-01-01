"""9つのコア指標算出および統一イベント変換エンジン"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from aim_analyzer.analysis.segmentation import AimSegment, segment_raw_input
from aim_analyzer.config import ANALYSIS_PARAMS
from aim_analyzer.models import (
    ConditionTags,
    EventContext,
    EventMeta,
    EventOutcome,
    InputMetrics,
    UnifiedAimEvent,
)
from aim_analyzer.parsers.kovaaks import KovaaksParsedRun
from aim_analyzer.parsers.sensitivity import has_sensitivity_info, to_cm360
from aim_analyzer.parsers.valorant_video import infer_movement_context_at_shot

# 8方向セクター名（反時計回り：E=0°, NE=45°, N=90°, ...）
SECTORS_8 = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def angle_to_sector_8(deg: float) -> str:
    """角度（-180〜180度、右=0°, 上=90°）を8方位セクターに変換する。"""
    normalized = (deg + 360.0) % 360.0
    idx = int(((normalized + 22.5) % 360.0) // 45.0)
    return SECTORS_8[idx]


def compute_deg_per_count(
    cm_per_360: Optional[float],
    dpi: Optional[int],
) -> Optional[float]:
    """感度（cm/360）と DPI から 1 Raw Input カウントあたりの角度（deg）を算出する。"""
    if not cm_per_360 or not dpi or cm_per_360 <= 0 or dpi <= 0:
        return None
    counts_per_cm = float(dpi) / 2.54
    return 360.0 / (float(cm_per_360) * counts_per_cm)


def extract_sensitivity_from_run(
    kovaaks_run: Optional[KovaaksParsedRun],
    default_cm_per_360: Optional[float] = None,
    default_dpi: Optional[int] = None,
) -> tuple[Optional[float], Optional[int]]:
    """KovaaK's CSV のサマリーから cm/360 と DPI を取得する。

    Sens Scale が Valorant 等でも cm/360 に換算する。感度情報があるのに
    換算できない場合は、設定既定値で黙って埋めず None（不明）を返す。
    感度情報自体がない場合のみ設定既定値を使う。
    """
    cm_val: Optional[float] = default_cm_per_360
    dpi_val: Optional[int] = default_dpi
    if kovaaks_run and kovaaks_run.summary_raw:
        s = kovaaks_run.summary_raw
        dpi_str = s.get("DPI")
        if dpi_str:
            try:
                d = int(float(dpi_str))
                if d > 0:
                    dpi_val = d
            except (TypeError, ValueError, OverflowError):
                pass
        converted = to_cm360(s, default_dpi=dpi_val)
        if converted is not None:
            cm_val = converted
        elif has_sensitivity_info(s):
            cm_val = None
    return cm_val, dpi_val


def compute_9_metrics(
    seg: AimSegment,
    params: dict[str, Any] | None = None,
    cm_per_360: Optional[float] = None,
    dpi: Optional[int] = None,
) -> tuple[InputMetrics, list[dict[str, Any]]]:
    """
    1つの AimSegment から9つのコア指標と、ダッシュボード描画用の間引き軌跡データを算出する。
    """
    cfg = {**ANALYSIS_PARAMS, **(params or {})}
    shot_idx = seg.shot_idx
    bal_idx = seg.ballistic_end_idx
    on_shot_win = int(cfg["on_shot_window_ms"])
    idle_v = float(cfg["idle_velocity_px_per_sec"])
    rev_stable_v = float(cfg["reversal_stable_velocity_px_per_sec"])

    # 始点〜射撃点までの配列
    x_pre = seg.x[: shot_idx + 1]
    y_pre = seg.y[: shot_idx + 1]
    vx_pre = seg.vx[: shot_idx + 1]
    vy_pre = seg.vy[: shot_idx + 1]
    sp_pre = seg.speed[: shot_idx + 1]

    # ------------------------------------------------------------------
    # 1. 直線率（Path Efficiency）
    # ------------------------------------------------------------------
    dx_total = float(x_pre[-1] - x_pre[0])
    dy_total = float(y_pre[-1] - y_pre[0])
    straight_dist = float(math.hypot(dx_total, dy_total))
    step_dists = np.hypot(np.diff(x_pre), np.diff(y_pre))
    total_dist = float(np.sum(step_dists))
    path_efficiency = min(1.0, straight_dist / total_dist) if total_dist > 1e-6 else 1.0

    # ------------------------------------------------------------------
    # 2. 方向角度・8方向セクター（画面Y軸は下向きなので -dy で数学座標系へ）
    # ------------------------------------------------------------------
    direction_deg = float(math.degrees(math.atan2(-dy_total, dx_total)))
    direction_sector = angle_to_sector_8(direction_deg)

    # ピーク速度
    peak_velocity = float(np.max(sp_pre)) if len(sp_pre) > 0 else 0.0

    # ------------------------------------------------------------------
    # 3. オーバー／アンダーシュート量と率
    # ------------------------------------------------------------------
    bal_dx = float(x_pre[bal_idx] - x_pre[0])
    bal_dy = float(y_pre[bal_idx] - y_pre[0])
    bal_dist = float(math.hypot(bal_dx, bal_dy))

    if bal_dist > 1e-6:
        ux, uy = bal_dx / bal_dist, bal_dy / bal_dist
    elif straight_dist > 1e-6:
        ux, uy = dx_total / straight_dist, dy_total / straight_dist
    else:
        ux, uy = 1.0, 0.0

    overshoot_px = 0.0
    undershoot_px = 0.0
    if shot_idx > bal_idx:
        # 初動終了点から射撃点までの純変位を初動主軸へ射影（往復量は reversal_count で別途評価）
        net_micro_dx = float(x_pre[shot_idx] - x_pre[bal_idx])
        net_micro_dy = float(y_pre[shot_idx] - y_pre[bal_idx])
        net_proj = net_micro_dx * ux + net_micro_dy * uy
        if net_proj < 0.0:
            overshoot_px = abs(net_proj)
        elif net_proj > 0.0:
            undershoot_px = net_proj

    denom_dist = max(bal_dist, straight_dist, 1.0)
    overshoot_ratio = overshoot_px / denom_dist
    undershoot_ratio = undershoot_px / denom_dist

    # ------------------------------------------------------------------
    # 4. 微調整時間 ＆ 往復回数（Reversal Count）
    # ------------------------------------------------------------------
    micro_correction_ms = float(max(0, shot_idx - bal_idx))
    reversal_count = 0
    reversal_indices: list[int] = []

    if shot_idx > bal_idx + 2:
        proj_v_micro = vx_pre[bal_idx : shot_idx + 1] * ux + vy_pre[bal_idx : shot_idx + 1] * uy
        # デッドゾーン（30 px/s）を超える有意な符号のみ抽出
        last_sign = 0
        for rel_i, pv in enumerate(proj_v_micro):
            if abs(pv) < 30.0:
                continue
            cur_sign = 1 if pv > 0 else -1
            if last_sign != 0 and cur_sign != last_sign:
                reversal_count += 1
                reversal_indices.append(bal_idx + rel_i)
            last_sign = cur_sign

    # ------------------------------------------------------------------
    # 5. 躍度（Jerk RMS）※視認性のため 10^4 px/s^3 単位で表現
    # ------------------------------------------------------------------
    j_mag = np.hypot(seg.jx[: shot_idx + 1], seg.jy[: shot_idx + 1])
    jerk_rms = float(np.sqrt(np.mean(j_mag**2))) / 10000.0 if len(j_mag) > 0 else 0.0

    # ------------------------------------------------------------------
    # 6. 射撃時ブレ（On-Shot Drift：射撃前後 ±25ms）
    #    - 静的ブレ: 射撃前後 ±25ms の総移動距離 (px)
    #    - 動的ブレ: 射撃直前 50ms の平均速度ベクトルに対する ±25ms 間の速度偏差 RMS
    # ------------------------------------------------------------------
    w_start = max(0, shot_idx - on_shot_win)
    w_end = min(len(seg.x) - 1, shot_idx + on_shot_win)
    if w_end > w_start:
        drift_dx_arr = np.diff(seg.x[w_start : w_end + 1])
        drift_dy_arr = np.diff(seg.y[w_start : w_end + 1])
        on_shot_drift_px = float(np.sum(np.hypot(drift_dx_arr, drift_dy_arr)))
        net_dx = float(seg.x[w_end] - seg.x[w_start])
        net_dy = float(seg.y[w_end] - seg.y[w_start])
        on_shot_drift_deg = float(math.degrees(math.atan2(-net_dy, net_dx)))

        # 動的シナリオ向け：射撃直前50msの平均速度ベクトルに対する ±25ms の速度偏差 RMS
        pre_start = max(0, shot_idx - 50)
        if shot_idx > pre_start:
            ref_vx = float(np.mean(seg.vx[pre_start : shot_idx + 1]))
            ref_vy = float(np.mean(seg.vy[pre_start : shot_idx + 1]))
            dvx = seg.vx[w_start : w_end + 1] - ref_vx
            dvy = seg.vy[w_start : w_end + 1] - ref_vy
            on_shot_drift_dynamic_px_s = float(np.sqrt(np.mean(dvx**2 + dvy**2)))
        else:
            on_shot_drift_dynamic_px_s = 0.0
    else:
        on_shot_drift_px = 0.0
        on_shot_drift_deg = 0.0
        on_shot_drift_dynamic_px_s = 0.0

    # ------------------------------------------------------------------
    # 7. 確認猶予（Confirm Time：減速収束〜射撃入力）
    # ------------------------------------------------------------------
    confirm_time_ms = 0.0
    for i in range(shot_idx, -1, -1):
        if sp_pre[i] <= idle_v:
            confirm_time_ms += 1.0
        else:
            break

    # ------------------------------------------------------------------
    # 8. 切り返し遅延（Reversal Latency）
    # ------------------------------------------------------------------
    # 全区間での主軸方向反転を検出し、反転から逆方向再加速が安定するまでの時間(ms)
    proj_v_all = vx_pre * ux + vy_pre * uy
    reversal_latencies: list[float] = []
    # 既知の反転点に加え、トラッキング等の大きな反転も探索
    cand_reversals = list(reversal_indices)
    if not cand_reversals and len(proj_v_all) > 10:
        last_s = 0
        for idx_i, pv in enumerate(proj_v_all):
            if abs(pv) < 60.0:
                continue
            s = 1 if pv > 0 else -1
            if last_s != 0 and s != last_s:
                cand_reversals.append(idx_i)
            last_s = s

    for rev_i in cand_reversals:
        target_sign = 1 if proj_v_all[rev_i] >= 0 else -1
        for j in range(rev_i + 1, min(len(proj_v_all), rev_i + 250)):
            if proj_v_all[j] * target_sign >= rev_stable_v:
                reversal_latencies.append(float(j - rev_i))
                break

    reversal_latency_ms: Optional[float] = (
        round(float(np.mean(reversal_latencies)), 2) if reversal_latencies else None
    )

    # ------------------------------------------------------------------
    # 9. 速度の安定度（Tracking Velocity SD）
    # ------------------------------------------------------------------
    # 移動中（速度 > idle_v）区間の速度標準偏差
    moving_speeds = sp_pre[sp_pre > idle_v]
    tracking_velocity_sd: Optional[float] = (
        round(float(np.std(moving_speeds)), 2) if len(moving_speeds) >= 5 else None
    )

    # 物理単位（deg）への正規化
    deg_per_count = compute_deg_per_count(cm_per_360, dpi)
    peak_velocity_deg = round(peak_velocity * deg_per_count, 2) if deg_per_count else None
    jerk_rms_deg = round(jerk_rms * deg_per_count, 2) if deg_per_count else None
    overshoot_deg = round(overshoot_px * deg_per_count, 3) if deg_per_count else None
    undershoot_deg = round(undershoot_px * deg_per_count, 3) if deg_per_count else None
    total_distance_deg = round(total_dist * deg_per_count, 3) if deg_per_count else None
    on_shot_drift_dynamic = (
        round(on_shot_drift_dynamic_px_s * deg_per_count, 2)
        if deg_per_count
        else round(on_shot_drift_dynamic_px_s, 2)
    )

    metrics = InputMetrics(
        path_efficiency=round(path_efficiency, 4),
        direction_deg=round(direction_deg, 2),
        direction_sector=direction_sector,
        peak_velocity=round(peak_velocity, 2),
        overshoot_px=round(overshoot_px, 2),
        undershoot_px=round(undershoot_px, 2),
        overshoot_ratio=round(overshoot_ratio, 4),
        undershoot_ratio=round(undershoot_ratio, 4),
        micro_correction_ms=round(micro_correction_ms, 2),
        reversal_count=int(reversal_count),
        jerk_rms=round(jerk_rms, 2),
        on_shot_drift_px=round(on_shot_drift_px, 2),
        on_shot_drift_deg=round(on_shot_drift_deg, 2),
        confirm_time_ms=round(confirm_time_ms, 2),
        reversal_latency_ms=reversal_latency_ms,
        tracking_velocity_sd=tracking_velocity_sd,
        total_distance_px=round(total_dist, 2),
        total_duration_ms=round(float(shot_idx), 2),
        cm_per_360=round(cm_per_360, 2) if cm_per_360 else None,
        dpi=dpi,
        peak_velocity_deg=peak_velocity_deg,
        jerk_rms_deg=jerk_rms_deg,
        overshoot_deg=overshoot_deg,
        undershoot_deg=undershoot_deg,
        total_distance_deg=total_distance_deg,
        on_shot_drift_dynamic=on_shot_drift_dynamic,
    )

    # 可視化用の軌跡サマリー（最大80点に間引き）
    n_pts = len(seg.t_ms)
    step = max(1, n_pts // 80)
    trajectory: list[dict[str, Any]] = []
    for i in range(0, n_pts, step):
        if i >= w_start and i <= w_end:
            phase = "confirm"
        elif i <= bal_idx:
            phase = "ballistic"
        else:
            phase = "micro"
        trajectory.append(
            {
                "t": int(seg.t_ms[i]),
                "x": round(float(seg.x[i]), 2),
                "y": round(float(seg.y[i]), 2),
                "v": round(float(seg.speed[i]), 1),
                "phase": phase,
            }
        )

    return metrics, trajectory


def detect_hold_fire_mode(
    raw_samples: list[dict[str, Any]],
    segments: list[AimSegment],
    fire_triggers: list[str] | None = None,
) -> bool:
    """
    Raw Input の射撃トリガー（LMB / SPACE 等）押下時間（ホールド率・平均押下長）とセグメント種別から、
    射撃キーを押しっぱなしにするシナリオ（トラッキング／スイッチ系）かどうかを自動判定する。
    """
    if segments and sum(1 for s in segments if s.is_tracking) / len(segments) >= 0.5:
        return True

    triggers = {t.upper() for t in (fire_triggers or ["LMB"])}
    fire_inputs = sorted(
        (
            s
            for s in raw_samples
            if (
                s.get("type") == "click"
                and (
                    (s.get("btn") == "left" and "LMB" in triggers)
                    or (s.get("btn") == "right" and "RMB" in triggers)
                )
            )
            or (
                s.get("type") == "key"
                and str(s.get("key", "")).upper() in triggers
            )
        ),
        key=lambda x: x.get("t", 0),
    )
    if not fire_inputs:
        return bool(segments)

    all_ts = [int(s.get("t", 0)) for s in raw_samples if s.get("t") is not None]
    total_span_ms = max(1, (max(all_ts) - min(all_ts))) if len(all_ts) >= 2 else 1

    hold_durations: list[int] = []
    down_t: Optional[int] = None
    for c in fire_inputs:
        st = c.get("state")
        t = int(c.get("t", 0))
        if st == "down" and down_t is None:
            down_t = t
        elif st == "up" and down_t is not None:
            hold_durations.append(max(0, t - down_t))
            down_t = None
    if down_t is not None and all_ts:
        hold_durations.append(max(0, max(all_ts) - down_t))

    if not hold_durations:
        return False

    total_hold_ms = sum(hold_durations)
    avg_hold_ms = total_hold_ms / len(hold_durations)
    hold_ratio = total_hold_ms / total_span_ms
    return hold_ratio >= 0.35 or avg_hold_ms >= 350.0


def build_unified_events(
    raw_samples: list[dict[str, Any]],
    session_id: str,
    session_start_ms: int,
    scenario: str,
    source: str = "aim_trainer",
    tags: Optional[ConditionTags] = None,
    kovaaks_run: Optional[KovaaksParsedRun] = None,
    fire_triggers: list[str] | None = None,
    smoothing_method: Optional[str] = None,
    default_cm_per_360: Optional[float] = None,
    default_dpi: Optional[int] = None,
) -> list[UnifiedAimEvent]:
    """
    Raw Input サンプル列と（任意の）KovaaK's ラン情報を突合し、
    統一スキーマ（UnifiedAimEvent）のリストを生成する。
    """
    from aim_analyzer.settings import load_settings

    settings = load_settings()
    triggers = fire_triggers or list(settings.get("fire_triggers") or ["LMB"])
    sm_method = smoothing_method or str(settings.get("smoothing_method") or "savgol")
    cm_default = (
        default_cm_per_360
        if default_cm_per_360 is not None
        else float(settings.get("default_cm_per_360") or 40.0)
    )
    dpi_default = (
        default_dpi
        if default_dpi is not None
        else int(settings.get("default_dpi") or 800)
    )

    segments = segment_raw_input(
        raw_samples,
        params={"smoothing_method": sm_method},
        fire_triggers=triggers,
    )
    if not segments:
        return []

    cm_per_360, dpi = extract_sensitivity_from_run(
        kovaaks_run, default_cm_per_360=cm_default, default_dpi=dpi_default
    )
    is_hold_fire = detect_hold_fire_mode(raw_samples, segments, fire_triggers=triggers)
    key_events = [s for s in raw_samples if s.get("type") == "key"]
    cond_tags = tags or ConditionTags()
    events: list[UnifiedAimEvent] = []

    # KovaaK's のキル行がある場合、linear_sum_assignment で総時間誤差最小の1対1割当を行う
    kill_rows = kovaaks_run.kill_rows if kovaaks_run else []
    kill_match_tol_sec = 0.6 if is_hold_fire else 0.25
    assigned_kill_by_seg: dict[int, int] = {}

    if kill_rows and segments and kovaaks_run is not None:
        from scipy.optimize import linear_sum_assignment

        first_k_sec = kill_rows[0].timestamp_sec
        base_offset = first_k_sec if first_k_sec > 3600.0 else 0.0
        n_seg = len(segments)
        n_kill = len(kill_rows)
        big_cost = 1e6
        cost_mat = np.full((n_seg, n_kill), big_cost, dtype=np.float64)
        for si, seg in enumerate(segments):
            rel_sec = (seg.shot_ts_ms - kovaaks_run.started_at_ms) / 1000.0
            for ki, kr in enumerate(kill_rows):
                diff = abs((kr.timestamp_sec - base_offset) - rel_sec)
                if diff <= kill_match_tol_sec:
                    cost_mat[si, ki] = diff
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for si, ki in zip(row_ind, col_ind):
            if cost_mat[si, ki] <= kill_match_tol_sec:
                assigned_kill_by_seg[int(si)] = int(ki)

    for idx, seg in enumerate(segments):
        metrics, trajectory = compute_9_metrics(
            seg, cm_per_360=cm_per_360, dpi=dpi
        )
        elapsed_min = max(0.0, (seg.shot_ts_ms - session_start_ms) / 60000.0)

        # キー入力から実戦コンテキスト（ストッピング・しゃがみ）を推定（キーがある場合のみ）
        mv_ctx = infer_movement_context_at_shot(key_events, seg.shot_ts_ms)

        # Outcome の紐付け
        hit: Optional[bool] = None
        event_accuracy: Optional[float] = None
        ttk_ms: Optional[float] = None
        run_score = kovaaks_run.score if kovaaks_run else None

        if kill_rows:
            best_ki = assigned_kill_by_seg.get(idx)
            if best_ki is not None:
                nearest = kill_rows[best_ki]
                event_accuracy = round(float(nearest.accuracy), 4)
                hit = nearest.accuracy >= 0.99 if nearest.shots > 0 else (nearest.hits > 0)
                ttk_ms = nearest.ttk_ms
            else:
                # タップ撃ちでキル時刻と一致しないショットはミスショットとして正確に反映
                if not is_hold_fire:
                    hit = False
                    event_accuracy = 0.0
                ttk_ms = None
        elif kovaaks_run and kovaaks_run.avg_ttk_ms:
            ttk_ms = kovaaks_run.avg_ttk_ms

        event_id = f"{session_id}_{seg.shot_ts_ms}_{idx:03d}"
        events.append(
            UnifiedAimEvent(
                event_id=event_id,
                source=source,
                meta=EventMeta(
                    session_id=session_id,
                    timestamp_ms=seg.shot_ts_ms,
                    elapsed_min=round(elapsed_min, 2),
                    tags=cond_tags,
                ),
                input_metrics=metrics,
                context=EventContext(
                    scenario=scenario,
                    is_hold_fire=is_hold_fire,
                    stopped_before_shot=mv_ctx["stopped_before_shot"],
                    crouched=mv_ctx["crouched"],
                    event_accuracy=event_accuracy,
                ),
                outcome=EventOutcome(
                    hit=hit,
                    ttk_ms=ttk_ms,
                    run_score=run_score,
                ),
                trajectory=trajectory,
            )
        )

    return events
