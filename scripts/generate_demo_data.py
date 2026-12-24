"""リアルな物理軌跡を持つデモデータ生成＆DB投入スクリプト"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path
from typing import Any

# プロジェクトルートをパスへ追加
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aim_analyzer.analysis.metrics import build_unified_events
from aim_analyzer.db import AimDatabase
from aim_analyzer.models import ConditionTags, RunRecord, SessionRecord
from aim_analyzer.parsers.kovaaks import KovaaksKillRow, KovaaksParsedRun


def _simulate_flick_raw_samples(
    start_ts_ms: int,
    angle_deg: float,
    distance_px: float,
    ballistic_ms: int,
    overshoot_px: float,
    micro_ms: int,
    confirm_ms: int,
    jitter_amp: float,
    on_shot_drift: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    """
    1回のフリック動作（初動→オーバー/アンダー微調整→静止確認→射撃±25ms）の
    1ms Raw Input サンプル列を物理的にシミュレートする。
    """
    rad = math.radians(angle_deg)
    ux = math.cos(rad)
    uy = -math.sin(rad)  # 画面Y軸下向き
    # 主軸に直交する法線ベクトル（ブレ・カーブ用）
    nx, ny = -uy, ux

    total_pre = ballistic_ms + micro_ms + confirm_ms
    total_len = total_pre + 35

    samples: list[dict[str, Any]] = []
    prev_x = 0.0
    prev_y = 0.0
    curve_amp = rng.uniform(-14.0, 14.0)

    for t in range(1, total_len):
        if t <= ballistic_ms:
            # 最小躍度（5次多項式）に近い初動カーブ
            u = t / max(1, ballistic_ms)
            s = (10 * u**3 - 15 * u**4 + 6 * u**5) * (distance_px + overshoot_px)
            lat = math.sin(math.pi * u) * curve_amp
        elif t <= ballistic_ms + micro_ms:
            # 微調整フェーズ（オーバーシュート分の引き戻し＋小さな振動）
            u = (t - ballistic_ms) / max(1, micro_ms)
            s = (distance_px + overshoot_px) - overshoot_px * u + math.sin(2 * math.pi * u) * (overshoot_px * 0.12)
            lat = (1.0 - u) * (curve_amp * 0.15)
        elif t <= total_pre:
            # 確認猶予フェーズ（ほぼ静止）
            s = distance_px
            lat = 0.0
        else:
            # 射撃直後の微小ブレ
            u = (t - total_pre) / 35.0
            s = distance_px + on_shot_drift * u
            lat = on_shot_drift * 0.4 * u

        # 力み（Jitter / Jerk）ノイズ
        jx = rng.gauss(0.0, jitter_amp)
        jy = rng.gauss(0.0, jitter_amp)

        cur_x = ux * s + nx * lat + jx
        cur_y = uy * s + ny * lat + jy

        # 射撃前後 ±25ms にドリフトを付加
        if abs(t - total_pre) <= 25:
            cur_x += rng.gauss(0.0, on_shot_drift * 0.04)
            cur_y += rng.gauss(0.0, on_shot_drift * 0.04)

        dx = cur_x - prev_x
        dy = cur_y - prev_y
        prev_x, prev_y = cur_x, cur_y

        samples.append(
            {
                "t": start_ts_ms + t,
                "type": "move",
                "dx": round(dx, 2),
                "dy": round(dy, 2),
            }
        )

    shot_ts = start_ts_ms + total_pre
    samples.append({"t": shot_ts, "type": "click", "btn": "left", "state": "down"})
    samples.append({"t": shot_ts + 18, "type": "click", "btn": "left", "state": "up"})
    return samples, shot_ts + 40


def populate_demo_database(
    db: AimDatabase | None = None,
    clear_existing: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """
    好調セッション・通常セッション・疲労セッションの3セッション（計12ラン・約240イベント）を
    生成して分析パイプライン経由でDBへ投入する。
    """
    rng = random.Random(seed)
    database = db or AimDatabase()
    if clear_existing:
        database.clear_all()

    base_epoch_ms = int(time.time() * 1000) - 3 * 3600 * 1000
    scenario = "1wall 6targets small"

    session_specs = [
        {
            "session_id": "sess_demo_good",
            "offset_ms": 0,
            "tags": ConditionTags(
                eye_fatigue=1, hand_feel="light", warmup=True, focus_tag="flow", note="絶好調・手首が軽い"
            ),
            "runs": [
                {"elapsed_min": 3.0, "score": 124.5, "fatigue": 0.0},
                {"elapsed_min": 12.0, "score": 128.0, "fatigue": 0.1},
                {"elapsed_min": 22.0, "score": 122.0, "fatigue": 0.25},
                {"elapsed_min": 33.0, "score": 116.5, "fatigue": 0.55},
            ],
        },
        {
            "session_id": "sess_demo_normal",
            "offset_ms": 3600 * 1000,
            "tags": ConditionTags(
                eye_fatigue=3, hand_feel="normal", warmup=True, focus_tag="normal", note="通常の練習セッション"
            ),
            "runs": [
                {"elapsed_min": 4.0, "score": 114.0, "fatigue": 0.25},
                {"elapsed_min": 15.0, "score": 115.5, "fatigue": 0.35},
                {"elapsed_min": 26.0, "score": 107.0, "fatigue": 0.70},
                {"elapsed_min": 36.0, "score": 101.5, "fatigue": 1.00},
            ],
        },
        {
            "session_id": "sess_demo_tired",
            "offset_ms": 7200 * 1000,
            "tags": ConditionTags(
                eye_fatigue=5, hand_feel="heavy", warmup=False, focus_tag="tense", note="眼精疲労あり・ウォームアップなし"
            ),
            "runs": [
                {"elapsed_min": 5.0, "score": 103.0, "fatigue": 0.65},
                {"elapsed_min": 16.0, "score": 100.5, "fatigue": 0.85},
                {"elapsed_min": 27.0, "score": 94.0, "fatigue": 1.15},
                {"elapsed_min": 38.0, "score": 89.5, "fatigue": 1.45},
            ],
        },
    ]

    total_runs = 0
    total_events = 0
    angles_pool = [0, 45, 90, 135, 180, -135, -90, -45]

    for s_spec in session_specs:
        sess_start = base_epoch_ms + s_spec["offset_ms"]
        tags: ConditionTags = s_spec["tags"]
        database.upsert_session(
            SessionRecord(
                session_id=s_spec["session_id"],
                source="aim_trainer",
                app_name="kovaaks",
                started_at_ms=sess_start,
                ended_at_ms=sess_start + 45 * 60 * 1000,
                tags=tags,
            )
        )

        for r_idx, r_spec in enumerate(s_spec["runs"]):
            run_start = int(sess_start + r_spec["elapsed_min"] * 60 * 1000)
            fat = r_spec["fatigue"]
            score = r_spec["score"]

            raw_samples: list[dict[str, Any]] = []
            kill_rows: list[KovaaksKillRow] = []
            cursor_ts = run_start + 500

            for ev_i in range(20):
                base_angle = angles_pool[ev_i % len(angles_pool)] + rng.uniform(-12, 12)
                dist = rng.uniform(160.0, 340.0)
                # 右上（NE: 45度付近）でオーバーシュートしやすい個人の癖を再現
                ne_bias = 1.75 if (20 <= base_angle <= 70) else 1.0

                overshoot = max(0.0, (12.0 + 26.0 * fat) * ne_bias + rng.gauss(0, 5.0))
                micro_ms = int(max(25, 45 + 65 * fat + rng.gauss(0, 10)))
                confirm_ms = int(max(8, 22 + 18 * fat + rng.gauss(0, 6)))
                jitter = 0.25 + 0.95 * fat
                drift = 0.9 + 3.2 * fat

                flick_samples, next_ts = _simulate_flick_raw_samples(
                    start_ts_ms=cursor_ts,
                    angle_deg=base_angle,
                    distance_px=dist,
                    ballistic_ms=int(rng.uniform(115, 165)),
                    overshoot_px=overshoot,
                    micro_ms=micro_ms,
                    confirm_ms=confirm_ms,
                    jitter_amp=jitter,
                    on_shot_drift=drift,
                    rng=rng,
                )
                raw_samples.extend(flick_samples)
                shot_ts = next_ts - 40
                hit_prob = max(0.45, 0.94 - 0.24 * fat)
                is_hit = rng.random() < hit_prob
                kill_rows.append(
                    KovaaksKillRow(
                        kill_num=ev_i + 1,
                        timestamp_sec=round((shot_ts - run_start) / 1000.0, 3),
                        bot="target",
                        weapon="pistol",
                        ttk_ms=round(260 + 140 * fat + rng.uniform(-20, 20), 1),
                        shots=1,
                        hits=1 if is_hit else 0,
                        accuracy=1.0 if is_hit else 0.0,
                    )
                )
                cursor_ts = next_ts + int(rng.uniform(180, 320))

            run_id = f"{s_spec['session_id']}_run_{r_idx + 1}"
            parsed_run = KovaaksParsedRun(
                run_id=run_id,
                scenario=scenario,
                started_at_ms=run_start,
                duration_sec=60.0,
                score=score,
                kills=sum(k.hits for k in kill_rows),
                accuracy=round(sum(k.hits for k in kill_rows) / max(1, len(kill_rows)), 4),
                avg_ttk_ms=round(sum(k.ttk_ms for k in kill_rows) / max(1, len(kill_rows)), 2),
                csv_path=f"demo/{run_id}.csv",
                kill_rows=kill_rows,
            )
            database.upsert_run(parsed_run.to_run_record(s_spec["session_id"]))
            total_runs += 1

            events = build_unified_events(
                raw_samples=raw_samples,
                session_id=s_spec["session_id"],
                session_start_ms=sess_start,
                scenario=scenario,
                source="aim_trainer",
                tags=tags,
                kovaaks_run=parsed_run,
            )
            total_events += database.insert_events(events, run_id=run_id)

    database.recompute_percentiles(scenario)
    return {
        "sessions": len(session_specs),
        "runs": total_runs,
        "events": total_events,
        "scenario": scenario,
    }


if __name__ == "__main__":
    info = populate_demo_database(clear_existing=True)
    print("デモデータ生成完了:", info)
