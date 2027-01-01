"""分析エンジン・KovaaK'sパーサー・好調要因特定・崩れ検知の自動テスト"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aim_analyzer.analysis.factor_finder import (
    compute_8dir_bias,
    compute_fatigue_leading_indicators,
    compute_good_vs_bad_factors,
    compute_summary_metrics,
)
from aim_analyzer.analysis.insights import (
    classify_aim_category,
    compute_daily_diagnosis,
    compute_latest_run_comparison,
    compute_next_play_advice,
    compute_settings_comparison,
)
from aim_analyzer.analysis.metrics import (
    angle_to_sector_8,
    compute_9_metrics,
    extract_sensitivity_from_run,
)
from aim_analyzer.analysis.benchmark import (
    compute_benchmarks,
    load_benchmark_tables,
    validate_table,
)
from aim_analyzer.analysis.progress import compute_progress
from aim_analyzer.parsers.kovaaks import KovaaksParsedRun
from aim_analyzer.parsers.sensitivity import to_cm360
from scripts.check_raw_interval import summarize_intervals_us
from aim_analyzer.analysis.segmentation import segment_raw_input
from aim_analyzer.db import AimDatabase
from aim_analyzer.parsers.kovaaks import parse_kovaaks_csv
from aim_analyzer.parsers.kovaaks_scanner import scan_kovaaks_stats_folder
from aim_analyzer.parsers.valorant_video import infer_movement_context_at_shot
from scripts.generate_demo_data import _simulate_flick_raw_samples, populate_demo_database


SAMPLE_KOVAAKS_CSV = """Kill #,Timestamp,Bot,Weapon,TTK,Shots,Hits,Accuracy,Damage Done,Damage Possible,Efficiency,Cheated
1,00:00:01.250,target,pistol,0.340s,1,1,1.0,100,100,1.0,0
2,00:00:02.100,target,pistol,0.410s,2,1,0.5,100,200,0.5,0

Kills:,2
Deaths:,0
Fight Time:,60.000
Avg TTK:,0.375
Damage Done:,200.0
Damage Possible:,300.0
Score:,118.5
Scenario:,1wall 6targets small
"""


class TestAimAnalyzer(unittest.TestCase):
    def test_angle_to_sector_8(self) -> None:
        self.assertEqual(angle_to_sector_8(0.0), "E")
        self.assertEqual(angle_to_sector_8(45.0), "NE")
        self.assertEqual(angle_to_sector_8(90.0), "N")
        self.assertEqual(angle_to_sector_8(180.0), "W")
        self.assertEqual(angle_to_sector_8(-90.0), "S")

    def test_parse_kovaaks_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "1wall 6targets small - Challenge - 2026.12.24-16.05.12 Stats.csv"
            csv_path.write_text(SAMPLE_KOVAAKS_CSV, encoding="utf-8")
            parsed = parse_kovaaks_csv(csv_path)
            self.assertEqual(parsed.scenario, "1wall 6targets small")
            self.assertAlmostEqual(parsed.score, 118.5)
            self.assertEqual(parsed.kills, 2)
            self.assertEqual(len(parsed.kill_rows), 2)
            self.assertAlmostEqual(parsed.avg_ttk_ms or 0.0, 375.0)
            self.assertAlmostEqual(parsed.accuracy or 0.0, 0.6667, places=3)

            # UTF-16 LE (BOM付き・全角文字入り) の実 KovaaK's 形式も正しく読めること
            utf16_path = Path(tmpdir) / "IRIS Popswitch Easy - Challenge - 2026.12.22-22.02.25 Stats.csv"
            utf16_content = (
                SAMPLE_KOVAAKS_CSV
                + "Hit Count:,727\nMiss Count:,327\nCrosshair:,dot3×3.png\n"
            )
            utf16_path.write_bytes(utf16_content.encode("utf-16"))
            parsed_u16 = parse_kovaaks_csv(utf16_path)
            self.assertEqual(parsed_u16.scenario, "1wall 6targets small")
            self.assertAlmostEqual(parsed_u16.score, 118.5)
            self.assertEqual(parsed_u16.kills, 2)

    def test_movement_context_inference(self) -> None:
        keys = [
            {"t": 1000, "type": "key", "key": "A", "state": "down"},
            {"t": 1200, "type": "key", "key": "A", "state": "up"},
            {"t": 1210, "type": "key", "key": "LCTRL", "state": "down"},
        ]
        ctx = infer_movement_context_at_shot(keys, shot_ts_ms=1260)
        self.assertTrue(ctx["stopped_before_shot"])
        self.assertTrue(ctx["crouched"])

    def test_full_pipeline_and_factor_finder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "test.db")
            info = populate_demo_database(db=db, clear_existing=True, seed=123)
            self.assertGreaterEqual(info["events"], 100)

            events = db.query_events()
            summary = compute_summary_metrics(events)
            self.assertEqual(summary["event_count"], len(events))
            self.assertIsNotNone(summary["metrics"]["path_efficiency"]["mean"])
            self.assertIsNotNone(summary["metrics"]["jerk_rms"]["mean"])

            # 8方向バイアス：NE方向に意図的なオーバーシュート癖が入っていることを検証
            bias = compute_8dir_bias(events)
            ne_row = next(s for s in bias["sectors"] if s["sector"] == "NE")
            w_row = next(s for s in bias["sectors"] if s["sector"] == "W")
            self.assertGreater(ne_row["overshoot_rate_pct"], w_row["overshoot_rate_pct"])

            # 好調要因特定（Cohen's d）：明確な効果量が検出されること
            gvb = compute_good_vs_bad_factors(events)
            self.assertTrue(gvb["ready"])
            self.assertGreater(len(gvb["ranking"]), 5)
            self.assertGreater(gvb["ranking"][0]["abs_d"], 0.5)

            # 崩れ検知（先行指標）：バケットとコンディションクロス集計が生成されること
            fatigue = compute_fatigue_leading_indicators(events)
            self.assertTrue(fatigue["ready"])
            self.assertGreaterEqual(len(fatigue["buckets"]), 3)
            self.assertIn("hand_feel", fatigue["condition_breakdown"])

    def test_kovaaks_stats_folder_incremental_scan_and_raw_match(self) -> None:
        import json
        import random
        from datetime import datetime

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stats_dir = tmp / "stats"
            raw_dir = tmp / "raw_logs"
            stats_dir.mkdir()
            raw_dir.mkdir()
            db = AimDatabase(tmp / "scan_test.db")

            # 1) 過去CSVを2件配置して初回スキャン
            csv1 = stats_dir / "1wall 6targets small - Challenge - 2026.12.24-15.00.00 Stats.csv"
            csv2 = stats_dir / "1wall 6targets small - Challenge - 2026.12.24-15.05.00 Stats.csv"
            csv1.write_text(SAMPLE_KOVAAKS_CSV, encoding="utf-8")
            csv2.write_text(SAMPLE_KOVAAKS_CSV.replace("118.5", "126.0"), encoding="utf-8")

            res1 = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir)
            self.assertEqual(res1.total_csv_found, 2)
            self.assertEqual(res1.imported_runs, 2)
            self.assertEqual(res1.skipped_existing, 0)

            # 2) 再スキャンで重複スキップされること
            res2 = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir)
            self.assertEqual(res2.imported_runs, 0)
            self.assertEqual(res2.skipped_existing, 2)

            # 3) 同時刻の Raw Input JSONL と新規CSVを配置して再スキャン → 自動突合
            run_end_dt = datetime.now().replace(microsecond=0)
            run_start_ms = int(run_end_dt.timestamp() * 1000) - 60_000
            rng = random.Random(7)
            samples, _ = _simulate_flick_raw_samples(
                start_ts_ms=run_start_ms + 800,
                angle_deg=30.0,
                distance_px=240.0,
                ballistic_ms=130,
                overshoot_px=15.0,
                micro_ms=60,
                confirm_ms=20,
                jitter_amp=0.3,
                on_shot_drift=1.2,
                rng=rng,
            )
            raw_file = raw_dir / "raw_match.jsonl"
            raw_file.write_text(
                "\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8"
            )
            dt_tag = run_end_dt.strftime("%Y.%m.%d-%H.%M.%S")
            csv3 = stats_dir / f"1wall 6targets small - Challenge - {dt_tag} Stats.csv"
            csv3.write_text(SAMPLE_KOVAAKS_CSV.replace("118.5", "131.0"), encoding="utf-8")

            res3 = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir)
            self.assertEqual(res3.imported_runs, 1)
            self.assertEqual(res3.skipped_existing, 2)
            self.assertEqual(res3.matched_raw_runs, 1)
            self.assertGreaterEqual(res3.inserted_events, 1)

            # シナリオ集計に3ランすべて反映されていること
            scenarios = db.list_scenarios()
            self.assertEqual(scenarios[0]["run_count"], 3)

    def test_insights_latest_comparison_diagnosis_and_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "ins_test.db")
            populate_demo_database(db=db, clear_existing=True, seed=99)
            runs = db.list_runs(limit=100)
            events = db.query_events(limit=5000)

            comp = compute_latest_run_comparison(runs, events)
            self.assertTrue(comp["ready"])
            self.assertIsNotNone(comp["score"]["past_avg"])
            self.assertGreater(len(comp["metric_diffs"]), 0)

            diag = compute_daily_diagnosis(runs, events)
            self.assertTrue(diag["ready"])
            self.assertTrue(bool(diag["badge"]))

            adv = compute_next_play_advice(comp, events)
            self.assertGreaterEqual(len(adv), 1)

            # 設定別比較の動作確認
            runs[0]["extra"] = {
                "summary": {
                    "Horiz Sens": "40.0",
                    "Sens Scale": "cm/360",
                    "DPI": "800",
                    "FOV": "103.0",
                    "Crosshair": "dot3x3.png",
                }
            }
            sc = compute_settings_comparison(runs, events)
            self.assertEqual(len(sc["sensitivity"]), 1)
            self.assertEqual(len(sc["fov"]), 1)
            self.assertEqual(len(sc["crosshair"]), 1)

            # 3カテゴリ自動仕分けの確認
            self.assertEqual(classify_aim_category("Smoothsphere Viscose"), "tracking")
            self.assertEqual(classify_aim_category("TSK - VSTP Soft"), "tracking")
            self.assertEqual(classify_aim_category("waldoTS Perfected Val"), "switching")
            self.assertEqual(classify_aim_category("IRIS SpeedSwitch Easy"), "switching")
            self.assertEqual(classify_aim_category("1w6ts reload v2 20% bigger"), "clicking")
            self.assertEqual(classify_aim_category("1wall 6targets small"), "clicking")

            # Tracking系シナリオではクリック系・フリック系フィードバックが出ないこと
            track_runs = [{**r, "scenario": "Smoothsphere Viscose"} for r in runs]
            track_events = [
                {
                    **e,
                    "scenario": "Smoothsphere Viscose",
                    "confirm_time_ms": 2.0,
                    "on_shot_drift_px": 15.0,
                    "overshoot_ratio": 0.6,
                    "tracking_velocity_sd": 950.0,
                    "context": {**(e.get("context") or {}), "is_hold_fire": True},
                }
                for e in events
            ]
            track_comp = compute_latest_run_comparison(track_runs, track_events)
            self.assertEqual(track_comp["aim_category"], "tracking")
            diff_keys = {m["key"] for m in track_comp["metric_diffs"]}
            self.assertNotIn("confirm_time_ms", diff_keys)
            self.assertNotIn("on_shot_drift_px", diff_keys)
            self.assertNotIn("overshoot_ratio", diff_keys)
            track_adv = compute_next_play_advice(track_comp, track_events)
            adv_tags = {a["tag"] for a in track_adv}
            self.assertNotIn("確認猶予", adv_tags)
            self.assertNotIn("射撃ブレ", adv_tags)
            self.assertNotIn("初動距離", adv_tags)

    def test_phase1_signal_processing_triggers_clipping_and_cohens_modes(self) -> None:
        import random
        from aim_analyzer.analysis.metrics import compute_deg_per_count
        from aim_analyzer.parsers.kovaaks import KovaaksParsedRun, match_raw_log_to_run

        # 1) 物理単位（cm/360 + DPI -> deg/count）の精度確認
        deg_per_cnt = compute_deg_per_count(cm_per_360=40.0, dpi=800)
        self.assertIsNotNone(deg_per_cnt)
        # 40cm = 40 * (800 / 2.54) counts = 12598.425 counts -> 360 deg
        self.assertAlmostEqual((deg_per_cnt or 0.0) * (40.0 * 800 / 2.54), 360.0, places=3)

        # 2) SPACE キー射撃トリガー＆OSキーリピート除外の確認
        rng = random.Random(11)
        samples, _ = _simulate_flick_raw_samples(
            start_ts_ms=10_000,
            angle_deg=20.0,
            distance_px=220.0,
            ballistic_ms=120,
            overshoot_px=10.0,
            micro_ms=50,
            confirm_ms=20,
            jitter_amp=0.3,
            on_shot_drift=1.5,
            rng=rng,
        )
        # LMBクリックをSPACEキー押下（＋リピートdown）に置換
        space_samples = [s for s in samples if s["type"] == "move"]
        shot_t = 10_000 + 190
        space_samples.extend([
            {"t": shot_t, "type": "key", "key": "SPACE", "state": "down"},
            {"t": shot_t + 5, "type": "key", "key": "SPACE", "state": "down"},  # リピートは無視されるべき
            {"t": shot_t + 20, "type": "key", "key": "SPACE", "state": "up"},
        ])
        segs_sg = segment_raw_input(space_samples, params={"smoothing_method": "savgol"}, fire_triggers=["SPACE"])
        segs_bt = segment_raw_input(space_samples, params={"smoothing_method": "butter"}, fire_triggers=["SPACE"])
        self.assertEqual(len(segs_sg), 1)
        self.assertEqual(len(segs_bt), 1)

        m_deg, _ = compute_9_metrics(segs_sg[0], cm_per_360=40.0, dpi=800)
        self.assertIsNotNone(m_deg.peak_velocity_deg)
        self.assertIsNotNone(m_deg.jerk_rms_deg)
        self.assertIsNotNone(m_deg.on_shot_drift_dynamic)

        # 3) ラン境界クリッピング（start+500ms 〜 end-500ms）
        dummy_run = KovaaksParsedRun(
            run_id="r_clip", scenario="test", started_at_ms=100_000,
            duration_sec=60.0, score=100.0, kills=10, accuracy=0.8,
            avg_ttk_ms=300.0, csv_path="",
        )
        raw_edge = [
            {"t": 100_100, "type": "move", "dx": 10, "dy": 0},  # 開始+100ms -> 除外
            {"t": 100_600, "type": "move", "dx": 10, "dy": 0},  # 有効
            {"t": 159_400, "type": "move", "dx": 10, "dy": 0},  # 有効
            {"t": 159_800, "type": "move", "dx": 10, "dy": 0},  # 終了-200ms -> 除外
        ]
        clipped = match_raw_log_to_run(raw_edge, dummy_run)
        self.assertEqual([s["t"] for s in clipped], [100_600, 159_400])

        # 4) Cohen's d モード切替（residual / recent_30d / recent_50）と方向閾値（n < 5 -> insufficient）
        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "p1_test.db")
            populate_demo_database(db=db, clear_existing=True, seed=55)
            evs = db.query_events(limit=5000)
            for mode in ("all", "recent_30d", "recent_50", "residual"):
                res = compute_good_vs_bad_factors(evs, mode=mode, unit_mode="deg")
                self.assertTrue(res["ready"])
                self.assertEqual(res["mode"], mode)
                self.assertIn("low_sample_warning", res)
            bias_th = compute_8dir_bias(evs[:6], num_bins=8, min_samples=5)
            self.assertTrue(all(s["insufficient"] for s in bias_th["sectors"]))

    def test_phase3_segments_auto_sessions_milestones_and_valorant_sync(self) -> None:
        from aim_analyzer.analysis.phase3 import (
            compute_auto_session_curve,
            compute_category_skill_profile,
            compute_in_run_segments,
        )
        from aim_analyzer.parsers.valorant_video import analyze_valorant_key_sync

        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "p3_test.db")
            populate_demo_database(db=db, clear_existing=True, seed=77)
            runs = db.list_runs(limit=100)
            evs = db.query_events(limit=5000)

            seg = compute_in_run_segments(runs, evs)
            self.assertTrue(seg["ready"])
            self.assertEqual(len(seg["segments"]), 3)

            auto_s = compute_auto_session_curve(runs, gap_minutes=30.0)
            self.assertTrue(auto_s["ready"])
            self.assertGreaterEqual(auto_s["session_count"], 2)

            prof = compute_category_skill_profile(runs, evs, granularity="weekly")
            self.assertTrue(prof["ready"])
            self.assertIn("clicking", prof["categories"])

            # マイルストーン CRUD
            db.upsert_milestone("ms_1", 1798000000000, "pad", "Artisan Zero")
            self.assertEqual(len(db.list_milestones()), 1)
            self.assertTrue(db.delete_milestone("ms_1"))
            self.assertEqual(len(db.list_milestones()), 0)

        # VALORANT WASD×射撃 / CTRL 同期ズレ解析テスト
        val_samples = [
            # バースト1: A離し(1000) -> 60ms後に初弾(1060) -> 50ms後にCTRL(1110) => 適正停止 & 即しゃがみ
            {"t": 900, "type": "key", "key": "A", "state": "down"},
            {"t": 1000, "type": "key", "key": "A", "state": "up"},
            {"t": 1060, "type": "click", "btn": "left", "state": "down"},
            {"t": 1110, "type": "key", "key": "LCTRL", "state": "down"},
            {"t": 1200, "type": "key", "key": "LCTRL", "state": "up"},
            # バースト2: D押下中(2000)に初弾(2100) => 走り撃ち
            {"t": 2000, "type": "key", "key": "D", "state": "down"},
            {"t": 2100, "type": "click", "btn": "left", "state": "down"},
            {"t": 2200, "type": "key", "key": "D", "state": "up"},
        ]
        sync = analyze_valorant_key_sync(val_samples)
        self.assertTrue(sync["ready"])
        self.assertEqual(sync["burst_count"], 2)
        self.assertAlmostEqual(sync["moving_shot_rate_pct"], 50.0)
        self.assertAlmostEqual(sync["optimal_stop_rate_pct"], 50.0)
        self.assertAlmostEqual(sync["instant_crouch_rate_pct"], 50.0)
        self.assertAlmostEqual(sync["median_stop_to_shot_ms"] or 0.0, 60.0)

    def test_heatmap_good_bad_radar_and_gzip_compression(self) -> None:
        import json
        from aim_analyzer.analysis.phase3 import compute_daily_heatmap
        from aim_analyzer.logger.raw_input import compress_old_raw_logs, load_raw_jsonl

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # gzip圧縮＆透過読み込みの検証
            raw_p = tmp / "sample.jsonl"
            orig = [{"t": 1000, "type": "move", "dx": 5, "dy": -3}] * 50
            raw_p.write_text("\n".join(json.dumps(x) for x in orig) + "\n", encoding="utf-8")
            res = compress_old_raw_logs(raw_dir=tmp)
            self.assertEqual(res["compressed_count"], 1)
            self.assertFalse(raw_p.exists())
            gz_p = tmp / "sample.jsonl.gz"
            self.assertTrue(gz_p.exists())
            loaded = load_raw_jsonl(gz_p)
            self.assertEqual(len(loaded), 50)

            # ヒートマップ＆好調vs不調レーダー
            db = AimDatabase(tmp / "hm_test.db")
            populate_demo_database(db=db, clear_existing=True, seed=31)
            runs = db.list_runs(limit=100)
            evs = db.query_events(limit=5000)
            hm = compute_daily_heatmap(runs, days=30)
            self.assertTrue(hm["ready"])
            self.assertEqual(len(hm["days"]), 30)
            self.assertGreaterEqual(hm["active_days"], 1)

            bias = compute_8dir_bias(evs, num_bins=8)
            self.assertTrue(bias["has_good_bad_split"])
            self.assertTrue(any(s["good_overshoot_pct"] is not None for s in bias["sectors"]))

    def test_handcam_zone_classification_and_tension_heatmap(self) -> None:
        from aim_analyzer.analysis.handcam_analysis import (
            attach_handcam_to_events,
            compute_handcam_analytics,
        )
        from aim_analyzer.logger.handcam import classify_hand_zone
        from aim_analyzer.models import (
            EventContext,
            EventMeta,
            EventOutcome,
            InputMetrics,
            UnifiedAimEvent,
        )

        # 5ゾーン分類の精度確認
        self.assertEqual(classify_hand_zone(0.5, 0.5, 0.5, 0.5, 0.14)[0], "home")
        self.assertEqual(classify_hand_zone(0.8, 0.5, 0.5, 0.5, 0.14)[0], "right")
        self.assertEqual(classify_hand_zone(0.2, 0.5, 0.5, 0.5, 0.14)[0], "left")
        self.assertEqual(classify_hand_zone(0.5, 0.2, 0.5, 0.5, 0.14)[0], "forward")
        self.assertEqual(classify_hand_zone(0.5, 0.8, 0.5, 0.5, 0.14)[0], "back")

        # 時刻突合＆5ゾーン比較＆2Dヒートマップ検証
        evs = [
            UnifiedAimEvent(
                event_id="e1",
                source="aim_trainer",
                meta=EventMeta(session_id="s1", timestamp_ms=10000, elapsed_min=1.0),
                input_metrics=InputMetrics(path_efficiency=0.95, jerk_rms=100.0, jerk_rms_deg=1200.0, on_shot_drift_px=1.5),
                context=EventContext(scenario="test"),
                outcome=EventOutcome(hit=True),
            ),
            UnifiedAimEvent(
                event_id="e2",
                source="aim_trainer",
                meta=EventMeta(session_id="s1", timestamp_ms=11000, elapsed_min=1.1),
                input_metrics=InputMetrics(path_efficiency=0.72, jerk_rms=240.0, jerk_rms_deg=3100.0, on_shot_drift_px=5.5),
                context=EventContext(scenario="test"),
                outcome=EventOutcome(hit=False),
            ),
        ]
        hc_samples = [
            # イベント1: 手首点が動かず手首角だけ15度回転 -> 手首メイン (wrist)
            {"t": 9850, "x": 0.48, "y": 0.50, "wx": 0.50, "wy": 0.40, "offset": 0.2, "zone": "home", "in_home": True, "tremor": 1.0, "wrist_deg": 0.0},
            {"t": 10020, "x": 0.50, "y": 0.50, "wx": 0.50, "wy": 0.40, "offset": 0.2, "zone": "home", "in_home": True, "tremor": 1.2, "wrist_deg": 18.0},
            # イベント2: 手首点が大きく移動し手首角はほぼ0度 -> 腕メイン (arm)
            {"t": 10820, "x": 0.62, "y": 0.48, "wx": 0.60, "wy": 0.38, "offset": 1.0, "zone": "right", "in_home": False, "tremor": 3.0, "wrist_deg": 2.0},
            {"t": 10980, "x": 0.82, "y": 0.48, "wx": 0.80, "wy": 0.38, "offset": 2.1, "zone": "right", "in_home": False, "tremor": 4.8, "wrist_deg": 3.0},
        ]
        matched = attach_handcam_to_events(evs, hc_samples)
        self.assertEqual(matched, 2)
        self.assertEqual(evs[0].context.hand_zone, "home")
        self.assertEqual(evs[0].context.aim_style, "wrist")
        self.assertEqual(evs[1].context.hand_zone, "right")
        self.assertEqual(evs[1].context.aim_style, "arm")

        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "hc_test.db")
            db.insert_events(evs, run_id="r1")
            db_evs = db.query_events()
            an = compute_handcam_analytics(db_evs)
            self.assertTrue(an["ready"])
            self.assertTrue(an["arm_vs_wrist"]["ready"])
            home_z = next(z for z in an["zones"] if z["zone"] == "home")
            off_z = next(z for z in an["zones"] if z["zone"] == "off_home")
            self.assertEqual(home_z["hit_rate_pct"], 100.0)
            self.assertEqual(off_z["hit_rate_pct"], 0.0)
            self.assertEqual(len(an["grid"]["cells"]), 2)

        # Raw Input 予測補完（カメラ完全ロスト時のデッドレコニング）検証
        import numpy as np
        from aim_analyzer.logger.handcam import HandCamTracker

        hc = HandCamTracker()
        hc._save_config = lambda: None
        hc._calibrated = True
        hc._cur_x, hc._cur_y = 0.5, 0.5
        # 2x2 アフィン行列を学習させる（+100 count -> +0.10 norm）
        for i in range(10):
            dx_r = 50.0 if i % 2 == 0 else -40.0
            dy_r = 30.0 if i % 3 == 0 else -20.0
            hc._fusion_pairs.append((dx_r, dy_r, dx_r * 0.001, dy_r * 0.001))
        hc._fit_affine_from_pairs()
        self.assertIsNotNone(hc._affine_mat)

        # カメラが真っ黒（未検出）でも Raw Input +120, -60 から予測位置へ移動すること
        hc.feed_raw_delta(120.0, -60.0)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        hc._track_frame(blank)
        st = hc.get_status()
        self.assertTrue(st["is_predicted"])
        self.assertAlmostEqual(st["current_x"], 0.62, places=2)
        self.assertAlmostEqual(st["current_y"], 0.44, places=2)

    def test_handcam_occlusion_raw_interpolation(self) -> None:
        """モニター裏などで手が未検出になった区間を Raw Input の2x2アフィン＋ブリッジ補正で補完できること。"""
        from aim_analyzer.analysis.handcam_analysis import attach_handcam_to_events
        from aim_analyzer.models import (
            EventContext,
            EventMeta,
            EventOutcome,
            InputMetrics,
            UnifiedAimEvent,
        )

        # 180°カメラ想定：プレイヤーが左（raw dx < 0）へ動かすとカメラ上では右（cam dx > 0）へ移動する
        # スケール: raw_dx * (-0.001) = cam_dx, raw_dy * (-0.001) = cam_dy
        raw_samples = []
        hc_samples = []
        cx, cy = 0.50, 0.50
        # 0..900ms: 検出できている区間（10フレーム分）で変換行列を学習
        for step in range(10):
            t = 1000 + step * 100
            hc_samples.append({
                "t": t, "detected": True, "x": round(cx, 4), "y": round(cy, 4),
                "home_x": 0.50, "home_y": 0.50, "home_radius": 0.08,
                "offset": 0.1, "zone": "home", "in_home": True,
            })
            rdx = 20.0 if step % 2 == 0 else -10.0
            rdy = 15.0 if step % 3 == 0 else -10.0
            raw_samples.append({"t": t + 50, "dx": rdx, "dy": rdy})
            cx += -0.001 * rdx
            cy += -0.001 * rdy

        # t=1900ms の最後の検出点（ホーム付近 cx=0.55, cy=0.50 付近）のあと、
        # 2000ms〜3800ms はモニター裏で未検出。その間にプレイヤーが左へ大きく振る（raw dx = -150 -> cam dx = +0.15）
        t_start_occ = 1900
        x_before = cx
        y_before = cy
        hc_samples.append({
            "t": t_start_occ, "detected": True, "x": round(x_before, 4), "y": round(y_before, 4),
            "home_x": 0.50, "home_y": 0.50, "home_radius": 0.08,
            "offset": 0.3, "zone": "home", "in_home": True,
        })
        # t=2200 で左へ大きく振る（raw dx = -150）
        raw_samples.append({"t": 2200, "dx": -150.0, "dy": 0.0})
        # t=3200 で戻す（raw dx = +120）
        raw_samples.append({"t": 3200, "dx": 120.0, "dy": 0.0})
        # t=3800 で再び検出復帰
        hc_samples.append({
            "t": 3800, "detected": True, "x": round(x_before + 0.03, 4), "y": round(y_before, 4),
            "home_x": 0.50, "home_y": 0.50, "home_radius": 0.08,
            "offset": 0.5, "zone": "home", "in_home": True,
        })

        # 未検出の真っ只中（t=2600）に起きた射撃イベント
        ev = UnifiedAimEvent(
            event_id="ev_occ",
            source="aim_trainer",
            meta=EventMeta(session_id="s1", timestamp_ms=2600, elapsed_min=0.5),
            input_metrics=InputMetrics(path_efficiency=0.9, jerk_rms=100.0, on_shot_drift_px=2.0),
            context=EventContext(scenario="SmoothBot Perfected"),
            outcome=EventOutcome(hit=True),
        )
        matched = attach_handcam_to_events(
            [ev], hc_samples, raw_samples=raw_samples, orientation_deg=180
        )
        self.assertEqual(matched, 1)
        # 180°カメラでカメラ上右（x_before + 0.15 ≈ 0.65〜0.70）へ動いた＝プレイヤー視点で LEFT
        self.assertEqual(ev.context.hand_zone, "left")
        self.assertFalse(ev.context.in_home_position)
        self.assertGreater(ev.context.hand_x or 0.0, x_before + 0.10)

    def test_batch_a_regressions(self) -> None:
        """Batch A 回帰テスト: query_events最新取得・VALORANTバースト＆相殺停止・スキャナー回復・API防御。"""
        from unittest.mock import patch
        from aim_analyzer.models import (
            EventContext,
            EventMeta,
            EventOutcome,
            InputMetrics,
            UnifiedAimEvent,
        )
        from aim_analyzer.parsers.kovaaks_scanner import scan_kovaaks_stats_folder
        from aim_analyzer.parsers.valorant_video import analyze_valorant_key_sync

        # 1) query_events が最新 limit 件を時系列昇順で返し、run_id / start_ms..end_ms で絞り込めること
        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "q_test.db")
            evs = [
                UnifiedAimEvent(
                    event_id=f"e_{i:05d}",
                    source="aim_trainer",
                    meta=EventMeta(session_id="s1", timestamp_ms=i, elapsed_min=0.0),
                    input_metrics=InputMetrics(),
                    context=EventContext(scenario="sc1"),
                    outcome=EventOutcome(hit=True),
                )
                for i in range(5005)
            ]
            db.insert_events(evs, run_id="run_all")
            got = db.query_events(limit=5000)
            self.assertEqual(len(got), 5000)
            self.assertEqual(got[0]["timestamp_ms"], 5)
            self.assertEqual(got[-1]["timestamp_ms"], 5004)
            ranged = db.query_events(start_ms=0, end_ms=9, limit=100)
            self.assertEqual([e["timestamp_ms"] for e in ranged], list(range(10)))

        # 2) VALORANT バースト判定（直前射撃差分）＆ A/D同時押しカウンターストレイフ
        val_burst = [
            {"t": 0, "type": "click", "btn": "left", "state": "down"},
            {"t": 300, "type": "click", "btn": "left", "state": "down"},
            {"t": 600, "type": "click", "btn": "left", "state": "down"},
            {"t": 900, "type": "click", "btn": "left", "state": "down"},
        ]
        res1 = analyze_valorant_key_sync(val_burst, burst_gap_ms=350)
        self.assertEqual(res1["burst_count"], 1)
        val_burst.append({"t": 1300, "type": "click", "btn": "left", "state": "down"})
        res2 = analyze_valorant_key_sync(val_burst, burst_gap_ms=350)
        self.assertEqual(res2["burst_count"], 2)

        val_counter = [
            {"t": 900, "type": "key", "key": "A", "state": "down"},
            {"t": 1000, "type": "key", "key": "D", "state": "down"},
            {"t": 1060, "type": "click", "btn": "left", "state": "down"},
            {"t": 1100, "type": "key", "key": "A", "state": "up"},
            {"t": 1100, "type": "key", "key": "D", "state": "up"},
        ]
        res_cs = analyze_valorant_key_sync(val_counter)
        self.assertEqual(res_cs["moving_shot_rate_pct"], 0.0)
        self.assertAlmostEqual(res_cs["median_stop_to_shot_ms"] or 0.0, 60.0)

        # 3) スキャナー回復性（イベント生成失敗時にランが不完全登録されず次回リトライで成功すること）
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stats_dir = tmp / "stats"
            raw_dir = tmp / "raw"
            stats_dir.mkdir()
            raw_dir.mkdir()
            csv_p = stats_dir / "1wall 6targets small - Challenge - 2026.12.24-22.00.30 Stats.csv"
            csv_p.write_text(
                "Kill #,Timestamp,Bot,Weapon,TTK,Shots,Hits,Accuracy\n"
                "1,00:00:01.000,bot,gun,0.4,1,1,1.0\n\n"
                "Kills:,1\nFight Time:,30.0\nScore:,100.0\nScenario:,1wall 6targets small\n",
                encoding="utf-8",
            )
            # 書き込み直後のCSVは min_file_age_sec > 0 でスキップされること
            db = AimDatabase(tmp / "scan_rec.db")
            s_skip = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir, min_file_age_sec=60.0)
            self.assertEqual(s_skip.imported_runs, 0)

            # 1回目: upsert_run_with_events 前に例外が起きても runs に残らない
            with patch(
                "aim_analyzer.parsers.kovaaks_scanner._find_matching_raw_samples",
                return_value=("s_err", [{"t": 1, "type": "move", "dx": 5, "dy": 0}]),
            ), patch(
                "aim_analyzer.parsers.kovaaks_scanner.build_unified_events",
                side_effect=RuntimeError("boom"),
            ):
                s_err = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir)
                self.assertEqual(s_err.imported_runs, 0)
                self.assertEqual(len(db.list_runs()), 0)

            # 2回目: 正常化すれば次回スキャンで回復して取り込まれる
            s_ok = scan_kovaaks_stats_folder(stats_dir, db=db, raw_log_dir=raw_dir)
            self.assertEqual(s_ok.imported_runs, 1)
            self.assertEqual(len(db.list_runs()), 1)

        # 4) API防御境界（Host / Origin 検証 ＆ session_id パスサニタイズ）
        from fastapi.testclient import TestClient
        from aim_analyzer.web.app import app as fastapi_app

        client = TestClient(fastapi_app)
        r_bad_host = client.get("/api/settings", headers={"host": "evil.example:8000"})
        self.assertEqual(r_bad_host.status_code, 403)
        r_bad_origin = client.post(
            "/api/settings",
            json={"smoothing_method": "savgol"},
            headers={"origin": "https://evil.example"},
        )
        self.assertEqual(r_bad_origin.status_code, 403)
        r_ok_origin = client.get("/api/settings", headers={"host": "127.0.0.1:8000"})
        self.assertEqual(r_ok_origin.status_code, 200)

    def test_batch_b_regressions(self) -> None:
        """Batch B 回帰テスト: ラン単位Cohen's d・異シナリオ正規化・純変位オーバーシュート・1対1キル突合・トラッキング窓非重複。"""
        import numpy as np
        from aim_analyzer.analysis.metrics import build_unified_events, compute_9_metrics
        from aim_analyzer.analysis.segmentation import AimSegment, segment_raw_input
        from aim_analyzer.parsers.kovaaks import KovaaksKillRow, KovaaksParsedRun

        # 1) ラン単位 Cohen's d: 2ラン×50イベントでは疑似反復せず ready=False
        evs_2runs = [
            {
                "event_id": f"r{r}_{i}",
                "run_id": f"run_{r}",
                "scenario": "sc_a",
                "timestamp_ms": 1000 + r * 10000 + i,
                "run_score": 100.0 if r == 0 else 200.0,
                "path_efficiency": 0.8 if r == 0 else 0.95,
            }
            for r in range(2)
            for i in range(50)
        ]
        res_2 = compute_good_vs_bad_factors(evs_2runs, mode="recent_50")
        self.assertFalse(res_2["ready"])

        # 2) 異シナリオ混在の recent_50 でもシナリオ内正規化されること
        evs_multi = []
        for sc_idx, (sc_name, base_score) in enumerate([("sc_small", 100.0), ("sc_big", 1000.0)]):
            for r in range(6):
                evs_multi.append(
                    {
                        "event_id": f"{sc_name}_{r}",
                        "run_id": f"{sc_name}_r{r}",
                        "scenario": sc_name,
                        "timestamp_ms": 10000 + r * 1000 + sc_idx,
                        "run_score": base_score + r * (base_score * 0.1),
                        "path_efficiency": 0.70 + r * 0.05,
                    }
                )
        res_multi = compute_good_vs_bad_factors(evs_multi, mode="recent_50")
        self.assertTrue(res_multi["ready"])
        self.assertEqual(res_multi["unit_level"], "run")
        pe_row = next(r for r in res_multi["ranking"] if r["key"] == "path_efficiency")
        self.assertGreater(pe_row["good_mean"], pe_row["bad_mean"])

        # 3) オーバー/アンダーシュートが純変位ベースであること（初動+100 -> -10 -> +5 => 純変位 -5）
        n = 40
        t_arr = np.arange(n, dtype=np.float64)
        x_arr = np.zeros(n, dtype=np.float64)
        x_arr[:20] = np.linspace(0.0, 100.0, 20)
        x_arr[20:30] = np.linspace(100.0, 90.0, 10)
        x_arr[30:] = np.linspace(90.0, 95.0, 10)
        y_arr = np.zeros(n, dtype=np.float64)
        vx_arr = np.gradient(x_arr, 0.001)
        vy_arr = np.zeros(n, dtype=np.float64)
        seg = AimSegment(
            start_ts_ms=0, shot_ts_ms=39, end_ts_ms=39,
            t_ms=t_arr, x=x_arr, y=y_arr, vx=vx_arr, vy=vy_arr,
            speed=np.abs(vx_arr), ax=np.zeros(n), ay=np.zeros(n), jx=np.zeros(n), jy=np.zeros(n),
            peak_idx=10, ballistic_end_idx=19, shot_idx=39, is_tracking=False,
        )
        m, _ = compute_9_metrics(seg)
        self.assertAlmostEqual(m.overshoot_px, 5.0, delta=0.1)
        self.assertEqual(m.undershoot_px, 0.0)

        # 4) 1対1キル突合: 1キルの近傍で2発撃っても1発のみ hit=True
        raw_2shots = []
        for t in range(1000, 1400, 5):
            raw_2shots.append({"t": t, "type": "move", "dx": 4, "dy": 0})
        raw_2shots.append({"t": 1200, "type": "click", "btn": "left", "state": "down"})
        raw_2shots.append({"t": 1220, "type": "click", "btn": "left", "state": "up"})
        raw_2shots.append({"t": 1350, "type": "click", "btn": "left", "state": "down"})
        raw_2shots.append({"t": 1370, "type": "click", "btn": "left", "state": "up"})
        krun = KovaaksParsedRun(
            run_id="r_1to1",
            scenario="1wall 6targets small",
            started_at_ms=1000,
            duration_sec=10.0,
            score=100.0,
            kills=1,
            accuracy=0.5,
            avg_ttk_ms=200.0,
            csv_path="dummy.csv",
            kill_rows=[KovaaksKillRow(kill_num=1, timestamp_sec=0.2, bot="b", weapon="w", ttk_ms=200.0, shots=1, hits=1, accuracy=1.0)],
        )
        evs_k = build_unified_events(raw_2shots, "s1", 1000, "1wall 6targets small", kovaaks_run=krun)
        self.assertEqual(len(evs_k), 2)
        self.assertEqual(sum(1 for e in evs_k if e.outcome.hit is True), 1)
        self.assertEqual(sum(1 for e in evs_k if e.outcome.hit is False), 1)

        # 5) トラッキング固定窓へのフォールバック時はクリック由来と混在せず全件 is_tracking=True
        raw_tr = [{"t": 1000 + i * 10, "type": "move", "dx": 6, "dy": 1} for i in range(200)]
        raw_tr.append({"t": 1500, "type": "click", "btn": "left", "state": "down"})
        segs_tr = segment_raw_input(raw_tr)
        self.assertGreaterEqual(len(segs_tr), 2)
        self.assertTrue(all(s.is_tracking for s in segs_tr))

    def test_phase_r1_r2_regressions(self) -> None:
        """Phase R1/R2 回帰テスト: トークン・容量上限・同点Cohen's d・再登録削除・RawInput堅牢性・短ラン保持。"""
        import re as _re
        import threading
        from fastapi.testclient import TestClient
        from aim_analyzer.logger.raw_input import RawInputLogger
        from aim_analyzer.logger.raw_io import load_raw_jsonl
        from aim_analyzer.models import (
            EventContext,
            EventMeta,
            EventOutcome,
            InputMetrics,
            RunRecord,
            UnifiedAimEvent,
        )
        from aim_analyzer.analysis.segmentation import segment_raw_input
        from aim_analyzer.web.app import APP_SESSION_TOKEN, app as fastapi_app

        # 1) API防御: 空Host拒否・X-AIM-Token必須・容量上限413
        client = TestClient(fastapi_app)
        r_empty_host = client.get("/api/settings", headers={"host": ""})
        self.assertEqual(r_empty_host.status_code, 403)
        r_no_tok = client.post(
            "/api/settings",
            json={"smoothing_method": "savgol"},
            headers={"host": "127.0.0.1:8000"},
        )
        self.assertEqual(r_no_tok.status_code, 403)
        r_home = client.get("/", headers={"host": "127.0.0.1:8000"})
        self.assertEqual(r_home.status_code, 200)
        m_tok = _re.search(r'<meta name="aim-token" content="([^"]+)"', r_home.text)
        self.assertIsNotNone(m_tok)
        self.assertEqual(m_tok.group(1), APP_SESSION_TOKEN)

        r_ok_post = client.post(
            "/api/settings",
            json={"smoothing_method": "savgol"},
            headers={"host": "127.0.0.1:8000", "x-aim-token": APP_SESSION_TOKEN},
        )
        self.assertEqual(r_ok_post.status_code, 200)

        r_too_many = client.post(
            "/api/handcam/ingest",
            json={"samples": [{"t": i, "x": 0.5, "y": 0.5} for i in range(501)]},
            headers={"host": "127.0.0.1:8000", "x-aim-token": APP_SESSION_TOKEN},
        )
        self.assertEqual(r_too_many.status_code, 413)

        r_big_ref = client.post(
            "/api/handcam/save-ref",
            json={"data_url": "A" * (2 * 1024 * 1024 + 100)},
            headers={"host": "127.0.0.1:8000", "x-aim-token": APP_SESSION_TOKEN},
        )
        self.assertEqual(r_big_ref.status_code, 413)

        # 2) 同点スコアの Cohen's d が ready=False になること + 正常時に ci_low/ci_high/q_value が付くこと
        tied_evs = [
            {
                "event_id": f"t_{r}",
                "run_id": f"r_{r}",
                "scenario": "sc_tie",
                "timestamp_ms": 1000 + r * 1000,
                "run_score": 100.0,
                "path_efficiency": 0.8 + r * 0.02,
            }
            for r in range(6)
        ]
        res_tie = compute_good_vs_bad_factors(tied_evs, mode="recent_50")
        self.assertFalse(res_tie["ready"])

        varied_evs = [
            {
                "event_id": f"v_{r}",
                "run_id": f"rv_{r}",
                "scenario": "sc_var",
                "timestamp_ms": 1000 + r * 1000,
                "run_score": 100.0 + r * 10.0,
                "path_efficiency": 0.70 + r * 0.02,
            }
            for r in range(12)
        ]
        res_var = compute_good_vs_bad_factors(varied_evs, mode="residual")
        self.assertTrue(res_var["ready"])
        top = res_var["ranking"][0]
        self.assertLessEqual(top["ci_low"], top["cohens_d"])
        self.assertLessEqual(top["cohens_d"], top["ci_high"])
        self.assertTrue(0.0 <= top["q_value"] <= 1.0)

        # 3) upsert_run_with_events 再登録時に旧イベントが削除されること ＆ count_events
        with tempfile.TemporaryDirectory() as tmpdir:
            db = AimDatabase(Path(tmpdir) / "replace_test.db")
            run = RunRecord(
                run_id="run_rep", session_id="s_rep", source="aim_trainer",
                scenario="sc1", started_at_ms=1000, duration_sec=30.0, score=100.0,
            )
            evs10 = [
                UnifiedAimEvent(
                    event_id=f"rep_{i}", source="aim_trainer",
                    meta=EventMeta(session_id="s_rep", timestamp_ms=1000 + i, elapsed_min=0.0),
                    input_metrics=InputMetrics(), context=EventContext(scenario="sc1"), outcome=EventOutcome(hit=True),
                )
                for i in range(10)
            ]
            db.upsert_run_with_events(run, evs10)
            self.assertEqual(db.count_events(run_id="run_rep"), 10)
            db.upsert_run_with_events(run, evs10[:4])
            self.assertEqual(db.count_events(run_id="run_rep"), 4)

        # 4) RawInputLogger: on_event例外でも落ちない・連番seq付与・並列flushでJSONL破損しない
        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = Path(tmpdir) / "raw_conc.jsonl"
            logger = RawInputLogger(
                output_path=out_p,
                flush_batch_size=10,
                on_event=lambda _r: (_ for _ in ()).throw(RuntimeError("cb fail")),
            )
            def _worker(offset: int) -> None:
                for i in range(25):
                    logger._append_record({"t": 1000 + offset + i, "type": "move", "dx": 1, "dy": 0})
            threads = [threading.Thread(target=_worker, args=(k * 100,)) for k in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            logger._flush_buffer()
            loaded = load_raw_jsonl(out_p)
            self.assertEqual(len(loaded), 100)
            self.assertEqual(len({r["seq"] for r in loaded}), 100)

        # 5) 単発クリック2回の短いタップランではクリック由来イベントが捨てられないこと
        raw_short_tap = [{"t": 1000 + i * 10, "type": "move", "dx": 8, "dy": 0} for i in range(40)]
        raw_short_tap.append({"t": 1150, "type": "click", "btn": "left", "state": "down"})
        raw_short_tap.append({"t": 1170, "type": "click", "btn": "left", "state": "up"})
        raw_short_tap.append({"t": 1350, "type": "click", "btn": "left", "state": "down"})
        raw_short_tap.append({"t": 1370, "type": "click", "btn": "left", "state": "up"})
        segs_short = segment_raw_input(raw_short_tap)
        self.assertEqual(len(segs_short), 2)
        self.assertTrue(all(not s.is_tracking for s in segs_short))

    def test_phase_r3_regressions(self) -> None:
        """Phase R3 回帰テスト: 受信前容量上限・キャッシュバスター・Watcher待機CSV・Cohen's d群割合・flush順序とseqソート。"""
        import json
        import os
        import threading
        import time
        from fastapi.testclient import TestClient
        from aim_analyzer.logger.raw_input import RawInputLogger
        from aim_analyzer.logger.raw_io import load_raw_jsonl
        from aim_analyzer.parsers.kovaaks_scanner import KovaaksFolderWatcher
        from aim_analyzer.web.app import APP_ASSET_VERSION, APP_SESSION_TOKEN, app as fastapi_app

        # 1) 受信前 Content-Length 上限拒否 (413) & 静的JSキャッシュバスター付与
        client = TestClient(fastapi_app)
        r_huge_cl = client.post(
            "/api/settings",
            content=b"{}",
            headers={
                "host": "127.0.0.1:8000",
                "x-aim-token": APP_SESSION_TOKEN,
                "content-length": "999999999",
                "content-type": "application/json",
            },
        )
        self.assertEqual(r_huge_cl.status_code, 413)
        r_home = client.get("/", headers={"host": "127.0.0.1:8000"})
        self.assertIn(f"/static/app.js?v={APP_ASSET_VERSION}", r_home.text)
        self.assertIn(f"/static/handcam_mp.js?v={APP_ASSET_VERSION}", r_home.text)

        # 2) Watcher: 古いCSVと直近書き込み中CSVが同時にある場合、待機CSVを取りこぼさないこと
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sdir = tmp / "stats"
            sdir.mkdir()
            old_csv = sdir / "1wall 6targets small - Challenge - 2026.12.24-21.00.00 Stats.csv"
            new_csv = sdir / "1wall 6targets small - Challenge - 2026.12.24-21.05.00 Stats.csv"
            body = (
                "Kill #,Timestamp,Bot,Weapon,TTK,Shots,Hits,Accuracy\n"
                "1,00:00:01.000,bot,gun,0.4,1,1,1.0\n\n"
                "Kills:,1\nFight Time:,30.0\nScore:,100.0\nScenario:,1wall 6targets small\n"
            )
            old_csv.write_text(body, encoding="utf-8")
            new_csv.write_text(body.replace("100.0", "120.0"), encoding="utf-8")
            old_t = time.time() - 120.0
            os.utime(old_csv, (old_t, old_t))

            db = AimDatabase(tmp / "watcher_defer.db")
            watcher = KovaaksFolderWatcher(db=db, stats_dir=str(sdir))
            s1 = watcher.scan_now(min_file_age_sec=30.0)
            self.assertEqual(s1.imported_runs, 1)
            self.assertEqual(s1.deferred_recent, 1)
            # 2回目（経過後）に残り1件が確実に取り込まれること
            s2 = watcher.scan_now(min_file_age_sec=0.0)
            self.assertEqual(s2.imported_runs, 1)
            self.assertEqual(s2.deferred_recent, 0)
            self.assertEqual(len(db.list_runs()), 2)

        # 3) Cohen's d 6ラン時に effective_tail_pct == 50 が返り top_summary へ明記されること
        evs6 = [
            {
                "event_id": f"e6_{r}",
                "run_id": f"r6_{r}",
                "scenario": "sc6",
                "timestamp_ms": 1000 + r * 1000,
                "run_score": 100.0 + r * 10.0,
                "path_efficiency": 0.70 + r * 0.04,
            }
            for r in range(6)
        ]
        gvb6 = compute_good_vs_bad_factors(evs6, mode="recent_50")
        self.assertTrue(gvb6["ready"])
        self.assertEqual(gvb6["effective_tail_pct"], 50)
        self.assertIn("50%", gvb6["top_summary"])

        # 4) RawInputLogger: 高頻度並列 flush でも seq 順が保たれ、順不同JSONLも load_raw_jsonl で整列復元されること
        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = Path(tmpdir) / "seq_order.jsonl"
            logger = RawInputLogger(output_path=out_p, flush_batch_size=3)
            def _writer(tid: int) -> None:
                for i in range(20):
                    logger._append_record({"t": 1000, "type": "move", "dx": tid, "dy": i})
            ths = [threading.Thread(target=_writer, args=(k,)) for k in range(3)]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            logger._flush_buffer()
            raw_lines = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            seqs = [r["seq"] for r in raw_lines]
            self.assertEqual(seqs, sorted(seqs))

            # 意図的に順不同にしたファイルも load_raw_jsonl で (t, seq) 順に復元されること
            shuffled_p = Path(tmpdir) / "shuffled.jsonl"
            shuffled_p.write_text(
                "\n".join(json.dumps(r) for r in reversed(raw_lines)) + "\n",
                encoding="utf-8",
            )
            restored = load_raw_jsonl(shuffled_p)
            self.assertEqual([r["seq"] for r in restored], sorted(seqs))

    def test_phase_r4_regressions(self) -> None:
        """Phase R4 回帰テスト: 非秘密キャッシュバスター・chunked 413・Watcher壊れCSV隔離・Cohen's d非対称群割合。"""
        import os
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from aim_analyzer.parsers.kovaaks_scanner import KovaaksFolderWatcher
        from aim_analyzer.web.app import APP_ASSET_VERSION, APP_SESSION_TOKEN, app as fastapi_app

        # 1) APP_ASSET_VERSION がセッショントークン断片を含まず、CSS/JSすべてに付与されること
        self.assertNotIn(APP_ASSET_VERSION, APP_SESSION_TOKEN)
        client = TestClient(fastapi_app)
        r_home = client.get("/", headers={"host": "127.0.0.1:8000"})
        self.assertIn(f"/static/styles.css?v={APP_ASSET_VERSION}", r_home.text)
        self.assertNotIn(APP_SESSION_TOKEN[:8], r_home.text.replace(APP_SESSION_TOKEN, ""))

        # 2) chunked（Content-Lengthなし）で2MB超のボディを送ったとき 400 ではなく 413 を返すこと
        def _big_stream():
            yield b'{"note":"'
            for _ in range(40):
                yield b"a" * 65536
            yield b'"}'

        r_chunked = client.post(
            "/api/settings",
            content=_big_stream(),
            headers={
                "host": "127.0.0.1:8000",
                "x-aim-token": APP_SESSION_TOKEN,
                "content-type": "application/json",
            },
        )
        self.assertEqual(r_chunked.status_code, 413)

        # 3) Watcher: 壊れたCSVは同一(mtime, size)で隔離されて2回目はスキップされ、上書き修復で自動再試行されること
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sdir = tmp / "stats"
            sdir.mkdir()
            bad_csv = sdir / "broken - Challenge - 2026.12.24-21.00.00 Stats.csv"
            bad_csv.write_text("bad", encoding="utf-8")
            db = AimDatabase(tmp / "bad_iso.db")
            watcher = KovaaksFolderWatcher(db=db, stats_dir=str(sdir))

            with patch(
                "aim_analyzer.parsers.kovaaks_scanner.parse_kovaaks_csv",
                side_effect=ValueError("broken csv"),
            ):
                s1 = watcher.scan_now(retry_failed=False)
                self.assertEqual(len(s1.errors), 1)
                self.assertEqual(s1.skipped_failed, 0)
                # 自動スキャン2回目は失敗キャッシュで隔離され errors=0, skipped_failed=1
                s2 = watcher.scan_now(retry_failed=False)
                self.assertEqual(len(s2.errors), 0)
                self.assertEqual(s2.skipped_failed, 1)
                # 手動スキャン（既定 retry_failed=True）は隔離を解除して再試行すること
                s_retry = watcher.scan_now()
                self.assertEqual(len(s_retry.errors), 1)
                self.assertEqual(s_retry.skipped_failed, 0)

            # ファイルを正常内容で上書き（size/mtime変更）すると自動スキャンでも再試行・取り込み成功
            bad_csv.write_text(
                "Kill #,Timestamp,Bot,Weapon,TTK,Shots,Hits,Accuracy\n"
                "1,00:00:01.000,bot,gun,0.4,1,1,1.0\n\n"
                "Kills:,1\nFight Time:,30.0\nScore:,150.0\nScenario:,broken\n",
                encoding="utf-8",
            )
            st = bad_csv.stat()
            os.utime(bad_csv, (st.st_atime, st.st_mtime + 5))
            # 一時エラー（イベント生成失敗）は恒常隔離されず、手動スキャンで即回復できること
            with patch(
                "aim_analyzer.parsers.kovaaks_scanner._find_matching_raw_samples",
                return_value=("s_tmp", [{"t": 1, "type": "move", "dx": 5, "dy": 0}]),
            ), patch(
                "aim_analyzer.parsers.kovaaks_scanner.build_unified_events",
                side_effect=RuntimeError("transient error"),
            ):
                s_tr = watcher.scan_now(retry_failed=False)
                self.assertEqual(len(s_tr.errors), 1)
                self.assertEqual(len(watcher._failed_file_sigs), 0)
                s_tr2 = watcher.scan_now(retry_failed=False)
                self.assertEqual(s_tr2.deferred_recent, 1)

            s3 = watcher.scan_now()
            self.assertEqual(s3.imported_runs, 1)
            self.assertEqual(len(s3.errors), 0)

        # 4) Cohen's d: 好調群4ラン(40%) / 不調群3ラン(30%) の非対称分割で good_tail_pct / bad_tail_pct が分離されること
        scores_asym = [100, 100, 100, 150, 160, 170, 200, 200, 200, 200]
        evs_asym = [
            {
                "event_id": f"ea_{i}",
                "run_id": f"ra_{i}",
                "scenario": "sc_asym",
                "timestamp_ms": 1000 + i * 1000,
                "run_score": float(sc),
                "path_efficiency": 0.70 + (0.20 if sc >= 200 else 0.0) + i * 0.005,
            }
            for i, sc in enumerate(scores_asym)
        ]
        gvb_asym = compute_good_vs_bad_factors(evs_asym, mode="recent_50")
        self.assertTrue(gvb_asym["ready"])
        self.assertEqual(gvb_asym["good_tail_pct"], 40)
        self.assertEqual(gvb_asym["bad_tail_pct"], 30)
        self.assertIn("上位40%", gvb_asym["top_summary"])
        self.assertIn("下位30%", gvb_asym["top_summary"])

    def test_phase_r5_scanner_retry_regressions(self) -> None:
        """Phase R5 回帰テスト: パーセンタイル再計算失敗の保持・パース一時失敗の自動再試行・DB冒頭失敗。"""
        from unittest.mock import patch
        from aim_analyzer.parsers.kovaaks_scanner import KovaaksFolderWatcher

        csv_text = (
            "Kill #,Timestamp,Bot,Weapon,TTK,Shots,Hits,Accuracy\n"
            "1,00:00:01.000,bot,gun,0.4,1,1,1.0\n\n"
            "Kills:,1\nFight Time:,30.0\nScore:,150.0\nScenario:,r5scen\n"
        )

        # 1) recompute_percentiles が1回失敗しても要約が返り、次回スキャンで再計算が再試行されること
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sdir = tmp / "stats"
            sdir.mkdir()
            (sdir / "r5scen - Challenge - 2026.12.24-21.00.00 Stats.csv").write_text(
                csv_text, encoding="utf-8"
            )
            db = AimDatabase(tmp / "r5.db")
            watcher = KovaaksFolderWatcher(db=db, stats_dir=str(sdir))
            real_recompute = db.recompute_percentiles
            calls = {"n": 0}

            def flaky_recompute(scenario=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("db busy")
                return real_recompute(scenario)

            with patch.object(db, "recompute_percentiles", side_effect=flaky_recompute):
                s1 = watcher.scan_now(retry_failed=False)
                self.assertEqual(s1.imported_runs, 1)
                self.assertEqual(s1.retry_pending, 1)
                self.assertTrue(any("パーセンタイル" in e for e in s1.errors))
                self.assertIsNotNone(watcher._last_summary)
                # 取り込み済みでも pending が残っているので手動スキャンで再計算が走る
                s2 = watcher.scan_now()
                self.assertEqual(calls["n"], 2)
                self.assertEqual(s2.retry_pending, 0)
                self.assertEqual(len(s2.errors), 0)
            self.assertEqual(watcher._pending_percentiles, {})

        # 2) パース段階の PermissionError（ファイルロック等）は隔離されず自動再試行されること
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sdir = tmp / "stats"
            sdir.mkdir()
            (sdir / "r5scen - Challenge - 2026.12.24-21.00.00 Stats.csv").write_text(
                csv_text, encoding="utf-8"
            )
            db = AimDatabase(tmp / "r5b.db")
            watcher = KovaaksFolderWatcher(db=db, stats_dir=str(sdir))
            with patch(
                "aim_analyzer.parsers.kovaaks_scanner.parse_kovaaks_csv",
                side_effect=PermissionError("file locked"),
            ):
                s1 = watcher.scan_now(retry_failed=False)
                self.assertEqual(len(s1.errors), 1)
                self.assertEqual(s1.retry_pending, 1)
                self.assertEqual(len(watcher._failed_file_sigs), 0)
                # backoff 中は deferred として数えられ、隔離スキップにはならない
                s2 = watcher.scan_now(retry_failed=False)
                self.assertEqual(s2.deferred_recent, 1)
                self.assertEqual(s2.skipped_failed, 0)
            # backoff 経過後は自動スキャン（retry_failed=False）でも取り込める
            for key in watcher._transient_backoff:
                watcher._transient_backoff[key] = 0.0
            s3 = watcher.scan_now(retry_failed=False)
            self.assertEqual(s3.imported_runs, 1)
            self.assertEqual(len(s3.errors), 0)

        # 3) スキャン冒頭のDB失敗が例外伝播せず要約のエラーとして返ること
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sdir = tmp / "stats"
            sdir.mkdir()
            db = AimDatabase(tmp / "r5c.db")
            watcher = KovaaksFolderWatcher(db=db, stats_dir=str(sdir))
            with patch.object(
                db, "list_imported_run_keys", side_effect=RuntimeError("db locked")
            ):
                s1 = watcher.scan_now(retry_failed=False)
                self.assertEqual(s1.retry_pending, 1)
                self.assertTrue(any("DB読み込み失敗" in e for e in s1.errors))
                self.assertIsNotNone(watcher._last_summary)

        # 3b) backoff未到来の中間スキャンでも retry_pending が残ること
        # （数えないとウォッチャーが署名確定し自動再計算が止まる：第二レビュー指摘）
        with tempfile.TemporaryDirectory() as td:
            stats = Path(td)
            (stats / "r5scen - Challenge - 2026.12.24-21.00.00 Stats.csv").write_text(csv_text, encoding="utf-8")
            db = AimDatabase(Path(td) / "aim.db")
            pending = {}
            orig = db.recompute_percentiles
            db.recompute_percentiles = lambda sc: (_ for _ in ()).throw(RuntimeError("boom"))
            scan_kovaaks_stats_folder(stats, db, pending_percentiles=pending)
            db.recompute_percentiles = orig
            s_mid = scan_kovaaks_stats_folder(stats, db, pending_percentiles=pending)
            self.assertEqual(s_mid.retry_pending, 1)
            self.assertEqual(len(pending), 1)

        # 4) UI が skipped_failed / retry_pending を表示すること（静的確認）
        app_js = (
            Path(__file__).resolve().parent.parent
            / "aim_analyzer" / "web" / "static" / "app.js"
        ).read_text(encoding="utf-8")
        self.assertIn("ls.skipped_failed", app_js)
        self.assertIn("ls.retry_pending", app_js)

    def test_sensitivity_conversion_and_unknown_scale(self) -> None:
        # Valorant 0.25 / 800DPI = 65.3cm/360
        cm = to_cm360({"Horiz Sens": "0.25", "Sens Scale": "Valorant", "DPI": "800"})
        self.assertAlmostEqual(cm or 0.0, 65.31, places=1)
        self.assertAlmostEqual(
            to_cm360({"Horiz Sens": "40", "Sens Scale": "cm/360"}) or 0.0, 40.0
        )
        self.assertIsNone(
            to_cm360({"Horiz Sens": "1.0", "Sens Scale": "UnknownGame", "DPI": "800"})
        )
        # 感度情報があるのに換算できない場合は既定値で埋めない
        run = KovaaksParsedRun(
            run_id="r1", scenario="s", started_at_ms=0, duration_sec=60.0,
            score=100.0, kills=0, accuracy=None, avg_ttk_ms=None, csv_path="",
            summary_raw={"Horiz Sens": "1.0", "Sens Scale": "UnknownGame", "DPI": "800"},
        )
        cm_val, dpi_val = extract_sensitivity_from_run(
            run, default_cm_per_360=40.0, default_dpi=800
        )
        self.assertIsNone(cm_val)
        self.assertEqual(dpi_val, 800)
        # 感度情報がなければ既定値
        run.summary_raw = {}
        cm_val, _ = extract_sensitivity_from_run(run, default_cm_per_360=40.0)
        self.assertEqual(cm_val, 40.0)

    def test_progress_plateau_detection(self) -> None:
        import math as _math

        base_ms = 1_767_225_600_000  # 2026-01-01 JST付近
        day_ms = 86_400_000

        def make(scenario, scores_by_day):
            runs = []
            for d, score in enumerate(scores_by_day):
                for k in range(3):
                    runs.append({
                        "scenario": scenario,
                        "started_at_ms": base_ms + d * 2 * day_ms + k * 600_000,
                        "score": score * (1.0 + 0.005 * ((k % 3) - 1)),
                    })
            return runs

        # 週+2%で成長（2日おき15日分=28日間）
        growing = make("growing", [100.0 * _math.exp(0.02 * (d * 2) / 7.0) for d in range(15)])
        # 横ばい
        flat = make("flat", [100.0 + (0.3 if d % 2 else -0.3) for d in range(15)])
        # データ不足
        few = make("few", [100.0, 101.0, 102.0])
        result = compute_progress(growing + flat + few)
        by_name = {r["scenario"]: r for r in result["rows"]}
        self.assertEqual(by_name["growing"]["status"], "growing")
        self.assertEqual(by_name["flat"]["status"], "plateau_suspected")
        self.assertEqual(by_name["few"]["status"], "insufficient")
        self.assertEqual(by_name["growing"]["day_count"], 15)
        self.assertEqual(by_name["growing"]["run_count"], 45)
        self.assertIsNotNone(by_name["flat"]["ci95_pct_per_week"])

        # 前半に伸びて後半横ばい → 鈍化（成長中に吸い込まれない）
        slowing_scores = [
            100.0 * _math.exp(0.04 * (d * 2) / 7.0) if d < 8
            else 100.0 * _math.exp(0.04 * 14 / 7.0)
            for d in range(16)
        ]
        slowing = make("slowing", slowing_scores)
        # NaN/Inf スコアは無視される
        slowing.append({"scenario": "slowing", "started_at_ms": base_ms, "score": float("nan")})
        slowing.append({"scenario": "slowing", "started_at_ms": base_ms, "score": float("inf")})
        result2 = compute_progress(slowing)
        self.assertEqual(result2["rows"][0]["status"], "slowing")

    def test_progress_noise_is_hold_and_day_aggregation(self) -> None:
        import random as _random

        rng = _random.Random(42)
        base_ms = 1_767_225_600_000
        day_ms = 86_400_000
        # 弱い上昇(週+1%) + 大きな日次ノイズ(±15%) → 断定しない（判定保留）
        noisy = []
        for d in range(12):
            level = 100.0 * (1.01 ** (d * 2 / 7.0)) * (1.0 + rng.uniform(-0.15, 0.15))
            noisy.append({"scenario": "noisy", "started_at_ms": base_ms + d * 2 * day_ms, "score": level})
        row = compute_progress(noisy)["rows"][0]
        self.assertEqual(row["status"], "hold")
        lo, hi = row["ci95_pct_per_week"]
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.5)

        # 1日に大量ランがあっても日単位集約のため day_count は増えない
        spam = [
            {"scenario": "spam", "started_at_ms": base_ms + k * 1000, "score": 100.0 + k}
            for k in range(200)
        ]
        row2 = compute_progress(spam)["rows"][0]
        self.assertEqual(row2["day_count"], 1)
        self.assertEqual(row2["run_count"], 200)
        self.assertEqual(row2["status"], "insufficient")

    def test_benchmark_rank_gap_and_validation(self) -> None:
        base_ms = 1_767_225_600_000
        day_ms = 86_400_000
        table, errors = validate_table({
            "name": "Test Benchmark",
            "version": "S-test",
            "source_url": "https://example.invalid/benchmarks",
            "retrieved_at": "2027-01-01",
            "ranks": ["Iron", "Bronze", "Silver", "Gold"],
            "scenarios": {
                "VT Test Beginner S5": {"category": "Dynamic", "thresholds": [500, 600, 700, 800]},
                "VT Rare Beginner S5": {"thresholds": [100, 200, 300, 400]},
            },
        })
        self.assertEqual(errors, [])
        self.assertIsNotNone(table)
        runs = [
            {"scenario": "VT Test Beginner S5", "started_at_ms": base_ms + d * day_ms, "score": s}
            for d, s in enumerate([550.0, 580.0, 620.0, 610.0])
        ] + [
            {"scenario": "VT Rare Beginner S5", "started_at_ms": base_ms, "score": 999.0},
            # 完全一致しない名前はマッチしない
            {"scenario": "VT Test Beginner", "started_at_ms": base_ms, "score": 9999.0},
            {"scenario": "VT Test Beginner S5", "started_at_ms": base_ms, "score": float("nan")},
        ]
        result = compute_benchmarks(runs, [table])
        rows = {r["scenario"]: r for r in result["tables"][0]["rows"]}
        row = rows["VT Test Beginner S5"]
        self.assertEqual(row["status"], "ranked")
        self.assertEqual(row["rank"], "Bronze")
        self.assertEqual(row["next_rank"], "Silver")
        self.assertAlmostEqual(row["gap_pct"], (700 - 620) / 620 * 100, places=1)
        self.assertEqual(row["run_count"], 4)
        self.assertEqual(row["personal_best"], 620.0)
        # 1ランだけではPBが高くても判定しない
        self.assertEqual(rows["VT Rare Beginner S5"]["status"], "insufficient")
        self.assertIsNone(rows["VT Rare Beginner S5"]["rank"])

        # 最高ランク到達とランク外
        top = compute_benchmarks(
            [{"scenario": "VT Test Beginner S5", "started_at_ms": base_ms + d, "score": 900.0} for d in range(3)]
            + [{"scenario": "VT Rare Beginner S5", "started_at_ms": base_ms + d, "score": 50.0} for d in range(3)],
            [table],
        )["tables"][0]["rows"]
        by_name = {r["scenario"]: r for r in top}
        self.assertEqual(by_name["VT Test Beginner S5"]["rank"], "Gold")
        self.assertIsNone(by_name["VT Test Beginner S5"]["next_rank"])
        self.assertIsNone(by_name["VT Rare Beginner S5"]["rank"])
        self.assertEqual(by_name["VT Rare Beginner S5"]["next_rank"], "Iron")
        # セット全体は最低シナリオ基準（この場合はランク外、次はIron）
        overall = compute_benchmarks(
            [{"scenario": "VT Test Beginner S5", "started_at_ms": base_ms + d, "score": 900.0} for d in range(3)]
            + [{"scenario": "VT Rare Beginner S5", "started_at_ms": base_ms + d, "score": 50.0} for d in range(3)],
            [table],
        )["tables"][0]["overall"]
        self.assertEqual(overall["label"], "ランク外")
        self.assertEqual(overall["next_rank"], "Iron")
        self.assertAlmostEqual(overall["gap_pct"], 100.0)
        # データ不足シナリオがあると全体も判定しない
        self.assertEqual(result["tables"][0]["overall"]["status"], "insufficient")

        # PBの丸めで境界を誤判定しない（99.996は100未達）
        edge_table, _ = validate_table({
            "name": "Edge", "ranks": ["A", "B"],
            "scenarios": {"S": {"thresholds": [100, 200]}},
        })
        edge = compute_benchmarks(
            [{"scenario": "S", "started_at_ms": base_ms + d, "score": 99.996} for d in range(3)],
            [edge_table],
        )["tables"][0]["rows"][0]
        self.assertIsNone(edge["rank"])
        self.assertEqual(edge["gap_pct"], 0.1)

        # 不正な表は弾く（件数不一致・降順・出典なしでも形式は可）
        bad, bad_errors = validate_table({
            "name": "Bad", "ranks": ["A", "B"],
            "scenarios": {"S": {"thresholds": [200, 100]}},
        })
        self.assertIsNone(bad)
        self.assertTrue(bad_errors)
        bad2, _ = validate_table({"name": "Bad", "ranks": ["A"], "scenarios": {"S": {"thresholds": [1, 2]}}})
        self.assertIsNone(bad2)

        # ファイル読み込み: 正常1件＋壊れたJSON1件
        with tempfile.TemporaryDirectory() as td:
            import json as _json

            Path(td, "ok.json").write_text(_json.dumps({
                "name": "T", "ranks": ["A"],
                "scenarios": {"S": {"thresholds": [10]}},
            }), encoding="utf-8")
            Path(td, "broken.json").write_text("{not json", encoding="utf-8")
            tables, load_errors = load_benchmark_tables(Path(td))
            self.assertEqual(len(tables), 1)
            self.assertEqual(len(load_errors), 1)
            tables2, errors2 = load_benchmark_tables(Path(td) / "missing")
            self.assertEqual((tables2, errors2), ([], []))

    def test_raw_interval_summary(self) -> None:
        stamps = [i * 8000 for i in range(1000)]  # 8ms間隔
        s = summarize_intervals_us(stamps)
        self.assertAlmostEqual(s["median_ms"], 8.0)
        self.assertAlmostEqual(s["ge_7ms_ratio"], 1.0)


    def test_pad_usage_map(self) -> None:
        from aim_analyzer.analysis.pad_usage import compute_pad_usage

        def ev(x, y, ts=None):
            e = {"context": {"hand_x": x, "hand_y": y}}
            if ts is not None:
                e["timestamp_ms"] = ts
            return e

        # データ不足
        few = compute_pad_usage([ev(0.5, 0.5)] * 10)
        self.assertFalse(few["ready"])
        self.assertEqual(few["status"], "insufficient")

        # 右・手前に寄った分布（x: 0.6-0.95, y: 0.55-0.9）
        day1 = 1767225600000  # 2026-01-01 JST 付近
        events = []
        for i in range(100):
            x = 0.6 + 0.35 * (i % 10) / 9.0
            y = 0.55 + 0.35 * (i // 10) / 9.0
            events.append(ev(x, y, day1 + i * 1000))
        # 翌日は中央寄り
        for i in range(100):
            x = 0.35 + 0.3 * (i % 10) / 9.0
            y = 0.35 + 0.3 * (i // 10) / 9.0
            events.append(ev(x, y, day1 + 86400000 + i * 1000))

        r = compute_pad_usage(
            events, pad_width_cm=50.0, pad_height_cm=40.0, cm_per_360=65.3
        )
        self.assertTrue(r["ready"])
        self.assertEqual(r["event_count"], 200)
        self.assertGreater(r["thirds_share_pct"]["right"], r["thirds_share_pct"]["left"])
        self.assertGreater(r["edge_share_pct"]["right"], 0)
        self.assertIsNotNone(r["effective_range"]["width_cm"])
        guide = r["sensitivity_guide"]
        self.assertAlmostEqual(guide["need_180_cm"], 32.6, places=1)
        self.assertIsNotNone(guide["effective_vs_need_pct"])
        self.assertIsNotNone(r["day_comparison"])
        self.assertLess(r["day_comparison"]["median_x_delta_pct"], 0)
        # グリッド合計が100%前後
        total_share = sum(c["share_pct"] for c in r["grid"]["cells"])
        self.assertAlmostEqual(total_share, 100.0, delta=1.0)

        # 実寸未設定ならcmはNone、感度比較は説明付き
        r2 = compute_pad_usage(events, cm_per_360=65.3)
        self.assertIsNone(r2["effective_range"]["width_cm"])
        self.assertIn("explanation", r2["sensitivity_guide"])

        # 不正座標は除外される
        bad = [ev(float("nan"), 0.5), ev(None, 0.5), {"context": {}}] * 20
        self.assertFalse(compute_pad_usage(bad)["ready"])


    def test_vrf_summary_import_and_isolation(self) -> None:
        import json as _json
        import subprocess as _sp

        from aim_analyzer.analysis.vrf import (
            aggregate_matches,
            build_parser_argv,
            compute_vrf,
            import_vrf_folder,
            parse_header,
            summarize_match,
        )

        subject = "11111111-2222-3333-4444-555555555555"
        other = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        header = parse_header(
            b'xx /Game/Maps/Triad/ yy +Ares-Core+release-13.10 '
            b'{"playerLoadouts":[{"subject":"' + subject.encode() +
            b'","characterId":"add6443a-41bd-e414-f6ad-e58d267f4e95"},'
            b'{"subject":"' + other.encode() +
            b'","characterId":"8e253930-4c05-31dd-1b6c-968525494517"}]}'
        )
        self.assertEqual(header["map_name"], "Haven")
        self.assertEqual(header["loadouts"][0]["agent"], "Jett")

        def ps_event(guid, subj, tier=20):
            return {"type": "export_group_received", "actor_net_guid": guid,
                    "export_group_path": "BombPlayerState",
                    "payload": {"Subject": subj, "CompetitiveTier": tier}}

        def char_event(char, ps):
            return {"type": "export_group_received", "kind": "actor",
                    "actor_net_guid": char, "class_path": "Foo_PC",
                    "export_group_path": "x", "payload": {"PlayerState": {"net_guid": ps}}}

        events = [
            ps_event(10, subject), ps_event(20, other),
            char_event(100, 10), char_event(200, 20),
            # チーム判定（CombatReport Interactions）
            {"type": "export_group_received", "outer_net_guid": 999,
             "export_group_path": "Bomb_CombatReportComponent",
             "payload": {"Rounds": {"Updates": [{"Index": 0, "Reports": {"Updates": [
                 {"Index": 0, "Interactions": {"Updates": [
                     {"Index": 0, "Subject": subject, "Team": "Blue"},
                     {"Index": 1, "Subject": other, "Team": "Red"},
                 ]}}]}}]}}},
            # スコア Blue 2 - Red 1
            {"type": "export_group_received", "export_group_path": "BombGameState",
             "payload": {"RoundResults": {"Updates": [
                 {"RoundNumber": 1, "WinningTeam": "Blue"},
                 {"RoundNumber": 2, "WinningTeam": "Blue"},
                 {"RoundNumber": 3, "WinningTeam": "Red"},
             ]}}},
            # 射撃2発（銃）+ アビリティ1発は除外
            {"type": "valorant_shot_received", "time_ms": 1000,
             "shot": {"firing_player_state": {"net_guid": 10},
                      "equippable": {"category": "rifle", "name": "Vandal"}}},
            {"type": "valorant_shot_received", "time_ms": 2000,
             "shot": {"firing_player_state": {"net_guid": 10},
                      "equippable": {"category": "rifle", "name": "Vandal"}}},
            {"type": "valorant_shot_received", "time_ms": 2100,
             "shot": {"firing_player_state": {"net_guid": 10},
                      "equippable": {"category": "ability", "name": "Dash"}}},
            # ダメージ: ヘッド160 / 胴40（Vandal）
            {"type": "rpc_received", "time_ms": 1010,
             "function_name": "MulticastNotifyDamage_Point",
             "payload": {"DamagerPlayerState": {"net_guid": 10},
                         "Character": {"net_guid": 200}, "DamageDealt": 160,
                         "DamageKilledTarget": True,
                         "DamageImpactLocation": {"x": 0, "y": 0, "z": 170},
                         "DamageIcon": {"path": "/Game/DmgType_AK.DmgType_AK"}}},
            {"type": "rpc_received", "time_ms": 2010,
             "function_name": "MulticastNotifyDamage_Point",
             "payload": {"DamagerPlayerState": {"net_guid": 10},
                         "Character": {"net_guid": 200}, "DamageDealt": 40,
                         "DamageKilledTarget": False,
                         "DamageImpactLocation": {"x": 0, "y": 0, "z": 130},
                         "DamageIcon": {"path": "/Game/DmgType_AK.DmgType_AK"}}},
            # キル1（重複RPCは除去）/ デス1
            {"type": "rpc_received", "time_ms": 1015,
             "function_name": "MulticastNotifyKilledEnemy",
             "payload": {"KillerCharacter": {"net_guid": 100},
                         "KilledCharacter": {"net_guid": 200}}},
            {"type": "rpc_received", "time_ms": 1060,
             "function_name": "MulticastNotifyKilledEnemy",
             "payload": {"KillerCharacter": {"net_guid": 100},
                         "KilledCharacter": {"net_guid": 200}}},
            {"type": "rpc_received", "time_ms": 5000,
             "function_name": "MulticastNotifyKilledEnemy",
             "payload": {"KillerCharacter": {"net_guid": 200},
                         "KilledCharacter": {"net_guid": 100}}},
        ]
        movement = [
            {"shooter_character_net_guid": 100, "time_ms": 900,
             "position": {"x": 0, "y": 0, "z": 100}, "velocity": {"x": 0, "y": 0}},
            {"shooter_character_net_guid": 100, "time_ms": 1900,
             "position": {"x": 0, "y": 0, "z": 100}, "velocity": {"x": 300, "y": 0}},
            {"shooter_character_net_guid": 200, "time_ms": 900,
             "position": {"x": 500, "y": 0, "z": 100}, "velocity": {"x": 0, "y": 0}},
            {"shooter_character_net_guid": 200, "time_ms": 1900,
             "position": {"x": 500, "y": 0, "z": 100}, "velocity": {"x": 0, "y": 0}},
        ]
        m = summarize_match(events, movement, header, subject)
        self.assertEqual(m["status"], "ok")
        self.assertEqual((m["map_name"], m["agent"], m["result"]), ("Haven", "Jett", "win"))
        self.assertEqual((m["score_own"], m["score_enemy"]), (2, 1))
        self.assertEqual((m["kills"], m["deaths"], m["kd"]), (1, 1, 1.0))
        self.assertEqual(m["shots"], 2)
        self.assertEqual(m["stop_rate_pct"], 50.0)
        self.assertEqual((m["hits"], m["head_hits"], m["hs_rate_pct"]), (2, 1, 50.0))

        # subject不一致は集計除外
        missing = summarize_match(events, movement, header,
                                  "99999999-8888-7777-6666-555555555555")
        self.assertEqual(missing["status"], "subject_not_found")
        agg = aggregate_matches([m, missing])
        self.assertEqual((agg["match_count"], agg["excluded_count"]), (1, 1))
        self.assertEqual(agg["by_map"]["Haven"]["kd"], 1.0)

        # パーサーコマンド展開と検証
        argv = build_parser_argv("dotnet Cli.dll export {input} -o {output}",
                                 Path("a.vrf"), Path("out"))
        self.assertEqual(argv, ["dotnet", "Cli.dll", "export", "a.vrf", "-o", "out"])
        with self.assertRaises(ValueError):
            build_parser_argv("dotnet Cli.dll export", Path("a.vrf"), Path("out"))

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "demos"
            cache = Path(td) / "cache"
            src.mkdir()
            (src / "match1.vrf").write_bytes(
                b"/Game/Maps/Triad/ +Ares-Core+release-13.10 "
                b'{"playerLoadouts":[{"subject":"' + subject.encode() +
                b'","characterId":"add6443a-41bd-e414-f6ad-e58d267f4e95"}]}'
            )
            # 未設定は例外にせず status で返す
            r = import_vrf_folder(src, cache, "", subject)
            self.assertEqual(r["status"], "parser_not_configured")
            r = import_vrf_folder(src, cache, "x {input} {output}", "")
            self.assertEqual(r["status"], "subject_not_configured")

            def fake_runner(argv, **kw):
                out = Path(argv[-1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "events.ndjson").write_text(
                    "\n".join(_json.dumps(e) for e in events), encoding="utf-8")
                (out / "movement.ndjson").write_text(
                    "\n".join(_json.dumps(e) for e in movement), encoding="utf-8")
                return _sp.CompletedProcess(argv, 0, stdout="", stderr="")

            r = import_vrf_folder(src, cache, "fake {input} {output}", subject,
                                  runner=fake_runner)
            self.assertEqual((r["status"], r["imported"], r["failed"]), ("ok", 1, 0))
            # 2回目はキャッシュ
            r = import_vrf_folder(src, cache, "fake {input} {output}", subject,
                                  runner=fake_runner)
            self.assertEqual(r["skipped_cached"], 1)
            # subjectがキャッシュJSONに含まれない
            cached = list(cache.glob("*.json"))
            self.assertEqual(len(cached), 1)
            self.assertNotIn(subject, cached[0].read_text(encoding="utf-8"))

            # パーサー失敗・タイムアウトは隔離される
            (src / "match2.vrf").write_bytes(b"dummy")
            def fail_runner(argv, **kw):
                return _sp.CompletedProcess(argv, 1, stdout="", stderr="boom")
            r = import_vrf_folder(src, cache, "fake {input} {output}", subject,
                                  runner=fail_runner)
            self.assertEqual(r["failed"], 1)
            def timeout_runner(argv, **kw):
                raise _sp.TimeoutExpired(argv, kw.get("timeout", 1))
            r = import_vrf_folder(src, cache, "fake {input} {output}", subject,
                                  runner=timeout_runner)
            self.assertEqual(r["failed"], 1)

            # ダッシュボード集計はキャッシュのみ読む
            data_dir = Path(td) / "data"
            (data_dir / "vrf").mkdir(parents=True)
            for p in cache.glob("*.json"):
                (data_dir / "vrf" / p.name).write_bytes(p.read_bytes())
            dash = compute_vrf(
                {"vrf_dir": str(src), "vrf_parser_command": "x {input} {output}",
                 "vrf_subject": subject},
                data_dir,
            )
            self.assertTrue(all(dash["configured"].values()))
            self.assertEqual(dash["aggregate"]["match_count"], 1)
            self.assertEqual(dash["files_found"], 2)
            # subject変更時は旧キャッシュを読まない
            dash2 = compute_vrf(
                {"vrf_dir": str(src), "vrf_parser_command": "x {input} {output}",
                 "vrf_subject": other},
                data_dir,
            )
            self.assertEqual(dash2["aggregate"]["match_count"], 0)

        # 同一PlayerStateに複数キャラクター（ラウンド切替等）でも全キルを数える
        events2 = events + [
            char_event(101, 10),
            {"type": "rpc_received", "time_ms": 9000,
             "function_name": "MulticastNotifyKilledEnemy",
             "payload": {"KillerCharacter": {"net_guid": 101},
                         "KilledCharacter": {"net_guid": 200}}},
            # WinningTeam=None の未確定ラウンドは敵スコアに加算しない
            {"type": "export_group_received", "export_group_path": "BombGameState",
             "payload": {"RoundResults": {"Updates": [
                 {"RoundNumber": 4, "WinningTeam": None}]}}},
        ]
        m2 = summarize_match(events2, movement, header, subject)
        self.assertEqual(m2["kills"], 2)
        self.assertEqual((m2["score_own"], m2["score_enemy"]), (2, 1))
        # movement欠損時はHS率を0%にせず未算出
        m3 = summarize_match(events, [], header, subject)
        self.assertIsNone(m3["hs_rate_pct"])
        self.assertIsNone(m3["stop_rate_pct"])


    def test_sensitivity_candidates(self) -> None:
        from aim_analyzer.analysis.sensitivity_candidates import (
            compute_sensitivity_candidates,
        )

        base_ms = 1767225600000  # 2026-01-01 JST付近
        day_ms = 86400000

        def run(i, cm360, score, day, scenario="ScenA"):
            return {
                "run_id": f"r{i}",
                "scenario": scenario,
                "score": score,
                "started_at_ms": base_ms + day * day_ms,
                "extra": {"summary": {"Horiz Sens": str(cm360), "Sens Scale": "cm/360", "DPI": "800"}},
            }

        # データなし・感度不明は候補を出さず必要量を明示
        empty = compute_sensitivity_candidates([])
        self.assertEqual(empty["status"], "insufficient")
        self.assertEqual(empty["candidates"], [])
        unknown = compute_sensitivity_candidates(
            [{"run_id": "x", "scenario": "S", "score": 100, "started_at_ms": base_ms,
              "extra": {"summary": {"Horiz Sens": "1.0", "Sens Scale": "UnknownGame"}}}]
        )
        self.assertEqual(unknown["unknown_sensitivity_runs"], 1)
        self.assertEqual(unknown["candidates"], [])

        # 現在感度データ不足（5ラン・1日）は断定しない
        few = compute_sensitivity_candidates([run(i, 40.0, 1000, 0) for i in range(5)])
        self.assertEqual(few["status"], "insufficient")
        self.assertEqual(few["candidates"], [])
        self.assertIn("10ラン以上", few["explanation"])

        # 十分な現在感度＋オーバーシュート偏り → 下げる方向（cm増）を優先
        runs = []
        i = 0
        for day in range(5):
            for scenario, score in (("ScenA", 1000), ("ScenB", 2000)):
                for _ in range(3):
                    runs.append(run(i, 40.0, score, day, scenario))
                    i += 1
        events = [
            {"run_id": r["run_id"], "overshoot_ratio": 0.30, "undershoot_ratio": 0.05}
            for r in runs for _ in range(2)
        ]
        ready = compute_sensitivity_candidates(runs, events)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["current"]["cm360"], 40.0)
        self.assertEqual(ready["candidates"][0]["cm360"], 42.0)
        self.assertEqual(ready["candidates"][0]["priority"], "primary")
        self.assertEqual(ready["candidates"][1]["cm360"], 44.0)
        ab = ready["candidates"][0]["ab_condition"]
        self.assertEqual(ab["condition_a_cm360"], 40.0)
        self.assertEqual(ab["condition_b_cm360"], 42.0)
        self.assertGreaterEqual(ab["min_runs_per_condition"], 20)
        self.assertEqual(ready["ab_test"]["candidate_cm360"], [42.0, 44.0])

        # 信号なし・履歴なし → 両方向±5%の探索候補で、変える必要があるとは言わない
        flat_events = [
            {"run_id": r["run_id"], "overshoot_ratio": 0.05, "undershoot_ratio": 0.05}
            for r in runs for _ in range(2)
        ]
        exploratory = compute_sensitivity_candidates(runs, flat_events)
        self.assertEqual(exploratory["status"], "exploratory")
        self.assertEqual(
            sorted(c["cm360"] for c in exploratory["candidates"]), [38.0, 42.0]
        )
        self.assertTrue(all(c["priority"] == "exploratory" for c in exploratory["candidates"]))

        # 履歴: 過去の低感度（44cm）がシナリオ調整済みで明確に上 → 下げる方向
        hist_runs = list(runs)
        j = 1000
        for day in range(-10, -5):
            for scenario, score in (("ScenA", 1100), ("ScenB", 2200)):
                for _ in range(3):
                    hist_runs.append(run(j, 44.0, score, day, scenario))
                    j += 1
        hist = compute_sensitivity_candidates(hist_runs, flat_events)
        self.assertEqual(hist["status"], "ready")
        self.assertEqual(hist["candidates"][0]["direction"], "lower_sensitivity")
        self.assertEqual(len(hist["history"]), 1)
        self.assertGreater(hist["history"][0]["adjusted_diff_pct"], 2.0)

        # VALORANT表記はcm/360換算され、候補にもVALORANT感度が付く
        val_runs = []
        for day in range(4):
            for k in range(4):
                val_runs.append({
                    "run_id": f"v{day}-{k}", "scenario": "ScenA", "score": 1000,
                    "started_at_ms": base_ms + day * day_ms,
                    "extra": {"summary": {"Horiz Sens": "0.25", "Sens Scale": "Valorant", "DPI": "800"}},
                })
        val = compute_sensitivity_candidates(val_runs, [])
        self.assertAlmostEqual(val["current"]["cm360"], 65.31, places=1)
        self.assertEqual(val["current"]["valorant_sens"], 0.25)
        for c in val["candidates"]:
            self.assertIsNotNone(c["valorant_sens"])

        # クラスタ連鎖防止: 1.4%刻みで徐々に変えても全融合しない
        chain = [run(2000 + k, 30.0 * (1.014 ** k), 1000, k % 5) for k in range(20)]
        chained = compute_sensitivity_candidates(chain, [])
        self.assertGreaterEqual(len(chained["history"]) + 1, 5)

        # 感度変更直後: 直近20ランの最頻値が現在感度になる
        switched = [run(3000 + k, 30.0, 1000, k % 7) for k in range(60)]
        switched += [run(3100 + k, 35.0, 1000, 10 + (k % 5)) for k in range(25)]
        # 時刻順を保証するため started_at_ms を単調化
        for idx, r in enumerate(switched):
            r["started_at_ms"] = base_ms + (idx // 10) * day_ms + idx
        sw = compute_sensitivity_candidates(switched, [])
        self.assertEqual(sw["current"]["cm360"], 35.0)

        # bool・非dict・空シナリオは弾く
        bad = compute_sensitivity_candidates(
            [None, {"run_id": "b", "scenario": "", "score": True,
                    "started_at_ms": base_ms, "extra": {"summary": []}}],
            None,
        )
        self.assertEqual(bad["status"], "insufficient")
        self.assertEqual(bad["candidates"], [])


if __name__ == "__main__":
    unittest.main()
