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
from aim_analyzer.analysis.metrics import angle_to_sector_8, compute_9_metrics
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


if __name__ == "__main__":
    unittest.main()
