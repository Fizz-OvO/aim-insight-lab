"""Windows Raw Input ロガー単体起動CLI（自動監視モード／手動計測モード）"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aim_analyzer.db import AimDatabase
from aim_analyzer.logger.process_watcher import ProcessAutoRecorder
from aim_analyzer.parsers.kovaaks_scanner import KovaaksFolderWatcher
from aim_analyzer.settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Windows Raw Input 操作ロガー ＆ KovaaK's自動スキャン")
    parser.add_argument(
        "--mode",
        choices=["watch", "manual"],
        default="watch",
        help="watch: KovaaK's/VALORANTの起動終了を自動検知 / manual: 即時計測開始",
    )
    parser.add_argument(
        "--app",
        default="kovaaks",
        help="manualモード時のアプリ名（kovaaks / valorant）",
    )
    parser.add_argument(
        "--stats-dir",
        default="",
        help="KovaaK's Stats フォルダパス（省略時は自動検出／保存済み設定を使用）",
    )
    parser.add_argument(
        "--no-stats-scan",
        action="store_true",
        help="KovaaK's Stats フォルダの自動スキャンを無効化する",
    )
    args = parser.parse_args()

    def on_status(state: str, sid: str | None) -> None:
        print(f"\n[{time.strftime('%H:%M:%S')}] ロガー状態変化: {state} (session={sid})")

    db = AimDatabase()
    rec = ProcessAutoRecorder(db=db, on_status_change=on_status)

    watcher: KovaaksFolderWatcher | None = None
    if not args.no_stats_scan:
        settings = load_settings()
        target_dir = args.stats_dir or str(settings.get("kovaaks_stats_dir") or "")
        if target_dir:
            def on_scan(summary) -> None:
                if summary.imported_runs > 0:
                    print(
                        f"\n[{time.strftime('%H:%M:%S')}] KovaaK's CSV自動取込: "
                        f"+{summary.imported_runs}ラン / Raw突合イベント +{summary.inserted_events}件"
                    )

            watcher = KovaaksFolderWatcher(db=db, stats_dir=target_dir, on_scan=on_scan)
            watcher.start()
            print(f"KovaaK's Stats 自動スキャン開始: {target_dir}")
        else:
            print("KovaaK's Stats フォルダが未検出のため、CSV自動スキャンはスキップしました（--stats-dir で指定可能）。")

    try:
        if args.mode == "watch":
            print("プロセス自動監視を開始しました（Ctrl+Cで終了）...")
            rec.start_watching()
        else:
            sess = rec.start_manual_recording(app_name=args.app)
            print(f"手動計測を開始しました: {sess.session_id} -> {sess.raw_log_path}（Ctrl+Cで終了）")

        while True:
            time.sleep(2.0)
            st = rec.get_status()
            if st["recording"]:
                print(
                    f"\r記録中 ({st['active_app']}) | サンプル数: {st['event_count']}",
                    end="",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n終了処理中...")
    finally:
        if watcher:
            watcher.stop()
        rec.stop_watching()
        print("ロガーおよびStats自動スキャンを安全に停止しました。")


if __name__ == "__main__":
    main()
