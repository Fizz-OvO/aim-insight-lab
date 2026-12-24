"""Phase 1 安全再計算スクリプト：既存DBをバックアップした上でRawログ紐付け済みランを新ロジックで再解析する"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aim_analyzer.analysis.metrics import build_unified_events
from aim_analyzer.config import RAW_LOG_DIR
from aim_analyzer.db import AimDatabase
from aim_analyzer.logger.raw_input import load_raw_jsonl
from aim_analyzer.models import ConditionTags
from aim_analyzer.parsers.kovaaks import KovaaksParsedRun, match_raw_log_to_run, parse_kovaaks_csv


def recompute_existing_events(db: AimDatabase | None = None) -> dict[str, Any]:
    """
    既存DBのバックアップを作成してから、Raw Input ログが存在するランのイベントのみを
    Phase 1 の新信号処理・物理単位(deg)・境界クリッピングで安全に再計算する。
    """
    database = db or AimDatabase()
    backup_path = database.backup_db(suffix="pre_phase1_bak")

    raw_files = sorted(RAW_LOG_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    raw_cache: dict[str, list[dict[str, Any]]] = {}
    for rf in raw_files:
        samples = load_raw_jsonl(rf)
        if samples:
            raw_cache[str(rf.resolve())] = samples

    runs = database.list_runs(limit=100_000)
    recomputed_runs = 0
    total_new_events = 0
    touched_scenarios: set[str] = set()

    for r in runs:
        run_start = int(r["started_at_ms"])
        run_dur = float(r["duration_sec"] or 60.0)
        run_end = int(run_start + run_dur * 1000)

        # 対象ランの時刻を包含する Raw Input ログを探索
        matched_samples: list[dict[str, Any]] = []
        csv_path_str = r.get("csv_path")
        parsed_run: KovaaksParsedRun | None = None

        if csv_path_str and Path(csv_path_str).exists():
            try:
                parsed_run = parse_kovaaks_csv(csv_path_str)
            except Exception:
                parsed_run = None

        if parsed_run is None:
            parsed_run = KovaaksParsedRun(
                run_id=r["run_id"],
                scenario=r["scenario"],
                started_at_ms=run_start,
                duration_sec=run_dur,
                score=float(r["score"]),
                kills=int(r.get("kills") or 0),
                accuracy=r.get("accuracy"),
                avg_ttk_ms=r.get("avg_ttk_ms"),
                csv_path=str(csv_path_str or ""),
                summary_raw=(r.get("extra") or {}).get("summary") or {},
            )

        for samples in raw_cache.values():
            t0 = int(samples[0].get("t", 0))
            t1 = int(samples[-1].get("t", 0))
            if t1 < run_start or t0 > run_end:
                continue
            clipped = match_raw_log_to_run(samples, parsed_run)
            if clipped:
                matched_samples = clipped
                break

        if not matched_samples:
            continue

        sess = database.get_session(r["session_id"])
        sess_start = int(sess["started_at_ms"]) if sess else run_start
        tags = ConditionTags.from_dict(sess["tags"]) if sess else ConditionTags()

        new_events = build_unified_events(
            raw_samples=matched_samples,
            session_id=r["session_id"],
            session_start_ms=sess_start,
            scenario=r["scenario"],
            source=r["source"],
            tags=tags,
            kovaaks_run=parsed_run,
        )
        if not new_events:
            continue

        # 該当ランの旧イベントのみ差し替え（他のランやデータは一切変更しない）
        with database.connect() as conn:
            conn.execute("DELETE FROM events WHERE run_id = ?", (r["run_id"],))
        inserted = database.insert_events(new_events, run_id=r["run_id"])
        recomputed_runs += 1
        total_new_events += inserted
        touched_scenarios.add(r["scenario"])

    for sc in touched_scenarios:
        database.recompute_percentiles(sc)

    return {
        "backup_path": str(backup_path) if backup_path else None,
        "recomputed_runs": recomputed_runs,
        "total_new_events": total_new_events,
        "scenarios_updated": len(touched_scenarios),
    }


if __name__ == "__main__":
    result = recompute_existing_events()
    print("Phase 1 再計算完了:", result)
