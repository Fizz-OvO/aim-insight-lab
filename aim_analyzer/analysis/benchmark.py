"""ベンチマーク比較: 基準表JSONと自分のスコアをシナリオ別に照合する。

- 基準表は自動取得しない。利用者が出典を確認して
  ``data/benchmarks/*.json`` に置いた表だけを読む（再配布可否が
  不明な閾値を同梱しないため）。
- シナリオ名は完全一致のみ。似た名前への推測マッチはしない。
- ランク判定は自己ベスト（PB）基準。あわせて直近中央値も出し、
  PBが古い偶然の一発でないか見られるようにする。
- ランが少なすぎるシナリオは判定せず「データ不足」と明示する。
- 総合Energy等の公式集計は、計算規則を確認できるまで実装しない。
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

JST = timezone(timedelta(hours=9))

MIN_RUNS = 3
MAX_TABLE_BYTES = 1_000_000


def validate_table(raw: Any) -> tuple[Optional[dict[str, Any]], list[str]]:
    """基準表dictを検証し、正規化した表とエラー一覧を返す（純粋関数）。"""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, ["基準表はJSONオブジェクトである必要があります"]
    name_raw = raw.get("name")
    name = name_raw.strip() if isinstance(name_raw, str) else ""
    if not name:
        errors.append("name は空でない文字列である必要があります")
    ranks_raw = raw.get("ranks")
    ranks: list[str] = []
    if isinstance(ranks_raw, list) and ranks_raw and all(
        isinstance(r, str) and r.strip() for r in ranks_raw
    ):
        ranks = [r.strip() for r in ranks_raw]
    else:
        errors.append("ranks は空でない文字列の配列である必要があります")
    if len(set(ranks)) != len(ranks):
        errors.append("ranks に重複があります")

    scenarios: dict[str, dict[str, Any]] = {}
    scenarios_raw = raw.get("scenarios")
    if not isinstance(scenarios_raw, dict) or not scenarios_raw:
        errors.append("scenarios は空でないオブジェクトである必要があります")
        scenarios_raw = {}
    for raw_key, entry in (scenarios_raw.items() if ranks else []):
        if not isinstance(raw_key, str) or not raw_key.strip() or not isinstance(entry, dict):
            errors.append(f"scenarios[{raw_key!r}] の形式が不正です")
            continue
        scenario = raw_key.strip()
        if scenario in scenarios:
            errors.append(f"scenarios[{scenario!r}] が重複しています")
            continue
        thresholds_raw = entry.get("thresholds")
        thresholds: list[float] = []
        ok = isinstance(thresholds_raw, list) and len(thresholds_raw) == len(ranks)
        if ok:
            for v in thresholds_raw:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    ok = False
                    break
                fv = float(v)
                if not math.isfinite(fv) or fv <= 0:
                    ok = False
                    break
                thresholds.append(fv)
        if not ok:
            errors.append(
                f"{scenario}: thresholds は ranks と同数（{len(ranks)}件）の正の数である必要があります"
            )
            continue
        if any(b <= a for a, b in zip(thresholds, thresholds[1:])):
            errors.append(f"{scenario}: thresholds は昇順である必要があります")
            continue
        scenarios[scenario] = {
            "category": entry.get("category").strip() if isinstance(entry.get("category"), str) and entry.get("category").strip() else None,
            "thresholds": thresholds,
        }
    def _opt(key: str) -> Optional[str]:
        v = raw.get(key)
        if v is None:
            return None
        if not isinstance(v, str):
            errors.append(f"{key} は文字列である必要があります")
            return None
        return v.strip() or None

    version = _opt("version")
    source_url = _opt("source_url")
    if source_url is not None:
        parsed = urlparse(source_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            errors.append("source_url は http(s):// 形式のURLである必要があります")
    retrieved_at = _opt("retrieved_at")
    if errors:
        return None, errors
    return {
        "name": name,
        "version": version,
        "source_url": source_url,
        "retrieved_at": retrieved_at,
        "ranks": ranks,
        "scenarios": scenarios,
    }, []


def load_benchmark_tables(directory: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """data/benchmarks/*.json を読み、検証済みの表とエラーを返す。"""
    tables: list[dict[str, Any]] = []
    errors: list[str] = []
    if not directory.is_dir():
        return tables, errors
    for path in sorted(directory.glob("*.json")):
        try:
            if path.stat().st_size > MAX_TABLE_BYTES:
                errors.append(f"{path.name}: 1MBを超えるため読み込みません")
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{path.name}: 読み込めません（{exc.__class__.__name__}）")
            continue
        table, errs = validate_table(raw)
        if table is None:
            errors.extend(f"{path.name}: {e}" for e in errs)
        else:
            table["file"] = path.name
            tables.append(table)
    return tables, errors


def _rank_for(score: float, ranks: list[str], thresholds: list[float]) -> dict[str, Any]:
    """スコアが到達している最高ランクと、次ランクまでの差を返す。"""
    achieved: Optional[int] = None
    for i, th in enumerate(thresholds):
        if score >= th:
            achieved = i
    next_idx = 0 if achieved is None else achieved + 1
    if next_idx >= len(ranks):
        return {
            "rank_index": achieved if achieved is not None else -1,
            "rank": ranks[achieved] if achieved is not None else None,
            "next_rank": None,
            "next_threshold": None,
            "gap_pct": None,
            "progress_in_band_pct": 100.0,
        }
    next_th = thresholds[next_idx]
    band_lo = thresholds[achieved] if achieved is not None else 0.0
    band = next_th - band_lo
    return {
        "rank_index": achieved if achieved is not None else -1,
        "rank": ranks[achieved] if achieved is not None else None,
        "next_rank": ranks[next_idx],
        "next_threshold": next_th,
        "gap_pct": max(0.1, round((next_th - score) / score * 100.0, 1)) if score > 0 else None,
        "progress_in_band_pct": (
            round(max(0.0, min(100.0, (score - band_lo) / band * 100.0)), 1)
            if band > 0 else None
        ),
    }


def _scenario_stats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scores: list[float] = []
    by_day: dict[Any, list[float]] = defaultdict(list)
    pb_score: Optional[float] = None
    pb_day = None
    for r in runs:
        raw_score = r.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        score = float(raw_score)
        if not math.isfinite(score) or score <= 0:
            continue
        scores.append(score)
        day = None
        raw_ts = r.get("started_at_ms")
        if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
            try:
                day = datetime.fromtimestamp(float(raw_ts) / 1000.0, tz=JST).date()
            except (OverflowError, OSError, ValueError):
                day = None
        if day is not None:
            by_day[day].append(score)
        if pb_score is None or score > pb_score:
            pb_score = score
            pb_day = day
    days = sorted(by_day)
    recent_days = days[-7:]
    return {
        "run_count": len(scores),
        "day_count": len(days),
        "personal_best": round(pb_score, 2) if pb_score is not None else None,
        "_pb_raw": pb_score,
        "pb_day": pb_day.isoformat() if pb_day else None,
        "recent_median_score": (
            round(median([median(by_day[d]) for d in recent_days]), 2)
            if recent_days else None
        ),
        "last_day": days[-1].isoformat() if days else None,
    }


def compute_benchmarks(
    runs: Iterable[dict[str, Any]],
    tables: list[dict[str, Any]],
    load_errors: Optional[list[str]] = None,
) -> dict[str, Any]:
    """ラン一覧と基準表からシナリオ別ランク判定を返す（純粋関数）。"""
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        scenario = str(r.get("scenario") or "").strip()
        if scenario:
            by_scenario[scenario].append(r)

    out_tables: list[dict[str, Any]] = []
    for table in tables:
        ranks = table["ranks"]
        rows: list[dict[str, Any]] = []
        ranked = 0
        for scenario, entry in table["scenarios"].items():
            stats = _scenario_stats(by_scenario.get(scenario, []))
            pb_raw = stats.pop("_pb_raw", None)
            row: dict[str, Any] = {
                "scenario": scenario,
                "category": entry.get("category"),
                **stats,
            }
            if stats["run_count"] < MIN_RUNS or pb_raw is None:
                row.update(
                    status="insufficient",
                    label="データ不足",
                    rank_index=None,
                    rank=None,
                    next_rank=ranks[0],
                    next_threshold=entry["thresholds"][0],
                    gap_pct=None,
                    progress_in_band_pct=None,
                    explanation=(
                        f"判定には最低{MIN_RUNS}ラン必要です"
                        f"（現在{stats['run_count']}ラン）。"
                    ),
                )
            else:
                judged = _rank_for(pb_raw, ranks, entry["thresholds"])
                ranked += 1
                if judged["next_rank"] is None:
                    explanation = "最高ランク帯に到達しています（PB基準）。"
                elif judged["rank"] is None:
                    explanation = (
                        f"最低ランク{judged['next_rank']}まで"
                        f"あとPB比+{judged['gap_pct']}%必要です。"
                    )
                else:
                    explanation = (
                        f"次ランク{judged['next_rank']}まで"
                        f"あとPB比+{judged['gap_pct']}%必要です。"
                    )
                row.update(status="ranked", label=judged["rank"] or "ランク外",
                           explanation=explanation, **judged)
            rows.append(row)
        # 次ランクに近い順（gap_pct小さい順）、データ不足は最後
        rows.sort(key=lambda r: (
            r["status"] != "ranked",
            r["gap_pct"] if r["gap_pct"] is not None else float("inf"),
            str(r["scenario"]),
        ))
        # セット全体: 最低シナリオのランクが全体ランク（evxl等の表示方式）。
        # 次の全体ランクまでは、最低帯シナリオの中で最大の不足%が律速になる。
        if ranked == len(rows) and rows:
            min_idx = min(int(r["rank_index"]) for r in rows)
            overall_rank = ranks[min_idx] if min_idx >= 0 else None
            if min_idx + 1 < len(ranks):
                overall_next = ranks[min_idx + 1]
                overall_gap = max(
                    float(r["gap_pct"]) for r in rows
                    if int(r["rank_index"]) == min_idx and r["gap_pct"] is not None
                )
            else:
                overall_next = None
                overall_gap = None
            overall = {
                "status": "ranked",
                "rank": overall_rank,
                "label": overall_rank or "ランク外",
                "next_rank": overall_next,
                "gap_pct": overall_gap,
            }
        else:
            overall = {
                "status": "insufficient",
                "rank": None,
                "label": "データ不足",
                "next_rank": None,
                "gap_pct": None,
            }
        out_tables.append({
            "overall": overall,
            "name": table["name"],
            "version": table.get("version"),
            "source_url": table.get("source_url"),
            "retrieved_at": table.get("retrieved_at"),
            "file": table.get("file"),
            "ranks": ranks,
            "rows": rows,
            "scenario_count": len(rows),
            "ranked_count": ranked,
        })

    return {
        "tables": out_tables,
        "load_errors": load_errors or [],
        "criteria": {"min_runs": MIN_RUNS},
        "note": (
            "ランクは自己ベスト（PB）基準です。直近中央値と大きく離れている場合は"
            "過去の一発の可能性があります。総合Energy等の公式集計は未対応です。"
            "基準表は data/benchmarks/*.json に置いたものだけを使います。"
        ),
    }
