"""OS 非依存の Raw Input JSONL / GZIP 読み書き・圧縮ユーティリティ"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, Optional

from aim_analyzer.config import RAW_LOG_DIR


def load_raw_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """記録済み JSONL（および .jsonl.gz 圧縮済み）Raw Input ログを透過的に読み込む。"""
    p = Path(path)
    samples: list[dict[str, Any]] = []
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if any("seq" in s for s in samples):
        samples.sort(key=lambda s: (int(s.get("t", 0)), int(s.get("seq", 0))))
    return samples


def compress_old_raw_logs(
    raw_dir: Path | None = None,
    active_log_path: Optional[str] = None,
    min_age_hours: float = 0.0,
) -> dict[str, Any]:
    """
    記録中でない .jsonl ファイルを .jsonl.gz へ圧縮し、元ファイルを安全に置き換える。
    """
    target_dir = raw_dir or RAW_LOG_DIR
    if not target_dir.exists():
        return {"compressed_count": 0, "saved_bytes": 0, "saved_mb": 0.0, "renamed_map": {}}

    active_resolved = str(Path(active_log_path).resolve()).lower() if active_log_path else None
    now_ts = time.time()
    compressed = 0
    saved_bytes = 0
    renamed_map: dict[str, str] = {}

    for p in sorted(target_dir.glob("*.jsonl")):
        if active_resolved and str(p.resolve()).lower() == active_resolved:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if min_age_hours > 0 and (now_ts - st.st_mtime) < min_age_hours * 3600.0:
            continue

        gz_path = p.with_suffix(".jsonl.gz")
        orig_size = st.st_size
        with p.open("rb") as f_in, gzip.open(gz_path, "wb", compresslevel=6) as f_out:
            while True:
                chunk = f_in.read(65536)
                if not chunk:
                    break
                f_out.write(chunk)
        new_size = gz_path.stat().st_size
        p.unlink()
        compressed += 1
        saved_bytes += max(0, orig_size - new_size)
        renamed_map[str(p)] = str(gz_path)

    return {
        "compressed_count": compressed,
        "saved_bytes": saved_bytes,
        "saved_mb": round(saved_bytes / (1024 * 1024), 2),
        "renamed_map": renamed_map,
    }
