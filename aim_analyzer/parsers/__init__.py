"""データ取り込みアダプター基底クラス（Phase 1〜3 共通インターフェース）"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from aim_analyzer.models import ConditionTags, RunRecord, UnifiedAimEvent


class BaseIngestAdapter(ABC):
    """練習トレーナー（KovaaK's）や実戦録画（VALORANT等）を統一スキーマへ変換する基底クラス"""

    source_name: str = "unknown"

    @abstractmethod
    def parse_file(
        self,
        file_path: Path,
        session_id: str,
        raw_samples: Optional[list[dict[str, Any]]] = None,
        tags: Optional[ConditionTags] = None,
    ) -> tuple[RunRecord, list[UnifiedAimEvent]]:
        """外部ファイルと任意のRaw Inputサンプルから RunRecord と UnifiedAimEvent 群を生成する。"""
        raise NotImplementedError
