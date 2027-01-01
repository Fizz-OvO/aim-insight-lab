"""KovaaK's サマリーの感度表記を cm/360 に正規化する。

Sens Scale が cm/360 以外（Valorant 等）のときも、DPI とゲームごとの
yaw（1カウントあたりの回転角 ÷ ゲーム内感度）から換算する。
判別できない場合は既定値で埋めず None（不明）を返す。
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

# 1カウントあたりの回転角(deg) ÷ ゲーム内感度。キーは正規化済み Sens Scale。
YAW: dict[str, float] = {
    "valorant": 0.07,
    "csgo": 0.022,
    "cs:go": 0.022,
    "cs2": 0.022,
    "counter-strike2": 0.022,
    "source": 0.022,
    "quake/source": 0.022,
    "quake": 0.022,
    "apex": 0.022,
    "apexlegends": 0.022,
    "overwatch": 0.0066,
    "overwatch2": 0.0066,
}


def _normalize_scale(scale: Any) -> str:
    return re.sub(r"\s+", "", str(scale or "").strip().lower())


def _to_float(value: Any) -> Optional[float]:
    try:
        v = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def to_cm360(
    summary: dict[str, Any] | None,
    default_dpi: Optional[float] = None,
) -> Optional[float]:
    """KovaaK's サマリーから cm/360 を返す。判別できなければ None。"""
    if not summary:
        return None
    sens = _to_float(summary.get("Horiz Sens"))
    if sens is None:
        return None
    scale = _normalize_scale(summary.get("Sens Scale"))
    if "cm/360" in scale or scale == "cm360":
        return sens
    yaw = YAW.get(scale)
    if yaw is None:
        return None
    dpi = _to_float(summary.get("DPI")) or _to_float(default_dpi)
    if dpi is None:
        return None
    return 360.0 * 2.54 / (yaw * sens * dpi)


def has_sensitivity_info(summary: dict[str, Any] | None) -> bool:
    """サマリーに感度情報（Horiz Sens）があるか。あるのに換算できない場合は不明扱いにする。"""
    return bool(summary) and _to_float(summary.get("Horiz Sens")) is not None
