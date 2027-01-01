"""Raw Input ログの受信間隔を実測する診断スクリプト。

使い方: python scripts/check_raw_interval.py data\\raw_logs\\raw_XXXX.jsonl(.gz)

Windows 11 では背面受信（RIDEV_INPUTSINK）の Raw Input が間引かれる可能性が
指摘されている。プレイ中のログで中央値が約8msなら間引きの疑い、約1ms以下なら
問題なしの目安。ただしこれは「アプリから見た受信間隔」であり、USB上の
ポーリング周期そのものの保証ではない。新形式ログ（t_us あり）では
マイクロ秒精度、旧形式（t のみ）ではミリ秒精度で測る。
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path


def load_move_timestamps_us(path: Path) -> tuple[list[int], str]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    stamps_us: list[int] = []
    stamps_ms: list[int] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if '"move"' not in line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("type") != "move":
                    continue
                if rec.get("t_us") is not None:
                    stamps_us.append(int(rec["t_us"]))
                elif rec.get("t") is not None:
                    stamps_ms.append(int(rec["t"]) * 1000)
            except (json.JSONDecodeError, TypeError, ValueError, OverflowError):
                continue
    # 混在時はµs精度の記録だけを使う（ms切り捨てと混ぜると偽の微小間隔が出る）
    if stamps_us:
        return sorted(stamps_us), "us"
    return sorted(stamps_ms), "ms"


def summarize_intervals_us(stamps_us: list[int]) -> dict[str, float]:
    stamps_us = sorted(stamps_us)
    all_diffs = [
        b - a for a, b in zip(stamps_us, stamps_us[1:]) if 0 <= b - a <= 50_000
    ]
    # バッチ配信では同時刻（0差）が大量に出て中央値を押し下げるため、
    # 中央値等は正の間隔で測り、0差の割合を別に報告する
    diffs = [d for d in all_diffs if d > 0]
    if len(diffs) < 500:
        raise ValueError("移動サンプルが不足しています（500件未満）")
    diffs.sort()
    n = len(diffs)

    def pct(p: float) -> float:
        return diffs[min(n - 1, int(n * p))] / 1000.0

    return {
        "count": float(n),
        "median_ms": pct(0.5),
        "p99_ms": pct(0.99),
        "le_2ms_ratio": sum(1 for d in diffs if d <= 2_000) / n,
        "ge_7ms_ratio": sum(1 for d in diffs if d >= 7_000) / n,
        "zero_ratio": (len(all_diffs) - n) / len(all_diffs) if all_diffs else 0.0,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    stamps, precision = load_move_timestamps_us(Path(argv[1]))
    try:
        s = summarize_intervals_us(stamps)
    except ValueError as exc:
        print(str(exc))
        return 1
    print(f"精度={precision} 件数={int(s['count'])} 中央値={s['median_ms']:.3f}ms "
          f"99%点={s['p99_ms']:.3f}ms 2ms以下={s['le_2ms_ratio']:.1%} "
          f"7ms以上={s['ge_7ms_ratio']:.1%} 同時刻={s['zero_ratio']:.1%}")
    if s["median_ms"] >= 7.0:
        print("目安: 中央値が約8ms付近です。背面受信の間引き（約125Hz相当）の疑いがあります。")
    elif s["median_ms"] <= 2.0:
        print("目安: 中央値が2ms以下です。大きな間引きは見えません。")
    else:
        print("目安: 中間的な値です。プレイ中か否か、マウスの移動速度でも変わります。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
