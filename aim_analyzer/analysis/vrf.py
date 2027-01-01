"""VALORANT .vrf 連携: 外部パーサーを別プロセスで実行し、本人スタッツを集計する。

- .vrf の解析自体は同梱しない。利用者が設定した外部パーサー
  （ValorantReplayParser の CliReader 等）を別プロセスで実行し、
  その出力（events.ndjson / movement.ndjson）だけを読む。
  パーサーが落ちても本体は落とさず、ファイル単位で失敗を隔離する。
- 本人特定は設定の subject UUID 照合のみ。.vrf 内に Riot ID 文字列は
  無いため、subject 未設定・不一致の試合は集計に入れない。
  subject の値はサマリーJSONに保存しない（キャッシュ名はハッシュ）。
- 感度・DPI は .vrf に含まれないため扱わない。
- HS率は着弾点と武器ダメージ表からの推定、停止率は射撃時刻の
  移動速度（<30）割合。取れない項目は None のまま未対応と明示する。
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

MAP_CODENAMES = {
    "Rook": "Corrode",
    "Plummet": "Summit",
    "Infinity": "Abyss",
    "Triad": "Haven",
    "Jam": "Lotus",
    "Juliett": "Sunset",
    "Duality": "Bind",
    "Port": "Icebox",
    "Bonsai": "Split",
    "Ascent": "Ascent",
    "Foxtrot": "Breeze",
    "Canyon": "Fracture",
    "Pitt": "Pearl",
}

AGENT_IDS = {
"e370fa57-4757-3604-3648-499e1f642d3f": "Gekko",
    "dade69b4-4f5a-8528-247b-219e5a1facd6": "Fade",
    "5f8d3a7f-467b-97f3-062c-13acf203c006": "Breach",
    "cc8b64c8-4b25-4ff9-6e7f-37b4da43d235": "Deadlock",
    "b444168c-4e35-8076-db47-ef9bf368f384": "Tejo",
    "f94c3b30-42be-e959-889c-5aa313dba261": "Raze",
    "22697a3d-45bf-8dd7-4fec-84a9e28c69d7": "Chamber",
    "601dbbe7-43ce-be57-2a40-4abd24953621": "KAY/O",
    "6f2a04ca-43e0-be17-7f36-b3908627744d": "Skye",
    "117ed9e3-49f3-6512-3ccf-0cada7e3823b": "Cypher",
    "320b2a48-4d9b-a075-30f1-1f93a9b638fa": "Sova",
    "7c8a4701-4de6-9355-b254-e09bc2a34b72": "Miks",
    "1e58de9c-4950-5125-93e9-a0aee9f98746": "Killjoy",
    "95b78ed7-4637-86d9-7e41-71ba8c293152": "Harbor",
    "efba5359-4016-a1e5-7626-b1ae76895940": "Vyse",
    "707eab51-4836-f488-046a-cda6bf494859": "Viper",
    "ddd5a15c-4fbe-42fa-3789-11a55ca5ee04": "Hush",
    "eb93336a-449b-9c1b-0a54-a891f7921d69": "Phoenix",
    "92eeef5d-43b5-1d4a-8d03-b3927a09034b": "Veto",
    "41fb69c1-4189-7b37-f117-bcaf1e96f1bf": "Astra",
    "9f0d8ba9-4140-b941-57d3-a7ad57c6b417": "Brimstone",
    "0e38b510-41a8-5780-5e8f-568b2a4f2d6c": "Iso",
    "1dbf2edd-4729-0984-3115-daa5eed44993": "Clove",
    "bb2a4828-46eb-8cd1-e765-15848195d751": "Neon",
    "7f94d92c-4234-0a36-9646-3a87eb8b5c89": "Yoru",
    "df1cb487-4902-002e-5c17-d28e83e78588": "Waylay",
    "569fdd95-4d10-43ab-ca70-79becc718b46": "Sage",
    "a3bfb853-43b2-7238-a4f1-ad90e9e46bcc": "Reyna",
    "8e253930-4c05-31dd-1b6c-968525494517": "Omen",
    "add6443a-41bd-e414-f6ad-e58d267f4e95": "Jett",

}

GUN_CATS = {"sidearm", "rifle", "smg", "sniper", "shotgun", "heavy"}
STOP_SPEED = 30.0
MAX_FILES_PER_IMPORT = 20
DEFAULT_TIMEOUT_SEC = 600
HEADER_SCAN_BYTES = 300_000

# 武器ダメージ表（胴体ダメージ, ヘッド倍率）。着弾部位の推定に使う。
WEAPON_TABLE = {
    "DmgType_AK": (40, 4.0),
    "DmgType_ACR": (39, 4.0),
    "DmgType_Glock": (26, 3.0),
    "DmgType_Luger": (30, 3.5),
    "DmgType_Revolver": (55, 2.89),
    "DmgType_LeverAction": (101, 2.0),
    "DmgType_BoltAction": (150, 1.7),
    "DmgType_DMR": (65, 3.0),
    "DmgType_Carbine": (26, 3.0),
    "DmgType_Vector": (27, 2.48),
    "DmgType_AssaultRifleBurst": (35, 4.0),
}

_SUBJECT_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def is_valid_subject(value: Any) -> bool:
    return isinstance(value, str) and bool(_SUBJECT_RE.match(value.strip()))


def parse_header(data: bytes) -> dict[str, Any]:
    """ .vrf 先頭部からマップcodename・ビルド・playerLoadouts を読む（純粋関数）。"""
    head = data[:HEADER_SCAN_BYTES]
    map_m = re.search(rb"/Game/Maps/([A-Za-z]+)/", head[:4000])
    build_m = re.search(rb"\+Ares-Core\+([A-Za-z0-9.\-]+)", head[:4000])
    codename = map_m.group(1).decode("ascii", "ignore") if map_m else None
    loadouts: list[dict[str, Any]] = []
    idx = head.find(b'"playerLoadouts"')
    if idx >= 0:
        arr_start = head.find(b"[", idx)
        if arr_start >= 0:
            depth = 0
            in_str = False
            esc = False
            end = None
            for i in range(arr_start, len(head)):
                c = head[i:i + 1]
                if esc:
                    esc = False
                    continue
                if c == b"\\":
                    esc = True
                    continue
                if c == b'"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if c == b"[":
                    depth += 1
                elif c == b"]":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end is not None:
                try:
                    parsed = json.loads(head[arr_start:end])
                except (json.JSONDecodeError, UnicodeDecodeError):
                    parsed = []
                for pl in parsed if isinstance(parsed, list) else []:
                    if not isinstance(pl, dict):
                        continue
                    char_id = str(pl.get("characterId") or "").lower()
                    loadouts.append({
                        "subject": pl.get("subject"),
                        "character_id": char_id or None,
                        "agent": AGENT_IDS.get(char_id),
                    })
    return {
        "map_codename": codename,
        "map_name": MAP_CODENAMES.get(codename) if codename else None,
        "build": build_m.group(1).decode("ascii", "ignore") if build_m else None,
        "loadouts": loadouts,
    }


def _region_of(icon: Optional[str], dmg: Optional[float], rel_z: float) -> str:
    key = (icon or "").split("/")[-1].split(".")[0]
    if key in WEAPON_TABLE and dmg:
        base, hm = WEAPON_TABLE[key]
        ratio = float(dmg) / base
        if ratio >= hm * 0.75:
            return "head"
        if ratio <= 0.80:
            return "leg"
        return "body" if rel_z >= 25 else "leg"
    return "head" if rel_z >= 60 else "body" if rel_z >= 15 else "leg"


def _merge_fastarray(store: dict[Any, dict[str, Any]], fa: Any) -> None:
    if not isinstance(fa, dict):
        return
    for upd in fa.get("Updates") or []:
        if not isinstance(upd, dict):
            continue
        idx = upd.get("Index")
        if idx is None:
            continue
        cur = store.setdefault(idx, {})
        for k, v in upd.items():
            if k != "Index":
                cur[k] = v


def summarize_match(
    events: Iterable[dict[str, Any]],
    movement: Iterable[dict[str, Any]],
    header: dict[str, Any],
    subject: str,
) -> dict[str, Any]:
    """パーサー出力（events/movement）とヘッダーから本人1試合分を集計する（純粋関数）。

    subject が試合内にいなければ status="subject_not_found" で数値は出さない。
    """
    subject = (subject or "").strip().lower()
    players: dict[Any, dict[str, Any]] = {}       # ps_guid -> {subject, tier}
    char_to_ps: dict[Any, Any] = {}
    shots: list[dict[str, Any]] = []
    damage: list[dict[str, Any]] = []
    kills: list[dict[str, Any]] = []
    declared: dict[Any, Any] = {}                  # round_number -> WinningTeam
    combat: dict[Any, dict[Any, dict[str, Any]]] = {}

    for e in events:
        if not isinstance(e, dict):
            continue
        etype = e.get("type")
        if etype == "valorant_shot_received":
            s = e.get("shot") or {}
            shots.append({
                "t": e.get("time_ms"),
                "ps": (s.get("firing_player_state") or {}).get("net_guid"),
                "cat": (s.get("equippable") or {}).get("category"),
                "eq": (s.get("equippable") or {}).get("name"),
            })
            continue
        payload = e.get("payload") or {}
        if etype == "rpc_received":
            fn = e.get("function_name")
            if fn in ("MulticastNotifyDamage_Point", "MulticastNotifyDamage_Base"):
                damage.append({
                    "t": e.get("time_ms"),
                    "damager_ps": (payload.get("DamagerPlayerState") or {}).get("net_guid"),
                    "victim_char": (payload.get("Character") or {}).get("net_guid"),
                    "dmg": payload.get("DamageDealt"),
                    "killed": bool(payload.get("DamageKilledTarget")),
                    "impact": payload.get("DamageImpactLocation"),
                    "icon": (payload.get("DamageIcon") or {}).get("path"),
                    "point": fn == "MulticastNotifyDamage_Point",
                })
            elif fn == "MulticastNotifyKilledEnemy":
                kills.append({
                    "t": e.get("time_ms"),
                    "killer_char": (payload.get("KillerCharacter") or {}).get("net_guid"),
                    "killed_char": (payload.get("KilledCharacter") or {}).get("net_guid"),
                })
            continue
        if etype != "export_group_received":
            continue
        path = e.get("export_group_path") or ""
        if "RoundResults" in payload:
            rr = payload.get("RoundResults") or {}
            for upd in rr.get("Updates") or []:
                if (isinstance(upd, dict) and upd.get("RoundNumber") is not None
                        and upd.get("WinningTeam")):
                    declared[upd["RoundNumber"]] = upd["WinningTeam"]
        if "BombPlayerState" in path:
            rec = players.setdefault(e.get("actor_net_guid"), {})
            if "Subject" in payload:
                rec["subject"] = payload["Subject"]
            if "CompetitiveTier" in payload:
                rec["tier"] = payload["CompetitiveTier"]
        elif "Bomb_CombatReportComponent" in path:
            rounds = combat.setdefault(e.get("outer_net_guid"), {})
            rfa = payload.get("Rounds")
            if isinstance(rfa, dict):
                for upd in rfa.get("Updates") or []:
                    if not isinstance(upd, dict) or upd.get("Index") is None:
                        continue
                    rrec = rounds.setdefault(upd["Index"], {"reports": {}})
                    reps = upd.get("Reports")
                    if isinstance(reps, dict):
                        for rupd in reps.get("Updates") or []:
                            if not isinstance(rupd, dict) or rupd.get("Index") is None:
                                continue
                            rrep = rrec["reports"].setdefault(rupd["Index"], {})
                            for k, v in rupd.items():
                                if k == "Index":
                                    continue
                                if k == "Interactions" and isinstance(v, dict):
                                    istore = rrep.get("Interactions")
                                    if not isinstance(istore, dict):
                                        istore = {}
                                        rrep["Interactions"] = istore
                                    _merge_fastarray(istore, v)
                                else:
                                    rrep[k] = v
        elif e.get("kind") == "actor" and "_PC" in (e.get("class_path") or ""):
            ps = payload.get("PlayerState")
            if isinstance(ps, dict) and ps.get("net_guid") is not None:
                char_to_ps[e.get("actor_net_guid")] = ps["net_guid"]

    # 本人特定: players の subject 照合を優先し、無ければ loadouts で存在確認のみ
    own_ps = None
    for ps, rec in players.items():
        if str(rec.get("subject") or "").lower() == subject and subject:
            own_ps = ps
            break
    loadout = None
    for lo in header.get("loadouts") or []:
        if str(lo.get("subject") or "").lower() == subject and subject:
            loadout = lo
            break
    base: dict[str, Any] = {
        "map_codename": header.get("map_codename"),
        "map_name": header.get("map_name"),
        "build": header.get("build"),
        "agent": (loadout or {}).get("agent"),
        "tier": (players.get(own_ps) or {}).get("tier") if own_ps is not None else None,
    }
    if own_ps is None:
        return {**base, "status": "subject_not_found",
                "note": "設定のsubjectがこの試合に含まれていないため集計から除外しました。"}

    # ラウンド切替・蘇生等で同一PlayerStateに複数キャラクターが紐付くため集合で持つ
    own_chars = {c for c, ps in char_to_ps.items() if ps == own_ps}

    # チーム判定（CombatReport の Interactions Subject/Team）
    subj_team: dict[str, Any] = {}
    for rounds in combat.values():
        for rrec in rounds.values():
            for rep in rrec["reports"].values():
                for inter in (rep.get("Interactions") or {}).values():
                    if isinstance(inter, dict) and inter.get("Subject") and inter.get("Team"):
                        subj_team[str(inter["Subject"]).lower()] = inter["Team"]
    own_team = subj_team.get(subject)

    # スコア（ゲーム宣言の RoundResults が正）
    win_counts = Counter(v for v in declared.values() if v)
    rounds_played = len(declared)
    score_own = score_enemy = None
    result = None
    if own_team and rounds_played:
        score_own = int(win_counts.get(own_team, 0))
        score_enemy = int(sum(c for team, c in win_counts.items() if team != own_team))
        result = "win" if score_own > score_enemy else "loss" if score_own < score_enemy else "draw"

    # キル/デス（同一ペア200ms以内の重複RPCを除去）
    kills_sorted = sorted(
        (k for k in kills if isinstance(k.get("t"), (int, float))),
        key=lambda k: k["t"],
    )
    deduped: list[dict[str, Any]] = []
    last_kill_t: dict[tuple[Any, Any], float] = {}
    for k in kills_sorted:
        pair = (k["killer_char"], k["killed_char"])
        if pair in last_kill_t and k["t"] - last_kill_t[pair] < 200:
            continue
        last_kill_t[pair] = k["t"]
        deduped.append(k)
    my_kills = sum(1 for k in deduped if k["killer_char"] in own_chars)
    my_deaths = sum(1 for k in deduped if k["killed_char"] in own_chars)

    # movement: char -> (times, positions, speeds)
    series: dict[Any, dict[str, list[Any]]] = {}
    for m in movement:
        if not isinstance(m, dict):
            continue
        g = m.get("shooter_character_net_guid")
        if g is None or not isinstance(m.get("time_ms"), (int, float)):
            continue
        rec = series.setdefault(g, {"t": [], "pos": [], "speed": []})
        pos = m.get("position") or {}
        vel = m.get("velocity") or {}
        rec["t"].append(m["time_ms"])
        rec["pos"].append((pos.get("x"), pos.get("y"), pos.get("z")))
        vx, vy = vel.get("x"), vel.get("y")
        rec["speed"].append(
            math.hypot(vx, vy)
            if isinstance(vx, (int, float)) and isinstance(vy, (int, float))
            and math.isfinite(vx) and math.isfinite(vy) else None
        )
    for rec in series.values():
        order = sorted(range(len(rec["t"])), key=lambda i: rec["t"][i])
        for key in ("t", "pos", "speed"):
            rec[key] = [rec[key][i] for i in order]

    def _at(g: Any, t: Any, key: str) -> Any:
        rec = series.get(g)
        if not rec or not rec["t"] or not isinstance(t, (int, float)):
            return None
        i = bisect.bisect_right(rec["t"], t) - 1
        if i < 0 or t - rec["t"][i] > 500:
            return None
        return rec[key][i]

    def _own_speed_at(t: Any) -> Any:
        best = None
        best_dt = None
        for g in own_chars:
            rec = series.get(g)
            if not rec or not rec["t"] or not isinstance(t, (int, float)):
                continue
            i = bisect.bisect_right(rec["t"], t) - 1
            if i < 0 or t - rec["t"][i] > 500 or rec["speed"][i] is None:
                continue
            dt = t - rec["t"][i]
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best = rec["speed"][i]
        return best

    # 射撃・停止率（銃カテゴリのみ）
    my_shots = [s for s in shots if s["ps"] == own_ps and s["cat"] in GUN_CATS and s["eq"]]
    speeds = [v for v in (_own_speed_at(s["t"]) for s in my_shots) if v is not None]
    stop_rate = (
        round(sum(1 for v in speeds if v < STOP_SPEED) / len(speeds) * 100.0, 1)
        if speeds else None
    )
    avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else None

    # ダメージ・HS率（着弾点のあるヒットで部位推定。分母は全ヒット）
    def _is_enemy_hit(d: dict[str, Any]) -> bool:
        victim_ps = char_to_ps.get(d["victim_char"])
        if victim_ps is None or victim_ps == own_ps:
            return False
        victim_subject = str((players.get(victim_ps) or {}).get("subject") or "").lower()
        victim_team = subj_team.get(victim_subject)
        return not (own_team and victim_team and victim_team == own_team)

    my_dmg = [d for d in damage
              if d["damager_ps"] == own_ps and d.get("point") and _is_enemy_hit(d)]
    hits = len(my_dmg)
    dmg_sum = sum(float(d["dmg"]) for d in my_dmg if isinstance(d.get("dmg"), (int, float)))
    head = body = leg = 0
    for d in my_dmg:
        impact = d.get("impact")
        if not isinstance(impact, dict) or not isinstance(impact.get("z"), (int, float)):
            continue
        vp = _at(d["victim_char"], d["t"], "pos")
        if not vp or not isinstance(vp[2], (int, float)):
            continue
        band = _region_of(d.get("icon"), d.get("dmg"), float(impact["z"]) - float(vp[2]))
        if band == "head":
            head += 1
        elif band == "body":
            body += 1
        else:
            leg += 1
    classified = head + body + leg
    hs_rate = round(head / classified * 100.0, 1) if classified else None

    return {
        **base,
        "status": "ok",
        "team": own_team,
        "result": result,
        "score_own": score_own,
        "score_enemy": score_enemy,
        "rounds": rounds_played or None,
        "kills": my_kills,
        "deaths": my_deaths,
        "kd": round(my_kills / my_deaths, 2) if my_deaths else None,
        "shots": len(my_shots),
        "speed_samples": len(speeds),
        "stop_rate_pct": stop_rate,
        "avg_shot_speed": avg_speed,
        "hits": classified,
        "damage_hits": hits,
        "head_hits": head,
        "body_hits": body,
        "leg_hits": leg,
        "hs_rate_pct": hs_rate,
        "damage": round(dmg_sum),
        "note": (
            "HS率は着弾点と武器ダメージ表からの推定、停止率は射撃時刻の移動速度"
            f"<{int(STOP_SPEED)}の割合です。感度・DPIは.vrfに含まれません。"
            + ("" if result else " 勝敗はチーム判定が取れなかったため未対応です。")
        ),
    }


def aggregate_matches(matches: list[dict[str, Any]]) -> dict[str, Any]:
    """試合サマリー一覧の通算集計（純粋関数）。subject_not_found は除外して数える。"""
    ok = [m for m in matches if m.get("status") == "ok"]
    excluded = len(matches) - len(ok)
    kills = sum(int(m.get("kills") or 0) for m in ok)
    deaths = sum(int(m.get("deaths") or 0) for m in ok)
    hits = sum(int(m.get("hits") or 0) for m in ok)
    head = sum(int(m.get("head_hits") or 0) for m in ok)
    shots = sum(int(m.get("shots") or 0) for m in ok)
    # 停止率は射撃数で重み付け（試合ごとの率の単純平均にしない）
    stop_weighted = sum(
        float(m["stop_rate_pct"]) * int(m.get("speed_samples") or m.get("shots") or 0)
        for m in ok if m.get("stop_rate_pct") is not None
    )
    stop_shots = sum(
        int(m.get("speed_samples") or m.get("shots") or 0)
        for m in ok if m.get("stop_rate_pct") is not None
    )
    wins = sum(1 for m in ok if m.get("result") == "win")
    losses = sum(1 for m in ok if m.get("result") == "loss")
    draws = sum(1 for m in ok if m.get("result") == "draw")
    by_map: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in ok:
        grouped[str(m.get("map_name") or m.get("map_codename") or "不明")].append(m)
    for name, ms in grouped.items():
        mk = sum(int(m.get("kills") or 0) for m in ms)
        md = sum(int(m.get("deaths") or 0) for m in ms)
        by_map[name] = {
            "matches": len(ms),
            "wins": sum(1 for m in ms if m.get("result") == "win"),
            "losses": sum(1 for m in ms if m.get("result") == "loss"),
            "kills": mk,
            "deaths": md,
            "kd": round(mk / md, 2) if md else None,
        }
    return {
        "match_count": len(ok),
        "excluded_count": excluded,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "kills": kills,
        "deaths": deaths,
        "kd": round(kills / deaths, 2) if deaths else None,
        "shots": shots,
        "hits": hits,
        "head_hits": head,
        "hs_rate_pct": round(head / hits * 100.0, 1) if hits else None,
        "stop_rate_pct": round(stop_weighted / stop_shots, 1) if stop_shots else None,
        "by_map": by_map,
    }


def _iter_ndjson(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def load_cached_summaries(cache_dir: Path, subject_tag: Optional[str] = None) -> tuple[list[dict[str, Any]], list[str]]:
    matches: list[dict[str, Any]] = []
    errors: list[str] = []
    if not cache_dir.is_dir():
        return matches, errors
    pattern = f"{subject_tag}_*.json" if subject_tag else "*.json"
    for path in sorted(cache_dir.glob(pattern)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{path.name}: 読み込めません（{exc.__class__.__name__}）")
            continue
        if isinstance(data, dict) and data.get("status") in ("ok", "subject_not_found"):
            data.setdefault("file", path.name)
            matches.append(data)
    matches.sort(key=lambda m: str(m.get("source_mtime") or ""), reverse=True)
    return matches, errors


def build_parser_argv(command: str, input_path: Path, output_dir: Path) -> list[str]:
    """設定のパーサーコマンド文字列を argv に展開する。

    {input} と {output} のプレースホルダ必須。シェルは経由しない。
    例: dotnet C:\\tools\\CliReader.dll export {input} -o {output} -p default
    """
    if "{input}" not in command or "{output}" not in command:
        raise ValueError("パーサーコマンドには {input} と {output} が必要です")
    parts = shlex.split(command, posix=(os.name != "nt"))
    if os.name == "nt":
        cleaned = []
        for p in parts:
            if len(p) >= 2 and p.startswith('"') and p.endswith('"'):
                p = p[1:-1]
            elif '="' in p and p.endswith('"'):
                p = p.replace('="', "=", 1)[:-1]
            cleaned.append(p)
        parts = cleaned
    return [
        p.replace("{input}", str(input_path)).replace("{output}", str(output_dir))
        for p in parts
    ]


def expand_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def subject_tag_of(subject: str) -> str:
    return hashlib.sha256(subject.strip().lower().encode()).hexdigest()[:8]


def import_vrf_folder(
    source_dir: Path,
    cache_dir: Path,
    parser_command: str,
    subject: str,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    runner: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """指定フォルダの .vrf を外部パーサーでJSON化し、サマリーをキャッシュする。

    未設定・失敗は例外にせず status/errors で返す（本体を落とさない）。
    """
    runner = runner or subprocess.run
    result: dict[str, Any] = {
        "status": "ok",
        "imported": 0,
        "skipped_cached": 0,
        "failed": 0,
        "errors": [],
        "files_found": 0,
    }
    if not subject or not is_valid_subject(subject):
        result["status"] = "subject_not_configured"
        result["errors"].append("本人subject（UUID）が未設定または形式不正です。設定ドロワーで入力してください。")
        return result
    if not parser_command or not parser_command.strip():
        result["status"] = "parser_not_configured"
        result["errors"].append(
            "外部パーサーが未設定です。ValorantReplayParser の CliReader 等を用意し、"
            "設定ドロワーにコマンド（{input} と {output} を含む）を入力してください。"
        )
        return result
    source_dir = expand_path(str(source_dir))
    if not source_dir.is_dir():
        result["status"] = "source_not_found"
        result["errors"].append(f".vrfフォルダが見つかりません: {source_dir}")
        return result

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    files = sorted(source_dir.glob("*.vrf"), key=_mtime, reverse=True)
    result["files_found"] = len(files)
    cache_dir.mkdir(parents=True, exist_ok=True)
    subject_tag = subject_tag_of(subject)

    processed = 0
    remaining = 0
    for vrf_path in files:
        try:
            stat = vrf_path.stat()
            key_src = f"{vrf_path.name}:{stat.st_size}:{int(stat.st_mtime)}:{subject_tag}"
            key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
            cache_path = cache_dir / f"{subject_tag}_{key}.json"
            if cache_path.exists():
                result["skipped_cached"] += 1
                continue
            if processed >= MAX_FILES_PER_IMPORT:
                remaining += 1
                continue
            processed += 1
            (cache_dir / "_tmp").mkdir(parents=True, exist_ok=True)
            import tempfile as _tempfile
            tmp_dir = Path(_tempfile.mkdtemp(prefix=key + "_", dir=cache_dir / "_tmp"))
            try:
                argv = build_parser_argv(parser_command, vrf_path.resolve(), tmp_dir.resolve())
                run_kwargs: dict[str, Any] = {
                    "capture_output": True, "text": True,
                    "encoding": "utf-8", "errors": "replace",
                    "timeout": timeout_sec, "check": False,
                }
                if os.name == "nt":
                    run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = runner(argv, **run_kwargs)
                if getattr(proc, "returncode", 1) != 0:
                    tail = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "")[-300:]
                    raise RuntimeError(f"パーサー終了コード {proc.returncode}: {tail.strip()}")
                events_path = tmp_dir / "events.ndjson"
                if not events_path.exists() and (tmp_dir / "export-default" / "events.ndjson").exists():
                    events_path = tmp_dir / "export-default" / "events.ndjson"
                if not events_path.exists():
                    raise RuntimeError("パーサー出力に events.ndjson がありません")
                movement_path = events_path.parent / "movement.ndjson"
                with vrf_path.open("rb") as f:
                    header = parse_header(f.read(HEADER_SCAN_BYTES))
                summary = summarize_match(
                    _iter_ndjson(events_path),
                    _iter_ndjson(movement_path) if movement_path.exists() else [],
                    header,
                    subject,
                )
                summary["source_file"] = vrf_path.name
                summary["source_mtime"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)
                )
                summary["imported_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                tmp_json = cache_path.with_suffix(".tmp")
                tmp_json.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                tmp_json.replace(cache_path)
                result["imported"] += 1
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        except subprocess.TimeoutExpired:
            result["failed"] += 1
            result["errors"].append(f"{vrf_path.name}: パーサーが{timeout_sec}秒でタイムアウトしました")
        except Exception as exc:  # ファイル単位で隔離
            result["failed"] += 1
            result["errors"].append(f"{vrf_path.name}: {exc.__class__.__name__}: {exc}")
    if remaining:
        result["errors"].append(
            f"未取り込みがあと{remaining}件あります。再実行で続きを取り込みます。"
        )
    return result


def compute_vrf(settings: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """ダッシュボード用: キャッシュ済みサマリーだけを読み、パーサーは実行しない。"""
    cache_dir = data_dir / "vrf"
    subj = str(settings.get("vrf_subject") or "")
    matches, errors = load_cached_summaries(
        cache_dir, subject_tag_of(subj) if is_valid_subject(subj) else None
    ) if is_valid_subject(subj) else ([], [])
    source_dir = str(settings.get("vrf_dir") or "").strip()
    files_found = None
    if source_dir:
        try:
            p = expand_path(source_dir)
            files_found = len(list(p.glob("*.vrf"))) if p.is_dir() else 0
        except OSError:
            files_found = None
    return {
        "configured": {
            "folder": bool(source_dir),
            "parser": bool(str(settings.get("vrf_parser_command") or "").strip()),
            "subject": is_valid_subject(settings.get("vrf_subject")),
        },
        "files_found": files_found,
        "matches": matches,
        "aggregate": aggregate_matches(matches),
        "load_errors": errors,
        "note": (
            ".vrf解析は外部パーサー（別プロセス）で行い、結果だけをキャッシュ表示します。"
            "本人特定は設定subject照合のみで、不一致の試合は集計から除外します。"
            "感度・DPIは.vrfに含まれません。"
        ),
        "setup_hint": (
            "設定ドロワーで .vrfフォルダ（例: %LOCALAPPDATA%\\VALORANT\\Saved\\Demos）、"
            "外部パーサーコマンド（例: dotnet CliReader.dll export {input} -o {output} -p default）、"
            "本人subject（UUID）を設定し、「.vrfを取り込む」を押してください。"
        ),
    }
