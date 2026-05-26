"""Scan all upcoming tennis events on Adjarabet and surface the top
value bets across every derivable market — with the cold-start gate.

  python -m tennis.predict.scan_adjarabet            # today + tomorrow
  python -m tennis.predict.scan_adjarabet --days 3   # next 3 days
"""
from __future__ import annotations
import argparse
import io
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from tennis.db import connect
from tennis.markets import (
    per_set_prob, all_derived_prices,
)
from tennis.models.train import ARTIFACT, _feature_cols, _prep


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")


API = "https://sportsbook.adjarabet.com/sportsbook/rest/v2"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36"),
    "Accept": "application/json",
    "Origin": "https://www.adjarabet.com",
    "Referer": "https://www.adjarabet.com/",
}

# Georgian to Latin transliteration for player-name resolution
KA_MAP = str.maketrans({
    "ა": "a", "ბ": "b", "გ": "g", "დ": "d", "ე": "e",
    "ვ": "v", "ზ": "z", "თ": "t", "ი": "i", "კ": "k",
    "ლ": "l", "მ": "m", "ნ": "n", "ო": "o", "პ": "p",
    "ჟ": "zh", "რ": "r", "ს": "s", "ტ": "t", "უ": "u",
    "ფ": "f", "ქ": "k", "ღ": "g", "ყ": "k", "შ": "sh",
    "ჩ": "ch", "ც": "ts", "ძ": "dz", "წ": "ts", "ჭ": "ch",
    "ხ": "kh", "ჯ": "j", "ჰ": "h",
})


def transliterate(s: str) -> str:
    return (s or "").lower().translate(KA_MAP)


def fetch_upcoming_tennis() -> list[dict]:
    """All upcoming/live tennis matches Adjarabet exposes."""
    r = requests.get(f"{API}/matches/?sportId=5&ln=ka", headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return data if isinstance(data, list) else data.get("matches", [])


def fetch_event(event_id: int) -> dict:
    r = requests.get(f"{API}/matches/{event_id}/?ln=ka",
                     headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


# --------- player resolver --------------------------------------------------

def resolve_player(ka_name: str) -> str | None:
    """ხ. ფარია  →  'Faria J.' in tennis-data DB."""
    if not ka_name: return None
    # split initial + surname:  "ხ. ფარია" → initial='kh', surname='faria'
    parts = ka_name.replace(",", " ").split()
    init = ""
    sur = ""
    for p in parts:
        clean = p.strip(".").strip()
        if not clean: continue
        latin = transliterate(clean)
        if len(clean) <= 2 and not init:
            init = latin[:1]
        else:
            sur = latin
    if not sur: return None
    conn = connect()
    rows = conn.execute(
        """SELECT DISTINCT n FROM (
              SELECT winner AS n FROM matches WHERE LOWER(winner) LIKE ?
              UNION SELECT loser FROM matches WHERE LOWER(loser) LIKE ?
           )""", (f"%{sur}%", f"%{sur}%")).fetchall()
    conn.close()
    # tennis-data format: 'Faria J.' — filter by initial too
    cands = [r[0] for r in rows]
    if init:
        with_init = [c for c in cands
                     if any(p[:1].lower() == init for p in c.split() if p.endswith("."))]
        if with_init:
            return with_init[0]
    return cands[0] if cands else None


# --------- player career stats from features.parquet -----------------------

def player_state(player: str, ft_df: pd.DataFrame) -> dict | None:
    if not player: return None
    rows = ft_df[(ft_df.player_a == player) | (ft_df.player_b == player)]
    if rows.empty: return None
    last = rows.sort_values("date").iloc[-1]
    is_a = last.player_a == player
    pre = "a_" if is_a else "b_"
    return {
        "elo": float(last[pre + "elo"]),
        "elo_surf": float(last[pre + "elo_surf"]),
        "wr5": float(last[pre + "wr5"]) if pd.notna(last[pre + "wr5"]) else 0.5,
        "wr10": float(last[pre + "wr10"]) if pd.notna(last[pre + "wr10"]) else 0.5,
        "wr20": float(last[pre + "wr20"]) if pd.notna(last[pre + "wr20"]) else 0.5,
        "wr_surf": float(last[pre + "wr_surf"]) if pd.notna(last[pre + "wr_surf"]) else 0.5,
        "n_matches": int(last[pre + "n_matches"]),
        "rank": float(last[pre + "rank"]) if pd.notna(last[pre + "rank"]) else 200,
        "pts": float(last[pre + "pts"]) if pd.notna(last[pre + "pts"]) else 100,
    }


def predict_match(bundle, sa: dict, sb: dict, surface: str, best_of: int,
                  series: str) -> float:
    row = {
        "surface": surface, "round": "Quarterfinals", "series": series,
        "best_of": best_of,
        "a_elo": sa["elo"], "b_elo": sb["elo"], "elo_diff": sa["elo"] - sb["elo"],
        "a_elo_surf": sa["elo_surf"], "b_elo_surf": sb["elo_surf"],
        "elo_surf_diff": sa["elo_surf"] - sb["elo_surf"],
        "a_wr5": sa["wr5"], "b_wr5": sb["wr5"], "wr5_diff": sa["wr5"] - sb["wr5"],
        "a_wr10": sa["wr10"], "b_wr10": sb["wr10"], "wr10_diff": sa["wr10"] - sb["wr10"],
        "a_wr20": sa["wr20"], "b_wr20": sb["wr20"],
        "a_wr_surf": sa["wr_surf"], "b_wr_surf": sb["wr_surf"],
        "a_rest": 14, "b_rest": 14, "rest_diff": 0,
        "a_n_matches": sa["n_matches"], "b_n_matches": sb["n_matches"],
        "min_n_matches": min(sa["n_matches"], sb["n_matches"]),
        "h2h_a": 0, "h2h_b": 0, "h2h_diff": 0,
        "a_rank": sa["rank"], "b_rank": sb["rank"],
        "rank_diff": sa["rank"] - sb["rank"],
        "a_pts": sa["pts"], "b_pts": sb["pts"], "pts_diff": sa["pts"] - sb["pts"],
        "is_grand_slam": int("grand" in series.lower()),
        "is_masters": int("masters" in series.lower()),
        "is_best_of_5": int(best_of == 5),
        "is_hard": int(surface == "Hard"),
        "is_clay": int(surface == "Clay"),
        "is_grass": int(surface == "Grass"),
        "is_indoor": 0,
        "mkt_a_avg": np.nan, "vig_avg": np.nan,
        "mkt_a_pin": np.nan, "vig_pin": np.nan, "mkt_a_max": np.nan,
        "has_odds": 0,
    }
    df = pd.DataFrame([row])
    df["tour"] = "ATP"; df["year"] = datetime.utcnow().year
    df = _prep(df)
    fc = bundle["feat_cols"]
    for c in fc:
        if c not in df.columns: df[c] = np.nan
    raw = np.mean([m.predict_proba(df[fc])[:, 1] for m in bundle["clfs"]], axis=0)
    return float(bundle["iso"].transform(raw)[0]
                 if bundle["iso"] is not None else raw[0])


# --------- value sweep --------------------------------------------------

def sweep_event(event: dict, p_match_a: float, best_of: int,
                comp_a_name_ka: str, min_edge: float = 0.05) -> list[dict]:
    derived = all_derived_prices(p_match_a, best_of)
    if "პუტინცევა" in comp_a_name_ka:
        print(f"  DEBUG sweep best_of={best_of} p_a={p_match_a:.3f} "
              f"both_win={derived['both_win_at_least_one_set']:.3f}",
              file=sys.stderr)
    rows = []
    for o in event["odds"]:
        for x in o["outcomes"]:
            text = (x.get("outcome") or "").strip()
            odds = x["oddValue"]
            p_model = None
            name = o["name"]
            # ORDER: longest / most-specific first. The shorter substring
            # "მოიგებს ერთ სეტს მაინც" is contained inside the longer
            # "თითოეული მოთამაშე..." so the latter must be checked first.
            if "მატჩის შედეგი" in name and "1 2" in name:
                if comp_a_name_ka.split()[-1] in text:
                    p_model = derived["match_winner_a"]
                else:
                    p_model = derived["match_winner_b"]
            elif "ზუსტი ანგარიში - სეტები" in name:
                p_model = derived.get("exact_sets_" + text.replace(":", "_"))
            elif "მატჩის შედეგი და თითოეული მოთამაშე მოიგებს" in name:
                # joint: match-winner AND both win a set
                # P(A wins match AND both win a set) = P(A wins match) - P(A 3-0)
                # For now skip — needs dedicated handling
                p_model = None
            elif "თითოეული მოთამაშე მოიგებს ერთ სეტს მაინც" in name:
                base = derived["both_win_at_least_one_set"]
                p_model = base if "კი" in text else 1 - base
            elif "მოიგებს ერთ სეტს მაინც" in name:
                if "competitor1" in name:
                    base = derived["at_least_1_set_a"]
                else:
                    base = derived["at_least_1_set_b"]
                p_model = base if "კი" in text else 1 - base
            elif "რომელიმე სეტი დამთავრდება 6:0 ან 0:6" in name:
                base = derived["bagel_anywhere"]
                p_model = base if "კი" in text else 1 - base
            elif "სეტი - გამარჯვებული" in name:
                if comp_a_name_ka.split()[-1] in text:
                    p_model = derived["set_winner_a"]
                else:
                    p_model = derived["set_winner_b"]
            elif "მოიგებს პირველ სეტს და მატჩს" in name:
                if comp_a_name_ka.split()[-1] in text:
                    p_model = derived["first_set_and_match_a"]
                else:
                    p_model = derived["first_set_and_match_b"]
            elif "წააგებს პირველ სეტს და მოიგებს მატჩს" in name:
                if comp_a_name_ka.split()[-1] in text:
                    p_model = derived["lost_1st_won_match_a"]
                else:
                    p_model = derived["lost_1st_won_match_b"]
            if p_model is None or p_model <= 0 or p_model >= 1:
                continue
            imp = 1 / odds
            edge = p_model - imp
            if edge >= min_edge:
                rows.append({
                    "market": name, "outcome": text, "odds": odds,
                    "p_model": p_model, "implied": imp, "edge": edge,
                    "ev_pct": (p_model * odds - 1) * 100,
                })
    return rows


# --------- main ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--min-edge", type=float, default=0.05)
    ap.add_argument("--min-matches", type=int, default=100)
    ap.add_argument("--max-edge", type=float, default=0.25,
                    help="discard implausibly large edges (model error)")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    end = now + timedelta(days=args.days)

    print(f"Fetching upcoming tennis matches...", file=sys.stderr)
    matches = fetch_upcoming_tennis()
    print(f"  total tennis events on Adjarabet: {len(matches)}", file=sys.stderr)

    upcoming = []
    for m in matches:
        start_str = m.get("startDate")
        if not start_str: continue
        try:
            start = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
        except Exception:
            continue
        if start < now - timedelta(hours=2) or start > end:
            continue
        upcoming.append(m)
    print(f"  within next {args.days} day(s): {len(upcoming)}", file=sys.stderr)

    bundle = joblib.load(ARTIFACT)
    ft = pd.read_parquet("tennis/data/features.parquet")

    all_bets = []
    skipped_cold = 0
    skipped_unresolved = 0

    for i, m in enumerate(upcoming):
        comps = m.get("competitors") or []
        if len(comps) < 2: continue
        # singles only
        if any("/" in (c.get("name") or "") for c in comps):
            continue
        ka_a, ka_b = comps[0]["name"], comps[1]["name"]
        ra = resolve_player(ka_a); rb = resolve_player(ka_b)
        if not (ra and rb):
            skipped_unresolved += 1; continue
        sa = player_state(ra, ft); sb = player_state(rb, ft)
        if not (sa and sb):
            skipped_unresolved += 1; continue
        if min(sa["n_matches"], sb["n_matches"]) < args.min_matches:
            skipped_cold += 1; continue
        surface = "Clay"
        lg = (m.get("leagueName") or "").lower()
        if "wimbledon" in lg or "grass" in lg: surface = "Grass"
        elif "us open" in lg or "australian" in lg or "hard" in lg:
            surface = "Hard"
        elif "clay" in lg or "roland" in lg or "french" in lg:
            surface = "Clay"
        # Bo5 only for men's Grand Slams. WTA → always Bo3 even at slams.
        slam_kw = ("roland", "wimbledon", "us open", "australian open",
                   "grand slam", "french open")
        has_slam = any(k in lg for k in slam_kw)
        is_men = "atp" in lg and "wta" not in lg
        best_of = 5 if (has_slam and is_men) else 3
        if "პუტინცევა" in ka_a or "პუტინცევა" in ka_b:
            print(f"  DEBUG putintseva: lg={lg!r} best_of={best_of}", file=sys.stderr)
        series = "Grand Slam" if "roland" in lg or "wimbledon" in lg \
                                  or "open" in lg or "grand" in lg else "ATP250"

        # fetch full markets for this event
        try:
            ev = fetch_event(m["id"])
            time.sleep(0.4)
        except Exception:
            continue
        p_a = predict_match(bundle, sa, sb, surface, best_of, series)
        # cold check on match-vs-market: if model disagrees > 0.20 from market
        odds_a = None; odds_b = None
        for o in ev.get("odds", []):
            if "მატჩის შედეგი" in o.get("name", "") and "1 2" in o.get("name", ""):
                for x in o["outcomes"]:
                    if ka_a.split()[-1] in (x.get("outcome") or ""):
                        odds_a = x["oddValue"]
                    elif ka_b.split()[-1] in (x.get("outcome") or ""):
                        odds_b = x["oddValue"]
                break
        bets = sweep_event(ev, p_a, best_of, ka_a, args.min_edge)
        # filter implausibly large edges (likely model error)
        bets = [b for b in bets if b["edge"] <= args.max_edge]
        for b in bets:
            b["event"] = f"{ka_a} vs {ka_b}"
            b["league"] = m.get("leagueName")
            b["start"] = m.get("startDate")
            b["p_match_a"] = p_a
            b["surface"] = surface
        all_bets.extend(bets)

    print(f"  skipped (cold start): {skipped_cold}", file=sys.stderr)
    print(f"  skipped (player not in DB): {skipped_unresolved}", file=sys.stderr)
    print(f"  qualifying value bets found: {len(all_bets)}", file=sys.stderr)

    # rank by edge
    all_bets.sort(key=lambda x: -x["edge"])

    print(f"\n=== TOP VALUE BETS — Adjarabet next {args.days} day(s) ===")
    print(f"   (filter: min_matches >= {args.min_matches}, "
          f"edge in [{args.min_edge}, {args.max_edge}])\n")
    if not all_bets:
        print("  no qualifying bets right now")
        return
    print(f"{'start':<19}{'event':<48}{'market':<30}"
          f"{'outcome':<22}{'odds':>6}{'p_mdl':>8}{'edge':>8}")
    for b in all_bets[:30]:
        st = (b["start"] or "")[:16].replace("T", " ")
        ev = b["event"][:46]
        mk = b["market"][:28]
        oc = b["outcome"][:20]
        print(f"  {st:<17}{ev:<48}{mk:<30}{oc:<22}{b['odds']:>6.2f}"
              f"{b['p_model']:>8.3f}{b['edge']:>+8.3f}")


if __name__ == "__main__":
    main()
