"""Tennis feature builder — point-in-time, per-player state.

For each match (one row per match in the source), emit TWO feature
rows — one with perspective_a = Winner (y=1), one with perspective_a
= Loser (y=0). This is the standard symmetry-breaking trick: doubles
the training data and removes corner bias.

Features per row:
  - Surface-specific Elo for both players, plus overall Elo, plus the
    Elo difference (the strongest single tennis signal).
  - Rolling win rates at 5/10/20 windows, overall and on this surface.
  - Days since last match for each player (fatigue / rust).
  - Head-to-head win counts.
  - ATP/WTA rank + points diff.
  - Tournament context: series (Grand Slam / Masters / 500 / 250),
    best-of-5 flag, surface dummies, round.
  - Market: opening avg implied prob + Pinnacle + Max + book spread.

Output -> tennis/data/features.parquet
"""
from __future__ import annotations
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tennis.db import connect

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "features.parquet"

INIT_ELO = 1500.0
K_BASE = 32.0           # base K-factor
SURFACES = ("Hard", "Clay", "Grass", "Carpet")


def _load(conn) -> pd.DataFrame:
    df = pd.read_sql("""SELECT * FROM matches
                        WHERE comment IS NULL OR comment = 'Completed'
                        ORDER BY date, match_id""", conn)
    df = df[df["winner"].notna() & df["loser"].notna()]
    return df


def _k_factor(series: str, best_of: int) -> float:
    """Heavier K for bigger tournaments — more confident signal."""
    s = (series or "").lower()
    base = K_BASE
    if "grand slam" in s:   base *= 1.30
    elif "masters" in s or "1000" in s: base *= 1.20
    elif "atp500" in s or "wta500" in s or "premier" in s or "500" in s: base *= 1.10
    if best_of == 5: base *= 1.10
    return base


def build(conn) -> pd.DataFrame:
    df = _load(conn)
    print(f"loaded {len(df)} completed matches", flush=True)

    # per-player rolling state
    elo_all: dict[str, float] = defaultdict(lambda: INIT_ELO)
    elo_surf: dict[tuple[str, str], float] = defaultdict(lambda: INIT_ELO)
    hist_all: dict[str, deque] = defaultdict(lambda: deque(maxlen=30))
    hist_surf: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=30))
    last_played: dict[str, str] = {}
    h2h: dict[tuple[str, str], list] = defaultdict(list)
    n_matches: dict[str, int] = defaultdict(int)

    rows = []
    for _, m in df.iterrows():
        w, l = m["winner"], m["loser"]
        d = m["date"]; surf = m["surface"] or "Hard"
        # current ratings (BEFORE update — point-in-time)
        rw, rl = elo_all[w], elo_all[l]
        rws, rls = elo_surf[(w, surf)], elo_surf[(l, surf)]
        # H2H from winner's POV
        pair = tuple(sorted([w, l]))
        past = h2h[pair]
        h2h_w_wins = sum(1 for x in past if x == w)
        h2h_l_wins = sum(1 for x in past if x == l)
        # rolling form
        def _winrate(hist):
            if not hist: return np.nan, 0
            return float(np.mean(hist)), len(hist)
        wr5_w, _ = _winrate([h for h in list(hist_all[w])[-5:]])
        wr10_w, _ = _winrate([h for h in list(hist_all[w])[-10:]])
        wr20_w, _ = _winrate([h for h in list(hist_all[w])[-20:]])
        wr5_l, _ = _winrate([h for h in list(hist_all[l])[-5:]])
        wr10_l, _ = _winrate([h for h in list(hist_all[l])[-10:]])
        wr20_l, _ = _winrate([h for h in list(hist_all[l])[-20:]])
        wrs_w, _ = _winrate([h for h in list(hist_surf[(w, surf)])[-10:]])
        wrs_l, _ = _winrate([h for h in list(hist_surf[(l, surf)])[-10:]])
        # rest days
        def _rest(p):
            if p not in last_played: return np.nan
            return (datetime.strptime(d, "%Y-%m-%d")
                    - datetime.strptime(last_played[p], "%Y-%m-%d")).days
        rest_w, rest_l = _rest(w), _rest(l)

        # market — winner odds always odds_w_*
        oa_w = m.get("odds_w_avg"); oa_l = m.get("odds_l_avg")
        op_w = m.get("odds_w_pin"); op_l = m.get("odds_l_pin")
        om_w = m.get("odds_w_max"); om_l = m.get("odds_l_max")
        has_odds = oa_w and oa_l and oa_w > 1 and oa_l > 1

        def _impl(o_a, o_b):
            if not o_a or not o_b or o_a <= 1 or o_b <= 1:
                return np.nan, np.nan, np.nan
            ia, ib = 1.0 / o_a, 1.0 / o_b
            return ia / (ia + ib), ib / (ia + ib), ia + ib - 1.0

        # build TWO perspective rows: A=Winner (y=1), A=Loser (y=0)
        base = {
            "match_id": m["match_id"], "tour": m["tour"], "year": m["year"],
            "date": d, "surface": surf, "round": m["round"],
            "series": m["series"], "best_of": m["best_of"] or 3,
            "location": m["location"], "tournament": m["tournament"],
        }
        for persp_is_winner in (True, False):
            if persp_is_winner:
                a, b = w, l
                a_elo, b_elo = rw, rl
                a_elo_s, b_elo_s = rws, rls
                wr5_a, wr10_a, wr20_a, wrs_a = wr5_w, wr10_w, wr20_w, wrs_w
                wr5_b, wr10_b, wr20_b, wrs_b = wr5_l, wr10_l, wr20_l, wrs_l
                rest_a, rest_b = rest_w, rest_l
                a_rank, b_rank = m.get("w_rank"), m.get("l_rank")
                a_pts, b_pts = m.get("w_pts"), m.get("l_pts")
                a_n, b_n = n_matches[w], n_matches[l]
                h2h_a, h2h_b = h2h_w_wins, h2h_l_wins
                oa_a, oa_b = oa_w, oa_l
                op_a, op_b = op_w, op_l
                om_a, om_b = om_w, om_l
                y = 1
            else:
                a, b = l, w
                a_elo, b_elo = rl, rw
                a_elo_s, b_elo_s = rls, rws
                wr5_a, wr10_a, wr20_a, wrs_a = wr5_l, wr10_l, wr20_l, wrs_l
                wr5_b, wr10_b, wr20_b, wrs_b = wr5_w, wr10_w, wr20_w, wrs_w
                rest_a, rest_b = rest_l, rest_w
                a_rank, b_rank = m.get("l_rank"), m.get("w_rank")
                a_pts, b_pts = m.get("l_pts"), m.get("w_pts")
                a_n, b_n = n_matches[l], n_matches[w]
                h2h_a, h2h_b = h2h_l_wins, h2h_w_wins
                oa_a, oa_b = oa_l, oa_w
                op_a, op_b = op_l, op_w
                om_a, om_b = om_l, om_w
                y = 0

            imp_a_avg, _, vig_avg = _impl(oa_a, oa_b)
            imp_a_pin, _, vig_pin = _impl(op_a, op_b)
            imp_a_max, _, _ = _impl(om_a, om_b)
            row = {
                **base,
                "player_a": a, "player_b": b,
                "perspective_is_winner": persp_is_winner,
                "y": y,
                # Elo
                "a_elo": a_elo, "b_elo": b_elo,
                "elo_diff": a_elo - b_elo,
                "a_elo_surf": a_elo_s, "b_elo_surf": b_elo_s,
                "elo_surf_diff": a_elo_s - b_elo_s,
                # form
                "a_wr5": wr5_a, "b_wr5": wr5_b, "wr5_diff": (wr5_a - wr5_b) if not (np.isnan(wr5_a) or np.isnan(wr5_b)) else np.nan,
                "a_wr10": wr10_a, "b_wr10": wr10_b, "wr10_diff": (wr10_a - wr10_b) if not (np.isnan(wr10_a) or np.isnan(wr10_b)) else np.nan,
                "a_wr20": wr20_a, "b_wr20": wr20_b,
                "a_wr_surf": wrs_a, "b_wr_surf": wrs_b,
                # rest
                "a_rest": rest_a, "b_rest": rest_b,
                "rest_diff": (rest_a - rest_b) if not (rest_a is None or rest_b is None or np.isnan(rest_a) or np.isnan(rest_b)) else np.nan,
                # career
                "a_n_matches": a_n, "b_n_matches": b_n,
                "min_n_matches": min(a_n, b_n),
                # H2H
                "h2h_a": h2h_a, "h2h_b": h2h_b,
                "h2h_diff": h2h_a - h2h_b,
                # ranks/points
                "a_rank": a_rank, "b_rank": b_rank,
                "rank_diff": (a_rank - b_rank) if a_rank and b_rank else np.nan,
                "a_pts": a_pts, "b_pts": b_pts,
                "pts_diff": (a_pts - b_pts) if a_pts and b_pts else np.nan,
                # context
                "is_grand_slam": int("grand slam" in (m["series"] or "").lower()),
                "is_masters": int("masters" in (m["series"] or "").lower() or "1000" in (m["series"] or "")),
                "is_best_of_5": int((m["best_of"] or 3) == 5),
                "is_hard": int(surf == "Hard"),
                "is_clay": int(surf == "Clay"),
                "is_grass": int(surf == "Grass"),
                "is_indoor": int((m["court"] or "").lower() == "indoor"),
                # market
                "mkt_a_avg": imp_a_avg, "vig_avg": vig_avg,
                "mkt_a_pin": imp_a_pin, "vig_pin": vig_pin,
                "mkt_a_max": imp_a_max,
                "has_odds": int(bool(has_odds)),
                # raw odds carried for the backtest
                "odds_a_avg": oa_a, "odds_b_avg": oa_b,
                "odds_a_pin": op_a, "odds_b_pin": op_b,
                "odds_a_max": om_a, "odds_b_max": om_b,
            }
            rows.append(row)

        # ---- Elo update (after emitting features) ----------------------
        K = _k_factor(m["series"], m["best_of"] or 3)
        # overall
        exp_w = 1.0 / (1.0 + 10 ** ((rl - rw) / 400.0))
        elo_all[w] = rw + K * (1.0 - exp_w)
        elo_all[l] = rl + K * (0.0 - (1.0 - exp_w))
        # surface
        exp_ws = 1.0 / (1.0 + 10 ** ((rls - rws) / 400.0))
        elo_surf[(w, surf)] = rws + K * (1.0 - exp_ws)
        elo_surf[(l, surf)] = rls + K * (0.0 - (1.0 - exp_ws))
        # form / H2H / dates
        hist_all[w].append(1); hist_all[l].append(0)
        hist_surf[(w, surf)].append(1); hist_surf[(l, surf)].append(0)
        last_played[w] = d; last_played[l] = d
        h2h[pair].append(w)
        n_matches[w] += 1; n_matches[l] += 1

    return pd.DataFrame(rows)


def main():
    conn = connect()
    df = build(conn)
    conn.close()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    feat_cols = [c for c in df.columns if c not in (
        "match_id", "tour", "year", "date", "surface", "round", "series",
        "location", "tournament", "best_of", "player_a", "player_b",
        "perspective_is_winner", "y",
        "odds_a_avg", "odds_b_avg", "odds_a_pin", "odds_b_pin",
        "odds_a_max", "odds_b_max",
    )]
    print(f"\nWrote {len(df)} rows x {len(feat_cols)} features -> {OUT_PATH}")
    print(f"date range: {df['date'].min()} .. {df['date'].max()}")
    print(f"win rate (sanity, should be 50%): {df['y'].mean():.3f}")
    print(f"has_odds: {df['has_odds'].mean():.1%}")


if __name__ == "__main__":
    main()
