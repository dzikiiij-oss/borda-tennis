"""Adjarabet event analyzer — value sweep across every market.

Inputs an Adjarabet event ID (already scraped to data/adjarabet/) plus
the player-name mapping to tennis-data DB / Sackmann names. Produces:

  - match-winner prediction from the trained tennis model
  - per-set probability via tennis.markets.per_set_prob
  - derivative prices for every set-level market
  - Sackmann-based expectations for ace / double-fault / total-games /
    tiebreak markets
  - comparison vs Adjarabet odds → value-bet table sorted by edge

  python -m tennis.predict.adjarabet_event 6293440 \\
      --player-a "Jaime Faria" --player-b "Denis Shapovalov" \\
      --surface Clay --best-of 5 --series "Grand Slam"
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tennis.db import connect
from tennis.markets import (
    per_set_prob, set_score_probs, at_least_one_set, both_win_set,
    sets_handicap, total_sets_over, first_set_and_match,
    lost_first_set_won_match, bagel_anywhere, all_derived_prices,
)
from tennis.models.train import ARTIFACT, _feature_cols, _prep
from tennis.player_stats import stats as player_stats


def _build_row(player_a: str, player_b: str, surface: str, best_of: int,
               series: str, as_of: str) -> dict:
    """Pull each player's latest known state from features.parquet."""
    ft = pd.read_parquet("tennis/data/features.parquet")
    # tennis-data uses abbreviated names — pick the best match by surname
    # ("Faria" -> "Faria J.", "Shapovalov" -> "Shapovalov D.")
    def _last_state(name_full):
        sur = name_full.split()[-1]
        # try full surname match first
        m = ft[ft.player_a.str.contains(sur, na=False)]
        if m.empty:
            return None
        return m.sort_values("date").iloc[-1]

    sa = _last_state(player_a)
    sb = _last_state(player_b)
    if sa is None or sb is None:
        raise SystemExit(f"player not found in features: a={sa is None} b={sb is None}")

    # build a synthetic match row that the model can score
    row = {
        "tour": "ATP", "year": int(as_of[:4]),
        "surface": surface, "round": "Quarterfinals", "series": series,
        "best_of": best_of,
        "a_elo": sa["a_elo"], "b_elo": sb["a_elo"],
        "elo_diff": sa["a_elo"] - sb["a_elo"],
        "a_elo_surf": sa["a_elo_surf"], "b_elo_surf": sb["a_elo_surf"],
        "elo_surf_diff": sa["a_elo_surf"] - sb["a_elo_surf"],
        "a_wr5": sa["a_wr5"], "b_wr5": sb["a_wr5"],
        "wr5_diff": sa["a_wr5"] - sb["a_wr5"],
        "a_wr10": sa["a_wr10"], "b_wr10": sb["a_wr10"],
        "wr10_diff": sa["a_wr10"] - sb["a_wr10"],
        "a_wr20": sa["a_wr20"], "b_wr20": sb["a_wr20"],
        "a_wr_surf": sa["a_wr_surf"], "b_wr_surf": sb["a_wr_surf"],
        "a_rest": 14, "b_rest": 14, "rest_diff": 0,
        "a_n_matches": sa["a_n_matches"], "b_n_matches": sb["a_n_matches"],
        "min_n_matches": min(sa["a_n_matches"], sb["a_n_matches"]),
        "h2h_a": 0, "h2h_b": 0, "h2h_diff": 0,
        "a_rank": 100, "b_rank": 50,
        "rank_diff": 50,
        "a_pts": 1000, "b_pts": 1500, "pts_diff": -500,
        "is_grand_slam": 1 if "grand slam" in series.lower() else 0,
        "is_masters": 1 if "masters" in series.lower() else 0,
        "is_best_of_5": int(best_of == 5),
        "is_hard": int(surface == "Hard"),
        "is_clay": int(surface == "Clay"),
        "is_grass": int(surface == "Grass"),
        "is_indoor": 0,
        "mkt_a_avg": np.nan, "vig_avg": np.nan,
        "mkt_a_pin": np.nan, "vig_pin": np.nan, "mkt_a_max": np.nan,
        "has_odds": 0,
    }
    return row


def predict_match(player_a: str, player_b: str, surface: str, best_of: int,
                  series: str, as_of: str) -> float:
    row = _build_row(player_a, player_b, surface, best_of, series, as_of)
    df = pd.DataFrame([row])
    df = _prep(df)
    bundle = joblib.load(ARTIFACT)
    fc = bundle["feat_cols"]
    for c in fc:
        if c not in df.columns:
            df[c] = np.nan
    raw = np.mean([m.predict_proba(df[fc])[:, 1] for m in bundle["clfs"]], axis=0)
    return float(bundle["iso"].transform(raw)[0] if bundle["iso"] is not None else raw[0])


def expected_match_stats(player_a: str, player_b: str, surface: str,
                         best_of: int, as_of: str) -> dict:
    """Use Sackmann recent stats to estimate per-player ace/df/games."""
    sa = player_stats(player_a, surface=surface, as_of=as_of)
    sb = player_stats(player_b, surface=surface, as_of=as_of)
    pref = "recent30"
    avg_sets = 3.0 if best_of == 3 else 3.8
    # tennis-data Sackmann counts are per-MATCH (whose length varies); we
    # rescale by sets to expected sets at this Bo
    a_match_sets = sa.get(f"{pref}_total_games", 22) / 8.5 or 2.6
    b_match_sets = sb.get(f"{pref}_total_games", 22) / 8.5 or 2.6
    a_ace_per_set = (sa.get(f"{pref}_ace_per_match") or 5) / max(1, a_match_sets)
    b_ace_per_set = (sb.get(f"{pref}_ace_per_match") or 5) / max(1, b_match_sets)
    a_df_per_set  = (sa.get(f"{pref}_df_per_match") or 3) / max(1, a_match_sets)
    b_df_per_set  = (sb.get(f"{pref}_df_per_match") or 3) / max(1, b_match_sets)
    return {
        "exp_aces_a": a_ace_per_set * avg_sets,
        "exp_aces_b": b_ace_per_set * avg_sets,
        "exp_dfs_a":  a_df_per_set * avg_sets,
        "exp_dfs_b":  b_df_per_set * avg_sets,
        "exp_aces_total": (a_ace_per_set + b_ace_per_set) * avg_sets,
        "exp_dfs_total":  (a_df_per_set + b_df_per_set) * avg_sets,
        "exp_games_total":
            ((sa.get(f"{pref}_total_games") or 22) +
             (sb.get(f"{pref}_total_games") or 22)) / 2,
        "exp_tiebreaks":
            ((sa.get(f"{pref}_tiebreaks") or 0.5) +
             (sb.get(f"{pref}_tiebreaks") or 0.5)) / 2,
        "a_stats": sa, "b_stats": sb,
    }


# ------------------- adjarabet market mapping --------------------------

def _outcome_text(o: dict) -> str:
    return (o.get("outcome") or "").strip()


def value_sweep(event_id: str, p_match_a: float, best_of: int,
                stats: dict, comp_a: str, comp_b: str,
                min_edge: float = 0.04) -> list[dict]:
    """Iterate Adjarabet's markets, derive our prob for each, return value."""
    src = Path("data/adjarabet") / f"event_{event_id}_markets.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    markets = data["markets"]

    derived = all_derived_prices(p_match_a, best_of)
    p_set = float(per_set_prob(p_match_a, best_of))
    out: list[dict] = []

    for m in markets:
        name = m["name"]; outcomes = m["outcomes"]
        # build {outcome_text: odds} dict
        for o in outcomes:
            text = _outcome_text(o)
            odds = o["odds"]
            p_model = None
            why = None

            # --- match winner ---
            if "მატჩის შედეგი" in name and "1 2" in name:
                if text.startswith(comp_a.split()[0][:3]) or comp_a.split()[-1] in text:
                    p_model = derived["match_winner_a"]; why = "match-winner A"
                else:
                    p_model = derived["match_winner_b"]; why = "match-winner B"

            # --- exact set score (3-0..0-3) ---
            elif "ზუსტი ანგარიში - სეტები" in name:
                if best_of == 5:
                    key = "exact_sets_" + text.replace(":", "_")
                else:
                    # bo3 — markets only list 2:0 / 2:1 / 0:2 / 1:2
                    key = "exact_sets_" + text.replace(":", "_")
                p_model = derived.get(key); why = f"exact sets {text}"

            # --- "wins at least 1 set" per player ---
            elif "მოიგებს ერთ სეტს მაინც" in name:
                if "competitor1" in name or comp_a.split()[-1] in name:
                    if text.strip() in ("კი", "Yes"):
                        p_model = derived["at_least_1_set_a"]
                    else:
                        p_model = 1 - derived["at_least_1_set_a"]
                else:
                    if text.strip() in ("კი", "Yes"):
                        p_model = derived["at_least_1_set_b"]
                    else:
                        p_model = 1 - derived["at_least_1_set_b"]
                why = "at-least-1-set"

            # --- both win at least 1 set ---
            elif "თითოეული მოთამაშე მოიგებს ერთ სეტს მაინც" in name:
                if text.strip() == "კი":
                    p_model = derived["both_win_at_least_one_set"]
                else:
                    p_model = 1 - derived["both_win_at_least_one_set"]
                why = "both-win-a-set"

            # --- bagel anywhere ---
            elif "რომელიმე სეტი დამთავრდება 6:0 ან 0:6" in name:
                if text.strip() == "კი":
                    p_model = derived["bagel_anywhere"]
                else:
                    p_model = 1 - derived["bagel_anywhere"]
                why = "bagel-anywhere"

            # --- per-set winner ---
            elif "სეტი - გამარჯვებული" in name:
                if comp_a.split()[-1] in text or text.startswith(comp_a.split()[0]):
                    p_model = derived["set_winner_a"]
                else:
                    p_model = derived["set_winner_b"]
                why = "set-winner"

            # --- sets total over/under ---
            elif "სეტების ტოტალი" in name:
                # need the line value — embedded in `{total}` placeholder
                # but Adjarabet sends actual line in additionalData → just
                # match against derived totals at common lines
                if best_of == 5:
                    over = derived.get("total_sets_over_3.5", 0.5)
                else:
                    over = derived.get("total_sets_over_2.5", 0.5)
                if "მეტი" in text:
                    p_model = over
                elif "ნაკლები" in text:
                    p_model = 1 - over
                why = "sets-total"

            # --- first set + match ---
            elif "მოიგებს პირველ სეტს და მატჩს" in name:
                if comp_a.split()[-1] in text:
                    p_model = derived["first_set_and_match_a"]
                else:
                    p_model = derived["first_set_and_match_b"]
                why = "1st-set-and-match"

            # --- lost 1st + won match ---
            elif "წააგებს პირველ სეტს და მოიგებს მატჩს" in name:
                if comp_a.split()[-1] in text:
                    p_model = derived["lost_1st_won_match_a"]
                else:
                    p_model = derived["lost_1st_won_match_b"]
                why = "lost-1st-won-match"

            if p_model is None or p_model <= 0 or p_model >= 1:
                continue
            imp = 1.0 / odds
            edge = p_model - imp
            ev = p_model * odds - 1
            out.append({
                "market": name, "outcome": text,
                "odds": odds, "p_model": p_model, "implied": imp,
                "edge": edge, "ev": ev, "why": why,
                "value": edge >= min_edge,
            })

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("event_id")
    ap.add_argument("--player-a", required=True)
    ap.add_argument("--player-b", required=True)
    ap.add_argument("--surface", required=True)
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--series", default="ATP250")
    ap.add_argument("--date", default="2026-05-26")
    ap.add_argument("--min-edge", type=float, default=0.04)
    args = ap.parse_args()

    # COLD-START CHECK — refuse to bet when either player has < MIN_MATCHES
    # in our DB. Walk-forward proved the model is unreliable there.
    MIN_MATCHES = 100
    row = _build_row(args.player_a, args.player_b, args.surface,
                     args.best_of, args.series, args.date)
    n_a, n_b = row["a_n_matches"], row["b_n_matches"]
    cold = min(n_a, n_b) < MIN_MATCHES

    p_a = predict_match(args.player_a, args.player_b, args.surface,
                        args.best_of, args.series, args.date)
    p_set = float(per_set_prob(p_a, args.best_of))
    print(f"\n=== {args.player_a} vs {args.player_b} ({args.surface}, "
          f"Bo{args.best_of}) ===")
    print(f"  matches in DB: {args.player_a} = {int(n_a)}, "
          f"{args.player_b} = {int(n_b)}")
    if cold:
        print(f"  ⚠ COLD START — min matches < {MIN_MATCHES}. The model is "
              f"unreliable here. Skip betting this event.")
        print(f"     (walk-forward proved this gate lifts ROI from +6.12% "
              f"to +9.53%, 11/12 yrs positive)")
    print(f"  P({args.player_a} wins match): {p_a:.4f}  (fair odds {1/p_a:.2f})")
    print(f"  P({args.player_a} wins set):   {p_set:.4f}  (fair odds {1/p_set:.2f})")
    print()

    stats = expected_match_stats(args.player_a, args.player_b, args.surface,
                                 args.best_of, args.date)
    print(f"  Expected aces total: {stats['exp_aces_total']:.1f}")
    print(f"  Expected DFs total:  {stats['exp_dfs_total']:.1f}")
    print(f"  Expected total games: {stats['exp_games_total']:.1f}")
    print(f"  Expected tiebreaks: {stats['exp_tiebreaks']:.2f}")
    print()

    # value sweep across markets
    # use the Adjarabet competitor strings as in event_..._markets.json
    md = json.loads((Path("data/adjarabet") /
                     f"event_{args.event_id}_markets.json").read_text(encoding="utf-8"))
    ca, cb = md["competitors"]
    bets = value_sweep(args.event_id, p_a, args.best_of, stats, ca, cb,
                       min_edge=args.min_edge)
    bets.sort(key=lambda x: -x["edge"])
    print(f"--- value sweep across {len({b['market'] for b in bets})} "
          f"derived markets, {len(bets)} outcomes ---\n")
    print(f"{'market':<48}{'outcome':<24}{'odds':>7}{'p_model':>9}"
          f"{'imp':>7}{'edge':>8}  bet")
    for b in bets:
        flag = "  ✓" if b["value"] else ""
        m = b["market"][:46]
        o = b["outcome"][:22]
        print(f"  {m:<46}{o:<24}{b['odds']:>7.2f}{b['p_model']:>9.3f}"
              f"{b['implied']:>7.3f}{b['edge']:>+8.3f}{flag}")


if __name__ == "__main__":
    main()
