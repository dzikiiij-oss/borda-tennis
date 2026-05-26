"""Walk-forward calibration of every derivative market.

Match-winner is already validated (+6.12% ROI, 11/12 yrs). But the
derivative markets — exact set scores, "both win 1 set", first-set-and-
match, bagels, etc. — are built from a formula that ASSUMES IID sets.
That assumption can be wrong: a player who wins set 1 may have momentum
in set 2; a fatiguing opponent may collapse 6-0.

Before we bet a single dollar on a derivative market, we have to check:
when the model says "50% both win a set", do 50% of those matches
actually settle that way? Same for every other market.

For each OOT match:
  1. p_a = model match-winner prob (cached)
  2. p_set = per_set_prob(p_a, best_of)
  3. derived prices for every market
  4. ACTUAL outcome from the score in the matches table

Then per market: bin predictions, compare mean(prediction) vs actual
rate, compute Brier vs base-rate Brier.

  python -m tennis.backtest.calibration
"""
from __future__ import annotations
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tennis.db import connect
from tennis.markets import all_derived_prices

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

OOT = Path("tennis/data/tennis_oot_preds.parquet")


def _best_of(row) -> int:
    """Bo5 only for men's Grand Slams; everything else Bo3."""
    s = str(row.get("series", "")).lower()
    if row["tour"] == "ATP" and "grand" in s:
        return 5
    return 3


def actual_outcomes(match_row) -> dict[str, float]:
    """Compute ACTUAL outcome (0/1) for every derivable market from one
    match's set-by-set scores. `match_row` is from the matches table.

    Player A in the OOT row corresponds to `winner` if
    perspective_is_winner=True, else `loser`.
    """
    sets = []
    for i in range(1, 6):
        w, l = match_row.get(f"w_s{i}"), match_row.get(f"l_s{i}")
        if w is None or l is None or pd.isna(w) or pd.isna(l):
            continue
        sets.append((int(w), int(l)))
    if not sets:
        return {}
    # A = perspective player
    a_is_winner = bool(match_row["_perspective_is_winner"])
    a_sets_won = 0; b_sets_won = 0
    a_set_results = []
    bagel = False
    for w, l in sets:
        a_won_set = (w > l) if a_is_winner else (l > w)
        a_set_results.append(int(a_won_set))
        if a_won_set:
            a_sets_won += 1
        else:
            b_sets_won += 1
        if w == 0 or l == 0:
            bagel = True
    a_won_match = a_sets_won > b_sets_won
    a_won_first = a_set_results[0] == 1
    total_sets = a_sets_won + b_sets_won

    out = {}
    out["match_winner_a"] = float(a_won_match)
    out["match_winner_b"] = float(not a_won_match)
    out["set_winner_a"] = float(np.mean(a_set_results))   # rate across sets
    out["set_winner_b"] = float(1 - np.mean(a_set_results))
    out["at_least_1_set_a"] = float(a_sets_won >= 1)
    out["at_least_1_set_b"] = float(b_sets_won >= 1)
    out["both_win_at_least_one_set"] = float(a_sets_won >= 1 and b_sets_won >= 1)
    out["first_set_and_match_a"] = float(a_won_first and a_won_match)
    out["first_set_and_match_b"] = float((not a_won_first) and (not a_won_match))
    out["lost_1st_won_match_a"] = float((not a_won_first) and a_won_match)
    out["lost_1st_won_match_b"] = float(a_won_first and (not a_won_match))
    out["bagel_anywhere"] = float(bagel)
    out["no_bagel"] = float(not bagel)
    # exact set scores  (key format from markets.py: exact_sets_X_Y from A's POV)
    key = f"exact_sets_{a_sets_won}_{b_sets_won}"
    out[key] = 1.0
    # totals
    best_of = 5 if len(sets) > 3 or match_row.get("best_of") == 5 else 3
    if best_of == 3:
        out["total_sets_over_2.5"] = float(total_sets > 2)
        out["total_sets_under_2.5"] = float(total_sets <= 2)
    else:
        out["total_sets_over_3.5"] = float(total_sets > 3)
        out["total_sets_over_4.5"] = float(total_sets > 4)
        out["total_sets_under_3.5"] = float(total_sets <= 3)
        out["total_sets_under_4.5"] = float(total_sets <= 4)
    return out


def main():
    print("loading OOT preds and matches...")
    preds = pd.read_parquet(OOT)
    conn = connect()
    matches = pd.read_sql(
        """SELECT match_id, winner, loser, surface, best_of, tour,
                  w_sets, l_sets, w_s1, l_s1, w_s2, l_s2,
                  w_s3, l_s3, w_s4, l_s4, w_s5, l_s5
           FROM matches
           WHERE (comment IS NULL OR comment='Completed')""", conn)
    conn.close()
    df = preds.merge(matches, on="match_id", suffixes=("", "_m"))
    df = df[df.year >= 2018]                # only modern era
    df["_perspective_is_winner"] = df["perspective_is_winner"]
    df["_best_of"] = df.apply(_best_of, axis=1)
    print(f"  joined: {len(df)} OOT rows from {df.year.min()}-{df.year.max()}")

    # iterate
    bucket: dict[str, list] = {}
    rows = df.to_dict("records")
    print(f"  scoring {len(rows)} matches...")
    for i, r in enumerate(rows):
        if i and i % 20000 == 0:
            print(f"    {i}...")
        derived = all_derived_prices(float(r["p_a"]), r["_best_of"])
        actual = actual_outcomes(r)
        for k, p in derived.items():
            if k not in actual:
                # exact-set keys only populated for the one that happened
                if k.startswith("exact_sets_"):
                    actual_val = 0.0
                else:
                    continue
            else:
                actual_val = actual[k]
            bucket.setdefault(k, []).append((p, actual_val))

    print(f"\n{'market':<32}{'n':>8}{'pred_avg':>11}{'actual':>9}{'Brier':>9}"
          f"{'baseB':>9}{'beats?':>8}")
    print("─" * 84)
    summary = []
    for k, pairs in sorted(bucket.items()):
        if len(pairs) < 200:
            continue
        p = np.array([x[0] for x in pairs])
        y = np.array([x[1] for x in pairs])
        pred_mean = float(p.mean())
        actual_mean = float(y.mean())
        brier = float(np.mean((p - y) ** 2))
        base_rate = actual_mean
        base_brier = base_rate * (1 - base_rate)
        beats = "✓" if brier < base_brier else "✗"
        bias = pred_mean - actual_mean
        summary.append((k, len(pairs), pred_mean, actual_mean, brier,
                        base_brier, beats, bias))
        print(f"{k:<32}{len(pairs):>8}{pred_mean:>10.3f} {actual_mean:>8.3f}"
              f"{brier:>9.4f}{base_brier:>9.4f}{beats:>8}")

    print("\nBIAS (predicted − actual):")
    for k, n, pm, am, br, bb, beats, bias in sorted(summary,
                                                    key=lambda x: -abs(x[7])):
        marker = "🔴" if abs(bias) > 0.03 else ("🟡" if abs(bias) > 0.015 else "🟢")
        print(f"  {marker} {k:<30} bias={bias:+.3f}  ({n} samples)")

    # show calibration BINS for the most-bet markets
    print("\nBIN CALIBRATION (most-trafficked markets):")
    for target in ("match_winner_a", "both_win_at_least_one_set",
                   "at_least_1_set_a", "first_set_and_match_a",
                   "bagel_anywhere"):
        if target not in bucket: continue
        p = np.array([x[0] for x in bucket[target]])
        y = np.array([x[1] for x in bucket[target]])
        print(f"\n  {target}:")
        bins = np.linspace(0, 1, 11)
        for i in range(10):
            mask = (p >= bins[i]) & (p < bins[i + 1])
            if mask.sum() < 50:
                continue
            print(f"    p[{bins[i]:.1f},{bins[i+1]:.1f})  "
                  f"n={mask.sum():>5}  pred={p[mask].mean():.3f}  "
                  f"actual={y[mask].mean():.3f}  "
                  f"diff={p[mask].mean()-y[mask].mean():+.3f}")


if __name__ == "__main__":
    main()
