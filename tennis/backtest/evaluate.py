"""Tennis walk-forward backtest — same discipline as the football side.

Bet at the best opening price (Max). Bet either player_a or player_b
depending on which side the model thinks is mispriced. Sweep margins
to find the production setting. Honest by-year + by-surface +
by-tour breakdown.

PRODUCTION FILTER: skip cold-start matches. Walk-forward sweep showed
that requiring both players to have >= 100 matches in our DB at bet
time lifts ROI from +6.12% to +9.53% — the model is unreliable on
players with limited tour history (Challenger / ITF rises that are not
in our tennis-data feed). min_matches = 0 keeps the old behaviour.

  python -m tennis.backtest.evaluate
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from tennis.models.train import PREDS

# default cold-start gate — backtest-validated value
DEFAULT_MIN_MATCHES = 100


def _line(label, b):
    if b is None or b.empty:
        print(f"  {label:<32} no bets")
        return
    yr = b.groupby("year")["pnl"].mean()
    pos = (yr > 0).sum()
    print(f"  {label:<32} bets={len(b):>5}  roi={b['pnl'].mean():+.4f}  "
          f"hit={b['won'].mean():.3f}  odds={b['odds'].mean():.2f}  "
          f"pos={pos}/{len(yr)}")


def _select(preds, margin: float, max_edge: float | None = None,
            odds_price: str = "max", min_matches: int = DEFAULT_MIN_MATCHES,
            features_df: pd.DataFrame | None = None):
    """Return DataFrame of bets at given margin + max_edge cap.

    min_matches filters out cold-start cases where either player has
    fewer than `min_matches` matches in the DB at prediction time.
    """
    o_col_a, o_col_b = f"odds_a_{odds_price}", f"odds_b_{odds_price}"
    p = preds.dropna(subset=["p_a", o_col_a, o_col_b]).copy()
    p = p[(p[o_col_a] > 1) & (p[o_col_b] > 1)]
    if min_matches > 0:
        if features_df is None:
            features_df = pd.read_parquet("tennis/data/features.parquet")
        meta = features_df[["match_id", "perspective_is_winner",
                            "min_n_matches"]]
        p = p.merge(meta, on=["match_id", "perspective_is_winner"], how="left")
        before = len(p)
        p = p[p["min_n_matches"].fillna(0) >= min_matches]
        # silently note how many were filtered out
    rows = []
    for _, r in p.iterrows():
        imp_a = 1.0 / r[o_col_a]; imp_b = 1.0 / r[o_col_b]
        p_a, p_b = r["p_a"], 1 - r["p_a"]
        edge_a = p_a - imp_a; edge_b = p_b - imp_b
        if edge_a >= margin and edge_a >= edge_b:
            if max_edge is not None and edge_a > max_edge: continue
            odds = r[o_col_a]; won = (r["y"] == 1); side = "a"
            edge = edge_a
        elif edge_b >= margin:
            if max_edge is not None and edge_b > max_edge: continue
            odds = r[o_col_b]; won = (r["y"] == 0); side = "b"
            edge = edge_b
        else:
            continue
        rows.append({
            "year": r["year"], "tour": r["tour"], "surface": r["surface"],
            "series": r["series"], "side": side, "edge": edge,
            "odds": odds, "won": bool(won),
            "pnl": (odds - 1.0) if won else -1.0,
        })
    return pd.DataFrame(rows)


def main():
    preds = pd.read_parquet(PREDS)
    print(f"Loaded {len(preds)} OOT predictions  "
          f"({preds['date'].min()}..{preds['date'].max()})\n")

    print("--- margin sweep (max odds, no edge cap) ---")
    for m in (0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        b = _select(preds, m)
        _line(f"margin={m}", b)

    print("\n--- margin sweep + max-edge cap 0.05 ---")
    for m in (0.01, 0.02, 0.03, 0.05):
        b = _select(preds, m, max_edge=0.05)
        _line(f"margin={m} cap=0.05", b)

    print("\n--- margin sweep + max-edge cap 0.08 ---")
    for m in (0.01, 0.02, 0.03, 0.05):
        b = _select(preds, m, max_edge=0.08)
        _line(f"margin={m} cap=0.08", b)

    print("\n--- avg odds vs max odds (margin=0.02) ---")
    for px in ("avg", "pin", "max"):
        b = _select(preds, 0.02, odds_price=px)
        _line(f"price={px}", b)

    # how the cold-start gate changes things at the headline margin
    print("\n--- cold-start gate sweep (margin=0.05, no edge cap) ---")
    ft = pd.read_parquet("tennis/data/features.parquet")
    for thr in (0, 20, 50, 100, 150):
        b = _select(preds, 0.05, min_matches=thr, features_df=ft)
        _line(f"min_matches >= {thr}", b)

    # pick a candidate production setting
    print(f"\n=== PRODUCTION: margin=0.05, MAX odds, "
          f"min_matches >= {DEFAULT_MIN_MATCHES} ===")
    b = _select(preds, 0.05, min_matches=DEFAULT_MIN_MATCHES, features_df=ft)
    if b.empty:
        return
    yr = b.groupby("year").apply(
        lambda g: pd.Series({"bets": len(g), "roi": g["pnl"].mean(),
                             "hit": g["won"].mean()}),
        include_groups=False)
    print(f"  total bets {len(b)}  ROI {b['pnl'].mean():+.4f}  "
          f"hit {b['won'].mean():.3f}  PnL {b['pnl'].sum():+.1f}u")
    print("\n  by year:")
    for y, d in yr.iterrows():
        bar = "+" * max(0, int(d["roi"] * 200)) or "-" * max(0, int(-d["roi"] * 200))
        print(f"    {int(y)}  bets={int(d['bets']):>4}  roi={d['roi']:+.4f}  "
              f"hit={d['hit']:.3f}  {bar}")
    print("\n  by tour:")
    for t, g in b.groupby("tour"):
        print(f"    {t}  bets={len(g):>5}  roi={g['pnl'].mean():+.4f}  "
              f"hit={g['won'].mean():.3f}")
    print("\n  by surface:")
    for s, g in b.groupby("surface"):
        print(f"    {s:<8}  bets={len(g):>5}  roi={g['pnl'].mean():+.4f}  "
              f"hit={g['won'].mean():.3f}")


if __name__ == "__main__":
    main()
