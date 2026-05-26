"""Player-level rolling statistics from Sackmann data.

For each market that depends on per-player serve / game characteristics
(aces, double faults, total games, breaks), we need the player's recent
averages — career, surface-specific, recent N matches.

  stats('Holger Rune', surface='Clay', as_of='2026-06-02')

Returns ace/df/svgms/bp-saved-pct etc., both career and rolling.
"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from tennis.db import connect
from tennis.parse_score import parse as parse_score


def _avg(rows: list[dict], key: str) -> float:
    xs = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(xs)) if xs else float("nan")


def stats(player: str, surface: str | None = None,
          as_of: str | None = None, recent_n: int = 30) -> dict[str, Any]:
    """Per-player Sackmann averages.

    `player` matches against `winner_name` / `loser_name` exactly (case-
    insensitive). `surface` filters Hard/Clay/Grass/Carpet; `as_of` is
    an ISO date, strictly before which matches are counted."""
    conn = connect()
    where = ["(winner_name = ? COLLATE NOCASE OR loser_name = ? COLLATE NOCASE)"]
    params: list = [player, player]
    if as_of:
        where.append("tourney_date < ?"); params.append(as_of)
    sql = (
        "SELECT * FROM sackmann WHERE " + " AND ".join(where) +
        " ORDER BY tourney_date"
    )
    rows = [dict(zip([d[0] for d in conn.execute(sql, params).description],
                     r)) for r in conn.execute(sql, params).fetchall()]
    conn.close()

    if surface:
        rows = [r for r in rows if (r.get("surface") or "") == surface]

    # convert to per-match player-side rows: a single dict per match with
    # the *target player's* stats whether they won or lost.
    p_rows: list[dict] = []
    for r in rows:
        if r["winner_name"].casefold() == player.casefold():
            p, o = "w", "l"          # player was the winner
        else:
            p, o = "l", "w"          # player was the loser
        ps = parse_score(r.get("score"))
        p_rows.append({
            "date": r.get("tourney_date"),
            "surface": r.get("surface"),
            "won": p == "w",
            "ace": r.get(f"{p}_ace"),
            "df":  r.get(f"{p}_df"),
            "svpt": r.get(f"{p}_svpt"),
            "1stIn": r.get(f"{p}_1stIn"),
            "1stWon": r.get(f"{p}_1stWon"),
            "2ndWon": r.get(f"{p}_2ndWon"),
            "SvGms": r.get(f"{p}_SvGms"),
            "bpSaved": r.get(f"{p}_bpSaved"),
            "bpFaced": r.get(f"{p}_bpFaced"),
            "opp_ace": r.get(f"{o}_ace"),
            "opp_df": r.get(f"{o}_df"),
            "opp_SvGms": r.get(f"{o}_SvGms"),
            "minutes": r.get("minutes"),
            "best_of": r.get("best_of"),
            "total_games": ps.total_games if ps.complete else None,
            "tiebreaks": ps.total_tiebreaks if ps.complete else None,
            "num_sets": ps.num_sets if ps.complete else None,
        })

    n = len(p_rows)
    out = {"player": player, "n_matches": n, "surface_filter": surface}
    if not p_rows:
        return out

    rec = p_rows[-recent_n:] if recent_n else p_rows

    for tag, src in (("career", p_rows), (f"recent{recent_n}", rec)):
        out[f"{tag}_ace_per_match"] = _avg(src, "ace")
        out[f"{tag}_df_per_match"]  = _avg(src, "df")
        out[f"{tag}_ace_per_svgm"]  = float(np.nanmean(
            [r["ace"] / r["SvGms"] for r in src if r.get("SvGms")]))
        out[f"{tag}_df_per_svgm"]   = float(np.nanmean(
            [r["df"] / r["SvGms"] for r in src if r.get("SvGms")]))
        # 1st serve in %
        f_in_p = [r["1stIn"] / r["svpt"] for r in src if r.get("svpt")]
        out[f"{tag}_first_serve_in"] = float(np.nanmean(f_in_p)) if f_in_p else float("nan")
        # 1st-serve points won %
        w1 = [r["1stWon"] / r["1stIn"] for r in src
              if r.get("1stIn") and r["1stIn"] > 0]
        out[f"{tag}_first_serve_won"] = float(np.nanmean(w1)) if w1 else float("nan")
        # break points saved %
        bps = [r["bpSaved"] / r["bpFaced"] for r in src
               if r.get("bpFaced") and r["bpFaced"] > 0]
        out[f"{tag}_bp_saved"] = float(np.nanmean(bps)) if bps else float("nan")
        # total games per match
        out[f"{tag}_total_games"] = _avg(src, "total_games")
        # tiebreaks per match
        out[f"{tag}_tiebreaks"] = _avg(src, "tiebreaks")

    out["win_rate"] = float(np.mean([r["won"] for r in p_rows]))
    return out


def find_name(query: str) -> list[str]:
    """Fuzzy search for player names in the Sackmann table."""
    conn = connect()
    rows = conn.execute(
        """SELECT name, COUNT(*) c FROM (
              SELECT winner_name AS name FROM sackmann
              UNION ALL SELECT loser_name FROM sackmann
           ) GROUP BY name HAVING name LIKE ? COLLATE NOCASE
           ORDER BY c DESC LIMIT 25""", (f"%{query}%",)).fetchall()
    conn.close()
    return [r[0] for r in rows]


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) > 1:
        q = sys.argv[1]
        if sys.argv[1].startswith("find:"):
            for n in find_name(q[5:]):
                print(n)
        else:
            print(json.dumps(stats(q, surface=sys.argv[2] if len(sys.argv) > 2 else None),
                             indent=2, default=str))
