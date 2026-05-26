"""Download Jeff Sackmann's tennis match files (with serve stats).

The tennis-data.co.uk data we already have gives us results + odds, but
no serve statistics. Sackmann's GitHub repos carry the full ATP/WTA
match-level stats — aces, double faults, first-serve %, break points,
service games, match minutes — which is what we need to model the
non-trivial Adjarabet markets (ace totals, double-fault totals, total
games, break counts, etc.).

  python -m tennis.ingest.sackmann
"""
from __future__ import annotations
import csv
import io
import sys
import time
from pathlib import Path

import requests

from tennis.db import connect

REPO_ATP = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"
REPO_WTA = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master"
UA = "Mozilla/5.0"
YEARS = list(range(2010, 2026))


SCHEMA = """
CREATE TABLE IF NOT EXISTS sackmann (
    sk_match_id  TEXT PRIMARY KEY,    -- tourney_id|match_num|year
    tour         TEXT,
    year         INTEGER,
    tourney_id   TEXT,
    tourney_name TEXT,
    surface      TEXT,
    draw_size    INTEGER,
    tourney_level TEXT,
    tourney_date TEXT,
    match_num    INTEGER,
    round        TEXT,
    best_of      INTEGER,
    minutes      INTEGER,

    winner_id    INTEGER,
    winner_name  TEXT,
    winner_hand  TEXT,
    winner_ht    INTEGER,
    winner_ioc   TEXT,
    winner_age   REAL,
    winner_rank  INTEGER,
    winner_pts   INTEGER,

    loser_id     INTEGER,
    loser_name   TEXT,
    loser_hand   TEXT,
    loser_ht     INTEGER,
    loser_ioc    TEXT,
    loser_age    REAL,
    loser_rank   INTEGER,
    loser_pts    INTEGER,

    score        TEXT,

    w_ace INTEGER, w_df INTEGER, w_svpt INTEGER,
    w_1stIn INTEGER, w_1stWon INTEGER, w_2ndWon INTEGER,
    w_SvGms INTEGER, w_bpSaved INTEGER, w_bpFaced INTEGER,
    l_ace INTEGER, l_df INTEGER, l_svpt INTEGER,
    l_1stIn INTEGER, l_1stWon INTEGER, l_2ndWon INTEGER,
    l_SvGms INTEGER, l_bpSaved INTEGER, l_bpFaced INTEGER
);

CREATE INDEX IF NOT EXISTS idx_sk_date ON sackmann(tourney_date);
CREATE INDEX IF NOT EXISTS idx_sk_winner ON sackmann(winner_name);
CREATE INDEX IF NOT EXISTS idx_sk_loser ON sackmann(loser_name);
CREATE INDEX IF NOT EXISTS idx_sk_tour ON sackmann(tour, year);
"""


def _i(v):
    if v in (None, "", "nan"): return None
    try: return int(float(v))
    except (TypeError, ValueError): return None


def _f(v):
    if v in (None, "", "nan"): return None
    try: return float(v)
    except (TypeError, ValueError): return None


def _parse_date(s):
    if not s: return None
    s = str(s)
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


def fetch_csv(url: str):
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
        if r.status_code != 200: return None
        return list(csv.DictReader(io.StringIO(r.text)))
    except Exception as e:
        print(f"  {url}: {e}", file=sys.stderr); return None


def parse_rows(rows, tour: str, year: int):
    out = []
    for r in rows:
        tid = r.get("tourney_id") or ""
        mn = r.get("match_num") or ""
        if not tid: continue
        out.append({
            "sk_match_id": f"{tour}|{year}|{tid}|{mn}",
            "tour": tour, "year": year,
            "tourney_id": tid,
            "tourney_name": r.get("tourney_name"),
            "surface": r.get("surface"),
            "draw_size": _i(r.get("draw_size")),
            "tourney_level": r.get("tourney_level"),
            "tourney_date": _parse_date(r.get("tourney_date")),
            "match_num": _i(mn),
            "round": r.get("round"),
            "best_of": _i(r.get("best_of")),
            "minutes": _i(r.get("minutes")),
            "winner_id": _i(r.get("winner_id")),
            "winner_name": r.get("winner_name"),
            "winner_hand": r.get("winner_hand"),
            "winner_ht": _i(r.get("winner_ht")),
            "winner_ioc": r.get("winner_ioc"),
            "winner_age": _f(r.get("winner_age")),
            "winner_rank": _i(r.get("winner_rank")),
            "winner_pts": _i(r.get("winner_rank_points")),
            "loser_id": _i(r.get("loser_id")),
            "loser_name": r.get("loser_name"),
            "loser_hand": r.get("loser_hand"),
            "loser_ht": _i(r.get("loser_ht")),
            "loser_ioc": r.get("loser_ioc"),
            "loser_age": _f(r.get("loser_age")),
            "loser_rank": _i(r.get("loser_rank")),
            "loser_pts": _i(r.get("loser_rank_points")),
            "score": r.get("score"),
            "w_ace": _i(r.get("w_ace")), "w_df": _i(r.get("w_df")),
            "w_svpt": _i(r.get("w_svpt")), "w_1stIn": _i(r.get("w_1stIn")),
            "w_1stWon": _i(r.get("w_1stWon")), "w_2ndWon": _i(r.get("w_2ndWon")),
            "w_SvGms": _i(r.get("w_SvGms")), "w_bpSaved": _i(r.get("w_bpSaved")),
            "w_bpFaced": _i(r.get("w_bpFaced")),
            "l_ace": _i(r.get("l_ace")), "l_df": _i(r.get("l_df")),
            "l_svpt": _i(r.get("l_svpt")), "l_1stIn": _i(r.get("l_1stIn")),
            "l_1stWon": _i(r.get("l_1stWon")), "l_2ndWon": _i(r.get("l_2ndWon")),
            "l_SvGms": _i(r.get("l_SvGms")), "l_bpSaved": _i(r.get("l_bpSaved")),
            "l_bpFaced": _i(r.get("l_bpFaced")),
        })
    return out


COLS = [
    "sk_match_id", "tour", "year", "tourney_id", "tourney_name",
    "surface", "draw_size", "tourney_level", "tourney_date", "match_num",
    "round", "best_of", "minutes",
    "winner_id", "winner_name", "winner_hand", "winner_ht", "winner_ioc",
    "winner_age", "winner_rank", "winner_pts",
    "loser_id", "loser_name", "loser_hand", "loser_ht", "loser_ioc",
    "loser_age", "loser_rank", "loser_pts", "score",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
]


def run(years=YEARS, pause=0.3):
    conn = connect()
    conn.executescript(SCHEMA)
    total = 0
    for tour, repo, prefix in (
        ("ATP", REPO_ATP, "atp_matches"),
        ("WTA", REPO_WTA, "wta_matches"),
        ("ATP_CH", REPO_ATP, "atp_matches_qual_chall"),
    ):
        for y in years:
            url = f"{repo}/{prefix}_{y}.csv"
            rows = fetch_csv(url)
            if rows is None:
                continue
            payload = parse_rows(rows, tour, y)
            qmarks = ",".join("?" * len(COLS))
            conn.executemany(
                f"INSERT OR REPLACE INTO sackmann ({','.join(COLS)}) VALUES ({qmarks})",
                [[r.get(c) for c in COLS] for r in payload],
            )
            conn.commit()
            total += len(payload)
            print(f"  {tour} {y}: {len(payload)} matches", flush=True)
            time.sleep(pause)
    cnt = conn.execute("SELECT COUNT(*) FROM sackmann").fetchone()[0]
    conn.close()
    print(f"\nDone. {total} rows written this run. Table now: {cnt} matches.")


if __name__ == "__main__":
    run()
