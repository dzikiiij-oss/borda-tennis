"""SQLite schema for the tennis matches database.

One row per match. Schema mirrors the tennis-data.co.uk Excel layout —
winner/loser are already labelled (no need to look up who won from a
score), and we keep their ranks/points, the score by set, and the
betting odds from Bet365, Pinnacle, plus the Max/Avg across books.

Tennis has just one odds snapshot per match in this source — there is
no opening/closing split like football-data carries. The closing-line
model approach from football does not transfer directly; instead the
strategy relies on a surface-aware Elo + form model that beats the
single posted line.
"""
from __future__ import annotations
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "tennis.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    match_id     TEXT PRIMARY KEY,    -- sha1(tour|year|location|date|winner|loser)
    tour         TEXT,                -- 'ATP' or 'WTA'
    year         INTEGER,
    location     TEXT,
    tournament   TEXT,
    series       TEXT,                -- ATP250 / ATP500 / Masters 1000 / Grand Slam / WTA equivalents
    court        TEXT,                -- Outdoor / Indoor
    surface      TEXT,                -- Hard / Clay / Grass / Carpet
    round        TEXT,                -- 1st Round, QF, SF, Final, etc.
    best_of      INTEGER,             -- 3 or 5
    date         TEXT,                -- ISO yyyy-mm-dd

    winner       TEXT,
    loser        TEXT,
    w_rank       INTEGER,
    l_rank       INTEGER,
    w_pts        REAL,
    l_pts        REAL,

    w_sets       INTEGER,
    l_sets       INTEGER,
    -- per-set scores (W1..W5 / L1..L5)
    w_s1 INTEGER, l_s1 INTEGER,
    w_s2 INTEGER, l_s2 INTEGER,
    w_s3 INTEGER, l_s3 INTEGER,
    w_s4 INTEGER, l_s4 INTEGER,
    w_s5 INTEGER, l_s5 INTEGER,

    comment      TEXT,                -- Completed / Retired / Walkover

    -- closing-ish odds (single snapshot in tennis-data)
    odds_w_b365 REAL, odds_l_b365 REAL,
    odds_w_pin  REAL, odds_l_pin  REAL,
    odds_w_max  REAL, odds_l_max  REAL,
    odds_w_avg  REAL, odds_l_avg  REAL,

    src          TEXT
);

CREATE INDEX IF NOT EXISTS idx_matches_date    ON matches(date);
CREATE INDEX IF NOT EXISTS idx_matches_winner  ON matches(winner);
CREATE INDEX IF NOT EXISTS idx_matches_loser   ON matches(loser);
CREATE INDEX IF NOT EXISTS idx_matches_tour    ON matches(tour, year);
CREATE INDEX IF NOT EXISTS idx_matches_surface ON matches(surface);

CREATE TABLE IF NOT EXISTS ingest_log (
    url        TEXT PRIMARY KEY,
    fetched_at TEXT,
    rows       INTEGER,
    status     TEXT,
    error      TEXT
);
"""

MATCH_COLUMNS = [
    "match_id", "tour", "year", "location", "tournament", "series",
    "court", "surface", "round", "best_of", "date",
    "winner", "loser", "w_rank", "l_rank", "w_pts", "l_pts",
    "w_sets", "l_sets",
    "w_s1", "l_s1", "w_s2", "l_s2", "w_s3", "l_s3",
    "w_s4", "l_s4", "w_s5", "l_s5",
    "comment",
    "odds_w_b365", "odds_l_b365", "odds_w_pin", "odds_l_pin",
    "odds_w_max", "odds_l_max", "odds_w_avg", "odds_l_avg",
    "src",
]


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def upsert_matches(conn: sqlite3.Connection, rows: list[dict]) -> int:
    if not rows:
        return 0
    sql = (
        f"INSERT OR REPLACE INTO matches ({','.join(MATCH_COLUMNS)}) "
        f"VALUES ({','.join('?' for _ in MATCH_COLUMNS)})"
    )
    payload = [[r.get(c) for c in MATCH_COLUMNS] for r in rows]
    conn.executemany(sql, payload)
    conn.commit()
    return len(payload)


def log_ingest(conn, url, rows, status, error=None):
    conn.execute(
        "INSERT OR REPLACE INTO ingest_log (url, fetched_at, rows, status, error) "
        "VALUES (?, datetime('now'), ?, ?, ?)",
        (url, rows, status, error),
    )
    conn.commit()


if __name__ == "__main__":
    init_db()
    print(f"Initialised {DB_PATH}")
