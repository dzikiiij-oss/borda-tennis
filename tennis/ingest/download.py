"""Download historical match + odds data from tennis-data.co.uk.

One Excel per tour per year:
  ATP: http://www.tennis-data.co.uk/{year}/{year}.xlsx
  WTA: http://www.tennis-data.co.uk/{year}w/{year}.xlsx

Each row is one match: tournament + surface + winner/loser + ranks +
score + odds (Bet365, Pinnacle, Max, Avg).

  python -m tennis.ingest.download
"""
from __future__ import annotations
import hashlib
import io
import sys
import time

import pandas as pd
import requests

from tennis.db import connect, init_db, upsert_matches, log_ingest

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

YEARS = list(range(2010, 2026))   # 2010..2025 inclusive


def _sha1(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _f(v):
    try:
        if v is None or v != v:           # NaN check
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    f = _f(v)
    return int(f) if f is not None else None


def _date(v) -> str | None:
    if v is None or pd.isna(v):
        return None
    if isinstance(v, str):
        try:
            return pd.to_datetime(v).strftime("%Y-%m-%d")
        except Exception:
            return None
    try:
        return pd.Timestamp(v).strftime("%Y-%m-%d")
    except Exception:
        return None


def fetch_year(tour: str, year: int) -> pd.DataFrame | None:
    suffix = "w" if tour == "WTA" else ""
    url = f"http://www.tennis-data.co.uk/{year}{suffix}/{year}.xlsx"
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=40,
                         allow_redirects=True)
        if r.status_code != 200:
            print(f"  {url} -> HTTP {r.status_code}", file=sys.stderr)
            return None
        return pd.read_excel(io.BytesIO(r.content))
    except Exception as e:  # noqa: BLE001
        print(f"  {url} -> {e}", file=sys.stderr)
        return None


def parse(df: pd.DataFrame, tour: str, year: int) -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        winner = (str(r.get("Winner") or "")).strip()
        loser = (str(r.get("Loser") or "")).strip()
        date = _date(r.get("Date"))
        location = (str(r.get("Location") or "")).strip()
        if not winner or not loser or not date:
            continue
        rows.append({
            "match_id": _sha1(tour, year, location, date, winner, loser),
            "tour": tour, "year": int(year),
            "location": location,
            "tournament": (str(r.get("Tournament") or "")).strip(),
            "series": (str(r.get("Series") or r.get("Tier") or "")).strip(),
            "court": (str(r.get("Court") or "")).strip(),
            "surface": (str(r.get("Surface") or "")).strip(),
            "round": (str(r.get("Round") or "")).strip(),
            "best_of": _i(r.get("Best of")),
            "date": date,
            "winner": winner, "loser": loser,
            "w_rank": _i(r.get("WRank")), "l_rank": _i(r.get("LRank")),
            "w_pts": _f(r.get("WPts")),   "l_pts": _f(r.get("LPts")),
            "w_sets": _i(r.get("Wsets")), "l_sets": _i(r.get("Lsets")),
            "w_s1": _i(r.get("W1")), "l_s1": _i(r.get("L1")),
            "w_s2": _i(r.get("W2")), "l_s2": _i(r.get("L2")),
            "w_s3": _i(r.get("W3")), "l_s3": _i(r.get("L3")),
            "w_s4": _i(r.get("W4")), "l_s4": _i(r.get("L4")),
            "w_s5": _i(r.get("W5")), "l_s5": _i(r.get("L5")),
            "comment": (str(r.get("Comment") or "")).strip() or None,
            "odds_w_b365": _f(r.get("B365W")), "odds_l_b365": _f(r.get("B365L")),
            "odds_w_pin":  _f(r.get("PSW")),   "odds_l_pin":  _f(r.get("PSL")),
            "odds_w_max":  _f(r.get("MaxW")),  "odds_l_max":  _f(r.get("MaxL")),
            "odds_w_avg":  _f(r.get("AvgW")),  "odds_l_avg":  _f(r.get("AvgL")),
            "src": "tennis-data.co.uk",
        })
    return rows


def run(years=YEARS, pause: float = 0.4):
    init_db()
    conn = connect()
    total = 0
    for tour in ("ATP", "WTA"):
        for y in years:
            url = (f"http://www.tennis-data.co.uk/{y}"
                   f"{'w' if tour=='WTA' else ''}/{y}.xlsx")
            df = fetch_year(tour, y)
            if df is None:
                log_ingest(conn, url, 0, "fail")
                time.sleep(pause); continue
            try:
                rows = parse(df, tour, y)
                n = upsert_matches(conn, rows)
                total += n
                log_ingest(conn, url, n, "ok")
                print(f"  {tour} {y}: {n} matches")
            except Exception as e:  # noqa: BLE001
                log_ingest(conn, url, 0, "parse_error", str(e))
                print(f"  {tour} {y}: parse error {e}", file=sys.stderr)
            time.sleep(pause)

    cur = conn.execute("SELECT COUNT(*), COUNT(DISTINCT winner)+COUNT(DISTINCT loser) "
                       "FROM matches")
    cnt, _ = cur.fetchone()
    conn.close()
    print(f"\nDone. {total} matches written this run, DB total: {cnt}")


if __name__ == "__main__":
    run()
