"""Parse tennis score strings like "7-6(5) 6-4" into per-set tuples.

Sackmann's `score` column carries the full match settled as a single
string. We need it broken out for the per-set / per-game markets:
total games, tiebreak presence, exact set scores (6:0..7:6), etc.

  parse("7-6(5) 6-4") -> [(7, 6, "5"), (6, 4, None)]
  parse("6-3 4-6 7-5") -> [(6, 3, None), (4, 6, None), (7, 5, None)]

Retired/walked-over matches may have partial info. We return what we
can parse and a `complete` flag.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

# A set token: <w>-<l>(<tb>)?  e.g. 6-3, 7-6(5), 7-5
SET_RE = re.compile(r"^(\d+)-(\d+)(?:\((\d+)\))?$")


@dataclass
class ParsedScore:
    sets: list[tuple[int, int, str | None]]   # per-set (winner_games, loser_games, tb)
    retired: bool
    complete: bool

    @property
    def total_games(self) -> int:
        return sum(w + l for w, l, _ in self.sets)

    @property
    def total_tiebreaks(self) -> int:
        return sum(1 for _, _, tb in self.sets if tb is not None)

    @property
    def num_sets(self) -> int:
        return len(self.sets)

    @property
    def w_sets_won(self) -> int:
        return sum(1 for w, l, _ in self.sets if w > l)

    @property
    def l_sets_won(self) -> int:
        return sum(1 for w, l, _ in self.sets if l > w)

    def set_buckets(self) -> dict[str, int]:
        """Bucket each set into 6:0..7:6 categories, where the leading
        number is the higher score regardless of who won."""
        out = {f"{x}:{y}": 0 for x, y in
               [(6, 0), (6, 1), (6, 2), (6, 3), (6, 4), (7, 5), (7, 6)]}
        for w, l, _ in self.sets:
            high, low = (w, l) if w > l else (l, w)
            key = f"{high}:{low}"
            if key in out:
                out[key] += 1
        return out


def parse(score: str | None) -> ParsedScore:
    if not score or not isinstance(score, str):
        return ParsedScore(sets=[], retired=False, complete=False)
    s = score.strip().lower()
    retired = "ret" in s or "w/o" in s or "def" in s or "abd" in s
    s = re.sub(r"\b(ret|w/o|def|abd|wo)\b\.?", "", s).strip()
    sets: list[tuple[int, int, str | None]] = []
    for token in s.split():
        m = SET_RE.match(token)
        if not m:
            continue
        w, l, tb = m.groups()
        try:
            sets.append((int(w), int(l), tb))
        except ValueError:
            continue
    return ParsedScore(sets=sets, retired=retired, complete=bool(sets) and not retired)


if __name__ == "__main__":
    for s in ["7-6(5) 6-4", "6-3 4-6 7-5", "6-2 6-3", "3-2 ret",
              "7-6(0) 6-7(4) 7-5 4-6 6-2", "6-0 6-0"]:
        p = parse(s)
        print(f'  {s:<35} sets={p.sets}  games={p.total_games}  '
              f'tb={p.total_tiebreaks}  buckets={p.set_buckets()}')
