"""Tennis derivative-market pricing.

Given a match-winner probability `p_a` from our outcome model + the
match format (Best-of-3 or Best-of-5), invert to a per-set probability
and then derive analytical prices for every market that follows from
the set-by-set dynamics — exact set scores, "wins at least one set",
sets-handicaps, "first set + match" parlays, total sets, etc.

The standard formula tying match-winner prob to per-set prob:

    Bo3:  P(match) = p^2 + 2 * p^2 * (1 - p) = p^2 * (3 - 2p)
    Bo5:  P(match) = p^3 * (1 + 3(1-p) + 6(1-p)^2)
                   = p^3 * (10 - 15p + 6p^2)

We invert numerically per row. The result is the "implied per-set
probability" — what each individual set would have to settle at to
produce the headline match-winner price.

This module does NOT cover game-level markets (total games, per-set
exact game scores like 6-3) — those would need a separate game-level
model. It also does not cover serve stats (aces, double faults) — we
have no such data.

The functions are vectorised: pass a 1-D numpy array or scalar.
"""
from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------- per-set prob

def per_set_prob(p_match: float | np.ndarray, best_of: int = 3,
                 ) -> float | np.ndarray:
    """Invert match-winner prob to per-set prob (assumes IID sets)."""
    p_match = np.clip(np.asarray(p_match, dtype=float), 1e-6, 1 - 1e-6)
    # bisection — monotonic in p
    lo = np.zeros_like(p_match)
    hi = np.ones_like(p_match)
    for _ in range(60):
        mid = (lo + hi) / 2
        if best_of == 3:
            f = mid ** 2 * (3 - 2 * mid)
        elif best_of == 5:
            f = mid ** 3 * (10 - 15 * mid + 6 * mid ** 2)
        else:
            raise ValueError(f"unsupported best_of={best_of}")
        lo = np.where(f < p_match, mid, lo)
        hi = np.where(f >= p_match, mid, hi)
    return (lo + hi) / 2


# ---------------------------------------------------------------- set scores

def set_score_probs(p_set: float, best_of: int = 3) -> dict[str, float]:
    """P(2-0), P(2-1), P(0-2), P(1-2) for Bo3 — or 3-0..3-2 / 0-3..2-3 for Bo5.

    Returns a dict keyed by score from player A's perspective.
    """
    p = p_set
    q = 1.0 - p
    if best_of == 3:
        # A wins 2 sets first
        p20 = p * p                    # WW
        p21 = 2 * p * q * p            # WL-W or LW-W (last set must be W)
        p02 = q * q
        p12 = 2 * q * p * q
        return {"2:0": p20, "2:1": p21, "0:2": p02, "1:2": p12}
    elif best_of == 5:
        # A wins 3 sets first; combinations leading up where A finishes the set
        p30 = p ** 3
        p31 = 3 * p ** 2 * q * p       # one loss in first three, then win
        p32 = 6 * p ** 2 * q ** 2 * p  # 2W-2L in first four, then win
        p03 = q ** 3
        p13 = 3 * q ** 2 * p * q
        p23 = 6 * q ** 2 * p ** 2 * q
        return {"3:0": p30, "3:1": p31, "3:2": p32,
                "0:3": p03, "1:3": p13, "2:3": p23}
    raise ValueError(f"unsupported best_of={best_of}")


# ---------------------------------------------------------------- derived markets

def at_least_one_set(p_set: float, best_of: int = 3,
                     side: str = "a") -> float:
    """P(player wins ≥ 1 set). For Bo3, side a = 1 - q^2; Bo5 a = 1 - q^3."""
    if best_of == 3:
        return 1 - (1 - p_set) ** 2 if side == "a" else 1 - p_set ** 2
    if best_of == 5:
        return 1 - (1 - p_set) ** 3 if side == "a" else 1 - p_set ** 3
    raise ValueError


def both_win_set(p_set: float, best_of: int = 3) -> float:
    """P(each player wins at least one set) = 1 - P(sweep either way)."""
    sweep_a = p_set ** (2 if best_of == 3 else 3)
    sweep_b = (1 - p_set) ** (2 if best_of == 3 else 3)
    return 1 - sweep_a - sweep_b


def sets_handicap(p_set: float, line: float, best_of: int = 3,
                  side: str = "a") -> float:
    """P(player covers a set-handicap line).

    Handicap settles on net set difference (A_sets - B_sets) + line > 0.
    Common lines: ±1.5 (must win by 2+ for -1.5), ±2.5 (Bo5 only).
    """
    scores = set_score_probs(p_set, best_of)
    p = 0.0
    for s, q in scores.items():
        a_sets, b_sets = map(int, s.split(":"))
        diff = a_sets - b_sets if side == "a" else b_sets - a_sets
        if diff + line > 0:
            p += q
    return p


def total_sets_over(p_set: float, line: float, best_of: int = 3) -> float:
    """P(total sets played > line). Common lines: 2.5 (Bo3), 3.5/4.5 (Bo5)."""
    scores = set_score_probs(p_set, best_of)
    return sum(q for s, q in scores.items()
               if sum(map(int, s.split(":"))) > line)


def total_sets_under(p_set, line, best_of=3) -> float:
    return 1 - total_sets_over(p_set, line, best_of)


def first_set_and_match(p_set: float, best_of: int = 3,
                        side: str = "a") -> float:
    """P(player wins set 1 AND the match)."""
    # P(set1) * P(match | set1=A)
    # P(match | set1) needs win 1 more (Bo3) or 2 more (Bo5) sets out of the
    # remaining best_of-1; with IID-set assumption:
    rem = best_of - 1
    needed = (best_of + 1) // 2 - 1   # remaining sets to win
    p = p_set if side == "a" else (1 - p_set)
    q = 1 - p
    # P(win ≥ needed of remaining rem sets) — standard binomial tail
    from math import comb
    p_match_given_set1 = sum(
        comb(rem, k) * p ** k * q ** (rem - k)
        for k in range(needed, rem + 1)
    )
    return p * p_match_given_set1


def lost_first_set_won_match(p_set: float, best_of: int = 3,
                             side: str = "a") -> float:
    """P(player LOSES set 1 BUT wins the match)."""
    rem = best_of - 1
    needed = (best_of + 1) // 2
    p = p_set if side == "a" else (1 - p_set)
    q = 1 - p
    from math import comb
    p_match_given_lost1 = sum(
        comb(rem, k) * p ** k * q ** (rem - k)
        for k in range(needed, rem + 1)
    )
    return q * p_match_given_lost1


def set_winner(p_set: float, side: str = "a") -> float:
    """Per-set winner is just per-set prob (IID assumption)."""
    return p_set if side == "a" else (1 - p_set)


# ---------------------------------------------------------------- bagels

def bagel_anywhere(p_set: float, best_of: int = 3,
                   bagel_rate_per_set: float = 0.025) -> float:
    """P(at least one set ends 6:0 or 0:6).

    Empirical bagel rate ~2.5% per set in ATP/WTA main tour. We scale by
    closeness: tighter matches see fewer bagels, more lopsided more.
    """
    closeness = 1.0 - abs(p_set - 0.5) * 2     # 1 = even, 0 = sweep
    rate = bagel_rate_per_set * (1.0 + (1.0 - closeness) * 1.5)
    rate = float(np.clip(rate, 0.005, 0.20))
    # expected number of sets played (rough)
    n_sets_exp = sum(int(s.split(":")[0]) + int(s.split(":")[1])
                     * q for s, q in set_score_probs(p_set, best_of).items()) or 3
    n_sets_exp = max(2 if best_of == 3 else 3, n_sets_exp)
    return 1 - (1 - rate) ** n_sets_exp


# ---------------------------------------------------------------- value sweep

def all_derived_prices(p_match_a: float, best_of: int = 3) -> dict[str, float]:
    """Compute all derivable market probabilities for player A."""
    p_set = float(per_set_prob(p_match_a, best_of))
    out: dict[str, float] = {}
    out["match_winner_a"] = p_match_a
    out["match_winner_b"] = 1 - p_match_a
    out["set_winner_a"] = p_set
    out["set_winner_b"] = 1 - p_set
    out["at_least_1_set_a"] = at_least_one_set(p_set, best_of, "a")
    out["at_least_1_set_b"] = at_least_one_set(p_set, best_of, "b")
    out["both_win_at_least_one_set"] = both_win_set(p_set, best_of)
    out["first_set_and_match_a"] = first_set_and_match(p_set, best_of, "a")
    out["first_set_and_match_b"] = first_set_and_match(p_set, best_of, "b")
    out["lost_1st_won_match_a"] = lost_first_set_won_match(p_set, best_of, "a")
    out["lost_1st_won_match_b"] = lost_first_set_won_match(p_set, best_of, "b")
    out["bagel_anywhere"] = bagel_anywhere(p_set, best_of)
    out["no_bagel"] = 1 - out["bagel_anywhere"]
    # set scores
    for s, q in set_score_probs(p_set, best_of).items():
        out[f"exact_sets_{s.replace(':', '_')}"] = q
    # totals — Bo3 has 2 or 3 sets total, Bo5 has 3, 4, or 5
    if best_of == 3:
        out["total_sets_over_2.5"] = total_sets_over(p_set, 2.5, 3)
        out["total_sets_under_2.5"] = 1 - out["total_sets_over_2.5"]
    elif best_of == 5:
        out["total_sets_over_3.5"] = total_sets_over(p_set, 3.5, 5)
        out["total_sets_over_4.5"] = total_sets_over(p_set, 4.5, 5)
        out["total_sets_under_3.5"] = 1 - out["total_sets_over_3.5"]
        out["total_sets_under_4.5"] = 1 - out["total_sets_over_4.5"]
    # handicap lines (signed from A's perspective)
    for line in ([-1.5, 1.5] if best_of == 3 else [-2.5, -1.5, 1.5, 2.5]):
        out[f"sets_handicap_a_{line:+.1f}"] = sets_handicap(p_set, line, best_of, "a")
        out[f"sets_handicap_b_{-line:+.1f}"] = 1 - out[f"sets_handicap_a_{line:+.1f}"]
    return out
