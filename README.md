# BORDA — Tennis Prediction System

A walk-forward-validated tennis match-winner model plus analytical
derivative-market pricing. Built around two free data sources
(tennis-data.co.uk for results + odds, Jeff Sackmann's GitHub for
serve stats) and an LGBM + XGBoost ensemble.

## What it does

- Pulls ATP + WTA singles results 2010–2025 (~63k matches) with
  Bet365 / Pinnacle / Max / Avg odds.
- Pulls Sackmann ATP + WTA + Challenger match stats (~220k matches)
  for aces, double faults, first-serve %, break points, service games.
- Engineers ~48 point-in-time features per match — surface-specific
  Elo, rolling form windows (5 / 10 / 20), head-to-head, ATP/WTA rank
  and points, rest days, tournament context.
- Walk-forward trains LGBM + XGBoost ensembles (3 seeds each),
  isotonic-calibrated, one fold per calendar year 2014–2025.
- Inverts the match-winner probability to a per-set probability and
  derives analytical prices for every set-level market — exact set
  scores, set handicaps, "wins at least one set", "first set + match",
  bagels, total sets.
- Pulls live odds from a real bookmaker (Adjarabet) via its public REST
  API and surfaces value bets across every derivable market.

## Walk-forward result

| setting | bets / yr | ROI | positive years |
| --- | --- | --- | --- |
| margin 0.05, MAX odds | 2,481 | +6.12% | 11 / 12 |
| + cold-start gate (min 100 matches) | ~700 | +9.53% | 11 / 12 |

The cold-start gate skips matches where either player has fewer than
100 matches in our DB — players who just broke into the ATP main tour
from Challenger / ITF are unreliable for the model and the gate
protects ROI without sacrificing much volume.

## Derivative-market calibration

Validated on 73k OOT predictions (2018–2025) against actual set scores:

| market | trustworthy? | notes |
| --- | --- | --- |
| match_winner | ✓ perfect (bias 0.0) | use as is |
| set_winner | ✓ perfect | use as is |
| first_set_and_match | ✓ bias 2pp | trust |
| lost_1st_won_match | ✓ bias 2pp | trust |
| exact_sets 3-1 / 1-3 | ✓ bias 1pp | trust |
| both_win_at_least_one_set | ✗ +9.7pp overestimate | needs calibration |
| total_sets_over (2.5 / 3.5 / 4.5) | ✗ +9pp overestimate | needs calibration |
| bagel_anywhere | ✗ +13.6pp overestimate | needs calibration |
| at_least_1_set | ✗ +4.8pp overestimate | needs calibration |

The IID-sets assumption is the cause: in real tennis the sets correlate
positively (winning set 1 → momentum + confidence), so sweeps happen
more than the formula predicts and 3 / 4 / 5-set matches happen less.
A per-market isotonic calibrator on top would close the gap — not yet
implemented.

## Layout

```
tennis/
├── data/                      SQLite + parquet artifacts (gitignored)
├── db.py                      schema + connect()
├── parse_score.py             "7-6(5) 6-4" → per-set tuples
├── markets.py                 derivative-market pricing
├── player_stats.py            Sackmann per-player aggregates
├── ingest/
│   ├── download.py            tennis-data.co.uk downloader
│   └── sackmann.py            Jeff Sackmann ATP / WTA / Challenger
├── features/
│   └── build.py               48-feature point-in-time matrix
├── models/
│   └── train.py               walk-forward LGBM + XGB ensemble
├── backtest/
│   ├── evaluate.py            margin sweep + cold-start gate
│   └── calibration.py         derivative-markets calibration audit
└── predict/
    ├── adjarabet_event.py     single Adjarabet event value sweep
    └── scan_adjarabet.py      scan ALL upcoming events
```

## Commands

```bash
# build from scratch
python -m tennis.ingest.download       # tennis-data.co.uk
python -m tennis.ingest.sackmann       # Sackmann serve stats
python -m tennis.features.build        # 48-feature matrix
python -m tennis.models.train          # walk-forward + final ensemble

# audit + backtest
python -m tennis.backtest.evaluate
python -m tennis.backtest.calibration

# live: scan Adjarabet's upcoming tennis
python -m tennis.predict.scan_adjarabet --days 2

# single event deep dive
python -m tennis.predict.adjarabet_event 6293440 \
    --player-a "Jaime Faria" --player-b "Denis Shapovalov" \
    --surface Clay --best-of 5 --series "Grand Slam"
```

## Honest caveats

- Backtested only — needs forward testing with live opening odds
  before real money goes near it.
- Cold-start gate is the difference between +6% and +9.5%; do not
  skip it.
- Derivative markets other than `match_winner` and `set_winner` are
  systematically biased upward by the IID-sets assumption. A
  per-market isotonic step is the next obvious fix.
- The Adjarabet scraper hits a public REST endpoint with browser
  headers; if they change the shape, the parser needs to follow.

## Requirements

Python 3.12+. Install:
```bash
pip install pandas numpy scikit-learn lightgbm xgboost joblib requests \
            openpyxl playwright
python -m playwright install chromium
```
