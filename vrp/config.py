"""Single source of parameters for the vol-selling pipeline.

Open when changing tickers, date range, the holdout date, snapshot timing, quote filters or
data paths.
"""
import datetime as dt
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

TICKERS = ["XLE", "XLF", "XLK", "SPY"]
OPTION_START = dt.date(2016, 1, 1)
UNDERLYING_START = dt.date(1998, 12, 1)
# Every date on or after this is locked; only the phase 4 holdout step may read it.
HOLDOUT_START = dt.date(2024, 7, 1)
# Skill test (vrp.analysis.skill): bootstrap block length in entry dates, pre-registered at 63
# (about one holding period of ~30 days and the persistence of volatility regimes, with margin).
# The slope's p-value is reported at 21, 63 and 126. Pass rule (pre-registered): one-sided p < 0.05 at
# BOTH 63 and 126 (a very persistent regime can make 63 alone over-reject); 21 is a reported
# sensitivity only and never decides pass/fail.
SKILL_BLOCK = 63
SKILL_SENSITIVITY_BLOCKS = (21, 126)  # extra p-value columns (p_block_21, p_block_126)
SKILL_PASS_BLOCKS = (63, 126)  # the pass rule needs p < SKILL_ALPHA at each of these
SKILL_ALPHA = 0.05
# Alpha test (vrp.analysis.alpha, the primary filter test): filtered daily excess returns regressed on
# always-sell's; joint day-pair block bootstrap, one-sided alpha > 0. Same block rule as the skill
# test: p < SKILL_ALPHA at BOTH 63 and 126 trading days; 21 is a reported sensitivity only.
ALPHA_BLOCK = 63
ALPHA_PASS_BLOCKS = (63, 126)
ALPHA_SENSITIVITY_BLOCKS = (21,)

# Special distributions the OCC handled by adjusting option strikes (yfinance records them only as
# a dividend). Each is a corporate action for the engine (no entry crosses it, open straddles close
# the day before) and its amount is never added back to the forward in the 15:45 spot back-out:
# the strikes fell by `strike_adjustment`, so option prices never embed the distribution. The hedge
# still receives it as cash. Add any new one the strike-adjustment detector
# (vrp.data.suspect.strike_adjustment_dates) flags.
OCC_ADJUSTED_ACTIONS = {
    # XLE 2019-12-30: $1.791 special distribution, strikes reduced by $1.79 (e.g. 53 -> 51.21)
    "XLE": [{"ex_date": dt.date(2019, 12, 30), "strike_adjustment": 1.79, "distribution": 1.791}],
}

# Unscheduled full-day market closures: closure date -> the date it was announced. The IV30
# trading-day count treats a closure as a holiday only on snapshot dates on or after its announcement
# (before that nobody knew the market would be shut). Sources: 2018-12-05 (national day of mourning
# for President G.H.W. Bush, who died 2018-12-01; NYSE and Nasdaq announced the closure that
# weekend, 2018-12-01); 2025-01-09 (national day of mourning for President Carter: proclamation
# "Announcing the Death of James Earl Carter, Jr." signed 2024-12-29, Federal Register 2025-01-03;
# NYSE and Nasdaq announced the closure on the next business day, 2024-12-30 - the exchange notice
# date was not checked against the exchange's own page, so re-verify before relying on it).
UNSCHEDULED_CLOSURES = {
    dt.date(2018, 12, 5): dt.date(2018, 12, 1),
    dt.date(2025, 1, 9): dt.date(2024, 12, 30),
}

SNAPSHOT_TIME = dt.time(15, 45)  # minute boundary; sub-minute times can hang the vendor client
EARLY_CLOSE_OFFSET_MIN = 15  # snapshot is this many minutes before the scheduled close

MAX_DTE = 60
MONEYNESS_WINDOW = 0.15  # keep strikes within forward +/- 15%
MAX_REL_SPREAD = 0.5  # (ask - bid) / mid above this is flagged
STALE_DAYS = 3  # consecutive days of unchanged bid/ask with zero prior-day volume
PARITY_WIDTH_MULT = 3.0  # parity tolerance: this multiple of the pair's bid/ask width ...
PARITY_FORWARD_FLOOR = 0.01  # ... or this share of the forward, whichever is larger
MIN_PARITY_STRIKES = 3  # strikes needed per expiry to judge a parity outlier

FETCH_RETRIES = 3
FETCH_BACKOFF_SECONDS = 2.0
FETCH_WORKERS = 4
FETCH_TIMEOUT_SECONDS = 300.0  # gRPC deadline per vendor call; a normal SPY day takes well under this

DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_OPTIONS = RAW / "options"
RAW_UNDERLYING = RAW / "underlying"
RAW_CALENDAR = RAW / "calendar"
RAW_RATES = RAW / "rates.parquet"
PROCESSED = DATA / "processed"
CHAINS = PROCESSED / "chains"
QUALITY_REPORT = PROCESSED / "quality_report.csv"
COVERAGE_REPORT = PROCESSED / "coverage_missing.csv"
RESULTS = DATA / "results"
PROGRESS_LOG = RESULTS / "progress.log"  # appended by the backtest CLIs, one line per replay / sweep spec

# Phase 2: vol model and signal
TRADING_DAYS = 252  # annualization for realized vol
DAYS_PER_YEAR = 365  # calendar-day year used for option time to expiry (matches quality.py)
SPOT_MIN_DTE = 7  # expiries inside this many calendar days carry early-exercise noise: not used for the spot
SPOT_N_EXPIRIES = 3  # the 15:45 spot is the median over this many nearest eligible expiries
IV_TARGET_DAYS = 30  # constant-maturity implied vol horizon, calendar days
HAR_HORIZON = 21  # trading days in the forward realized-vol target
HAR_MIN_TRAIN_ROWS = 756  # three years of trading days before the first forecast
HAR_VOL_FLOOR = 0.01  # annualized vol floor before taking logs (zero-variance days)
BAND_WINDOW = 252  # trailing out-of-sample errors used for the forecast-error band
BAND_MIN_ERRORS = 126  # fewer errors than this and the band is missing
PREMIUM_WINDOW = 252  # trailing window for the spread median in the premium-adjusted z-score
PREMIUM_MIN_FRAC = 0.8  # share of the window that must hold a spread, else premium_z is NaN
MZ_LAGS = 21  # Newey-West lag for Mincer-Zarnowitz standard errors
FORECASTS = PROCESSED / "forecasts.parquet"
IV30 = PROCESSED / "iv30.parquet"
FORECAST_EVAL = RESULTS / "forecast_eval.csv"

# Phase 3: backtest engine
TARGET_DTE = 30  # entry expiry closest to this many calendar days ...
MIN_ENTRY_DTE = 21  # ... within [MIN_ENTRY_DTE, MAX_ENTRY_DTE]
MAX_ENTRY_DTE = 45
CONTRACT_MULTIPLIER = 100
CAPITAL_PER_TICKER = 1_000_000.0  # fixed capital base per ticker
ENTRIES_PER_CAPITAL = 21  # ladder depth: each entry's notional is capital / this
COMMISSION_PER_CONTRACT = 0.65  # per option contract per leg, entry only (a buy-back pays fees, not this)
OPTION_FEE_PER_CONTRACT = 0.10  # exchange + OCC + ORF fees per contract per leg, on entry and any buy-back
HEDGE_SPREAD_PER_SHARE = 0.01  # share-trade spread in dollars (1 cent); half is paid per share traded
HEDGE_COMMISSION_PER_SHARE = 0.0035  # per share traded; hedge cost in bps follows from the price
FILL_FRACTION = 0.5  # share of the half-spread paid in the "fraction" fill mode
MARGIN_PCT = 0.20  # CBOE naked-equity-option requirement: share of the underlying ...
MARGIN_PCT_BY_TICKER = {"SPY": 0.15}  # ... 15% for broad-based index ETF options (SPY); sector ETFs use 20%
MARGIN_MIN_PCT = 0.10  # ... and the floor for out-of-the-money options
IV_SIZING_REFERENCE = 0.20  # robustness sizing: notional scales by this / entry IV (1.0 at 20% vol)
COMBINED_TICKERS = ["XLE", "XLF", "XLK"]  # equal-capital primary portfolio (SPY reported alone)
DAILY_PNL = RESULTS / "daily_pnl.parquet"
POSITIONS = RESULTS / "positions.parquet"
SKIPPED_DAYS = RESULTS / "skipped_days.parquet"

# Fixed start of the analysis sample (primary and every sweep spec), set before any results from the
# registered grid's longest signal warm-up so grid composition cannot move it. Warm-up, in trading
# days after the first option snapshot (OPTION_START): premium_z needs a full-enough window of
# spreads (ceil(PREMIUM_MIN_FRAC * PREMIUM_WINDOW) - 1 days after the first spread) and the error
# band needs BAND_MIN_ERRORS errors that closed HAR_HORIZON days ago; the longest is premium_z.
# The HAR fit itself is trained on the underlying history from 1998, so it adds no delay.
# HOLIDAY_ALLOWANCE_DAYS pads the weekday count for market holidays so the start is never earlier
# than the first day every spec can trade (a few idle days would otherwise dilute Sharpe ratios).
SIGNAL_WARMUP_DAYS = max(math.ceil(PREMIUM_MIN_FRAC * PREMIUM_WINDOW) - 1, BAND_MIN_ERRORS + HAR_HORIZON)
HOLIDAY_ALLOWANCE_DAYS = 10
PRIMARY_SAMPLE_START = dt.date.fromisoformat(str(np.busday_offset(
    OPTION_START.isoformat(), SIGNAL_WARMUP_DAYS + HOLIDAY_ALLOWANCE_DAYS, roll="forward")))

# Freeze/holdout clean-tree check: untracked files under these prefixes (generated figures and the
# ignored data directory) do not make the tree dirty; tracked changes anywhere, and untracked files
# elsewhere (vrp/, tests/, notes/ ...), still do.
DIRTY_IGNORE_UNTRACKED = ("figures/", "data/")

# Shifted-pattern baselines used by the full run: the filter's entry pattern slid by every
# BASELINE_SHIFT_STEP trading days (one common shift across tickers), skipping shifts within one
# step of zero in either direction (near-copies of the filter). Systematic, so no seeds.
BASELINE_SHIFT_STEP = 21
BASELINE_STRATEGIES = ("random_common",)  # the per-ticker shift ("random") is biased (finding #66)

# Backtest replays run in a process pool: each worker holds every ticker's chains (about 1.5 GB), so
# 5 workers fit in 16 GB of RAM. 0 or 1 = serial in-process (tests set 0 in tests/conftest.py).
BACKTEST_WORKERS = 5
BACKTEST_PROGRESS = False  # True makes build.run / run_sweep log progress; the CLIs turn it on
