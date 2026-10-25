"""Single source of parameters for the vol-selling pipeline.

Open when changing tickers, date range, the holdout date, snapshot timing, quote filters or
data paths.
"""
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TICKERS = ["XLE", "XLF", "XLK", "SPY"]
OPTION_START = dt.date(2016, 1, 1)
UNDERLYING_START = dt.date(1998, 12, 1)
# Every date on or after this is locked; only the phase 4 holdout step may read it.
HOLDOUT_START = dt.date(2024, 7, 1)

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

# Phase 2: vol model and signal
TRADING_DAYS = 252  # annualization for realized vol
DAYS_PER_YEAR = 365  # calendar-day year used for option time to expiry (matches quality.py)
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
