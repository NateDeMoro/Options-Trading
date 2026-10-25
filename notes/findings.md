# Findings: issues that would have skewed the results

A running log of problems caught during planning, review and data work that would have biased the backtest or its statistics. Each entry: what was wrong, how it was caught, which way it would have pushed the results, and the fix.

Status: fixed = merged or on a fix branch; open = known, not yet fixed; accepted = documented limitation.

## Look-ahead and the holdout

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 1 | Holdout not actually locked: phase 2 and 3 manual checks scored forecasts and ran backtests on post-2024-07 data | Plan review | Holdout results seen early, so later choices are contaminated and the "out-of-sample" test is not out of sample | `HOLDOUT_START` enforced in every phase; the engine's dated view refuses later dates until one frozen holdout run | fixed |
| 2 | Decision at 15:45 used that day's 16:00 close (HAR features) and the 17:15 end-of-day volume (stale flag) | Plan review | Information from after the trade decision leaks into the signal; overstates the filter | Forecasts use prior closes; volume is previous-day | fixed |
| 3 | Holdout rebuild of forecasts could alter pre-holdout forecasts | Phase 4 gate | Would silently change the in-sample signal when the holdout is opened | Test proves pre-holdout forecasts, bands and IV are bit-identical after the rebuild | fixed |
| 4 | Holdout could be "used up" by a failed file write after the result was recorded | Phase 4 gate | Once-only test lost or re-run, inviting cherry-picking | Daily data written before the result record | fixed |
| 5 | Dividend schedule needed past the holdout for late-June chains | Phase 2 gate | Strict truncation biased the 15:45 spot 0.3-1% low for ~60 days | Dividend calendar (published in advance) allowed past the lock; prices stay locked | accepted (documented) |

## Data

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 6 | ThetaData end-of-day bid/ask is the 17:15 NBBO, after the close; spreads like 0.45/3.25 on liquid strikes | Test pull | Fills at untradeable prices; costs wildly wrong | Fills from the 15:45 intraday snapshot | fixed |
| 7 | Strict put-call parity check flagged 34% of real quotes (American-style forward drift, not bad data) | Phase 1 implementation on real XLE | Phase 3 would skip many good days, a selection bias | Tolerance of max(3x pair width, 1% of forward) | fixed |
| 8 | Missing previous-day volume recorded as 0 | Phase 1 gate | Good quotes flagged stale; days skipped | Unknown volume is NaN and not treated as stale; empty reports retried | fixed |
| 9 | `.gitignore` entry `data/` also ignored the `vrp/data/` source package | Phase 1 implementation | Data-layer code silently missing from the public repo | Anchored to `/data/` | fixed |
| 10 | Download hung 5 hours: vendor client sets no request timeout | Monitoring the full download | Silent partial dataset | 300 s gRPC deadline per call, retried | fixed |
| 11 | Share splits and distributions ignored: XLE and XLK split 2:1 on 2025-12-05 (in the holdout); XLF's 2016-09-19 XLRE distribution moved its options to an adjusted root | Full code review, confirmed in downloaded data | Fake one-day losses of ~40-50% of open notional in the holdout and ~18% for XLF in-sample; would dominate the headline | Close positions before a corporate action and block entries whose expiry crosses it; restore as-traded dividends | fixed |
| 12 | Moneyness filter's forward guess can be hijacked by a zero-priced quote, permanently dropping at-the-money strikes from the cache | Full code review (synthetic repro) | Sells a ~14% out-of-the-money "straddle" or skips the day | Exclude zero and crossed quotes from the guess; detect and re-fetch affected days | fixed (code); run `--find-suspect-days` and re-fetch after the download |
| 13 | yfinance dividends are split-adjusted (XLE/XLK halved for all history) | Full code review | Spot and hedge dividends slightly off; fewer early assignments, mildly optimistic | Restore as-traded amounts | fixed |

## Volatility model and signal

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 14 | One signal variant blanked for a year after any single missing day | Phase 2 gate | Variant comparison biased by silent coverage loss | Trading-calendar alignment, 80% coverage rule | fixed |
| 15 | Missing interest rates silently became 0% | Phase 2 gate | IV, forward and spot quietly wrong in the 5% rate years | Hard error | fixed |
| 16 | Forecast ignored the decision day's own move up to 15:45 while IV already reflects it | Full code review | Filter fires right after shocks; signal partly measures "today moved" | HAR as of the 15:45 spot; target is the following 21 days | fixed |
| 17 | Ex-dividend price drops counted as volatility | Full code review | XLE forecast ~1 vol point high in high-dividend years | Realized vol on dividend-adjusted returns | fixed |
| 18 | QLIKE scored HAR with the square of its expected vol (understates expected variance by exp(sigma^2)) | Full code review | Could flip a close HAR vs trailing-RV ranking | Score with the expected variance | fixed |
| 30 | 30-day IV interpolated in calendar time across weekends | Full code review | IV30 ~1% high on Mondays; filter fires slightly more often | Interpolate in trading-day time | fixed |

## Backtest engine

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 19 | Known-answer test passed only after the seeds were changed | Phase 3 gate | A test tuned to pass proves nothing; could have hidden a real bias | 60 fresh paths showed no bias (t = -0.18); test uses contiguous seeds and a theory-justified bound | fixed |
| 20 | Random baseline's draws depended on which other tickers were in the run | Phase 3 gate | Baseline not reproducible per ticker | Seeded per ticker | fixed |
| 21 | Options with no usable quote priced at their last (calm) IV | Full code review | Crisis drawdowns and tail losses understated (total P&L unaffected) | Mark at the current at-the-money IV | fixed |
| 22 | Random baseline matched the filter's signal count, not its realized trades | Full code review | Baseline exposure differs from the filter's | Match realized entries | fixed |
| 23 | Combined portfolio divided by 3x capital before all tickers had data | Full code review | Early combined returns misstated | Use capital of the tickers present | fixed |

## Statistics and reporting

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 24 | Worst week and worst month computed by row position, so both equalled total return | Phase 4 gate | Wrong headline risk numbers | Calendar-based | fixed |
| 25 | Crisis table summed all random-sell draws | Phase 4 gate | Baseline crisis losses inflated ~1000x | Median per draw | fixed |
| 26 | Deflated Sharpe applied to filtered-minus-always returns (the skipped trades), not the filtered Sharpe | Full code review (simulated: bootstrap p ~ 0, DSR 0.02) | Would reject a filter that genuinely improves Sharpe; flips the headline | Deflate the filtered strategy's own Sharpe | fixed |
| 27 | Bootstrap block length estimator mostly noise and capped too low | Full code review (AR(1) simulation) | Confidence interval width partly random; too narrow for persistent P&L | Proper Politis-White estimate | fixed |
| 28 | Signal variants scored over different start dates | Full code review | Robustness table and deflated-Sharpe trial variance distorted | Common start date | fixed |
| 29 | One-sided p-value next to a two-sided interval; p-values could print as exactly 0 | Full code review | Inconsistent or overstated significance | Consistent sidedness and a +1 correction | fixed |
| 31 | Hedge financing at the plain T-bill rate (no borrow spread); margin reported but not enforced | Full code review | Mildly optimistic | Stated in README limitations | accepted (documented in README) |
| 32 | Coverage report mixed date formats (`2016-03-24` vs `2016-09-19 00:00:00`) when merging per-ticker runs | Full download | Cosmetic; risks mismatched joins if the file is read programmatically | Normalize dates when merging | open |

## Second review (of the review-fixes PR, with real data)

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 33 | The trading-day IV30 fix (#30) still annualized with calendar time, so IV30 now varies by weekday: ~3% high Mon-Wed, ~2% low Fri; on real data Friday IV30 is 0.7-1.2 vol points below midweek | Second review (synthetic + real chains) | A fix introduced its own bias: the filter fires more midweek, by about the size of the typical IV-minus-forecast spread | Annualize in trading-day units to match HAR (ratio exactly 1.0 on every weekday) | fixed |
| 34 | Random baseline draws the filter's realized entry count, but some drawn days are then skipped (no snapshot, corporate-action block), so it ends up with fewer trades | Second review | Random baseline slightly under-exposed; comparison mildly favours the filter | Draw only from days the engine would actually enter, or redraw until the count is met | fixed |
| 35 | A registry from old code (no filtered daily Sharpes) silently zeroes the deflation hurdle, leaving only a warning | Second review | Deflated Sharpe far too optimistic if an old registry is frozen | Raise an error when fewer than two variants have the field | fixed |
| 36 | Deflated Sharpe hurdle assumes unskilled trials centred at zero; all variants are short-vol with positive expected Sharpe | Second review | A value near 1 mostly reflects the variance premium, not filter skill; easy to over-read | README states it tests "does short-vol pay after multiple testing"; the bootstrap is the filter test | fixed |
| 37 | Primary's sample start depends on which variants are in the grid (longest warm-up wins) | Second review | Small lever to move the pre-registered sample via grid composition | Fix the common start in config before results (latest warm-up of the registered grid) | fixed |
| 38 | Combined risk metrics (turnover, margin share) divide by 3x capital while returns use capital of tickers present | Second review | Those metrics ~1/3 low on any date a ticker is missing (none today) | Use the same per-date capital | fixed |
| 39 | Holdout evaluation includes P&L from positions opened in June 2024 | Second review | Blurs the first month of the holdout with in-sample entries | Holdout counts only positions entered on or after 2024-07-01 | fixed |
| 40 | Suspect-day re-fetch deletes the cached day before downloading | Second review | A failed download turns a usable day into a missing one | Download first, replace only on success | fixed |
| 41 | Unquoted legs priced at the expiry's ATM IV, ignoring skew; pre-action closes on unusable quotes fill at the model mark with no spread | Second review | Small timing noise in marks; slightly optimistic exit cost on 3 action days | accepted (documented) |
| 42 | A day whose prior-day volume report is empty fails every retry (e.g. XLF 2016-09-20 after the distribution) | Second review (real data) | First days after a distribution silently dropped | Treat a known non-trading/empty prior day as unknown volume rather than failing | fixed |
| 43 | Strike-filter bug (#12) checked on the real cache: all 14 flagged days are false positives from sparse strikes | Second review (real data) | None observed; no re-fetch needed | — | verified no impact |
| 44 | Suspect-day re-fetch checked the empty-prior-day rule against its scratch directory, not the real cache | Gate on second-review fixes | Re-fetching a day after a no-data day (e.g. XLF 2016-09-19) would fail | Re-fetch passes the real cache for the prior-day lookup | fixed |
| 45 | Per-ticker rows had no per-date capital, so their turnover and margin share came out NaN | Gate on second-review fixes | Blank risk metrics in the headline table for single tickers | Fall back to fixed capital where per-date capital is missing | fixed |
| 46 | Deflated-Sharpe trial count drops variants whose filtered Sharpe is undefined | Gate on second-review fixes | Very slightly anti-conservative multiple-testing correction | Count all variants tried for N; use the defined ones for the variance | fixed |
