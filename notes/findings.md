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

## Third review (five angles, real data: trade tracing, look-ahead, market conventions, data integrity, experimental design)

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 47 | XLE's $1.79 special distribution (ex 2019-12-30) made OCC cut every strike by $1.79 (53 -> 51.21), but yfinance records it as a dividend, so it was not treated as a corporate action | Third review (3 reviewers, confirmed in chain data) | 15:45 spot 3% high on 12-27, 8-9 spurious early assignments, open straddles settled against unadjusted strikes; about -0.4 to -0.8% of XLE capital over two days, and a fake +3% move fed into the forecast | `OCC_ADJUSTED_ACTIONS` in config (XLE 2019-12-30) merged with split dates as corporate actions (no entry crossing, pre-action close); its amount is excluded from the spot add-back (`spot_dividends`) but the hedge still receives it; `strike_adjustment_dates` detector surfaces unknown adjustments | fixed |
| 48 | SPY lists an expiry on 2018-12-05 (market closed for a national day of mourning); settlement looks up a close that does not exist | Third review (trade tracing, microstructure) | Any run including SPY crashes | Settle at the close of the last trading day on or before the listed expiry; an expiry on a closed day settles on the last trading day before it | fixed |
| 49 | Flat 1 bp hedge cost; daily hedging trades ~41x capital a year, and XLF ($20-40) has a 1-cent half-spread of ~1.7 bp | Third review (microstructure) | XLF costs understated ~$3-8k/yr per $1M; favours always-sell | Per-ticker hedge cost from price: half a 1-cent spread plus $0.0035 per share, converted to bps of traded notional daily (`CostModel.hedge_bps_at`) | fixed |
| 50 | Main test compares Sharpe of a part-time filter with a full-time ladder: with no skill the filter's Sharpe is ~0.5-0.7x always-sell's, so the gap mostly tracks the sign of always-sell's Sharpe | Third review (design, simulation) | Test can pass with no skill (when always-sell loses) or fail with real skill; costs alone flip the conclusion | Pre-registered test redefined before any results: skill regression of return on premium on entry band_z at equal exposure (`vrp/analysis/skill.py`), plus Sharpe vs T-bills for always-sell and filtered; filtered-minus-always kept but relabelled | fixed |
| 51 | Random baseline matches entry count but not the filter's clustering in time or its tilt toward high IV | Third review (design, simulation) | No-skill filter beats the random median 27% (base costs) or 88% (2x costs) of the time instead of 50% | No-skill baseline is now circular shifts of the filter's own entry pattern, per ticker and with one common shift, restricted to days always-sell entered (`ShiftedSell`) | fixed |
| 52 | Low power and no written decision rule: 80% power needs a ~1.2 Sharpe gap pre-holdout; the holdout is close to a coin flip | Third review (design, simulation) | An honest null is indistinguishable from "not enough data" unless stated up front | Decision rule written into the README (one-sided p < 0.05 on the skill slope), holdout descriptive, minimum detectable slope reported; pre-registration commit tag is applied by the coordinator after merge | fixed |
| 53 | Bootstrap is 13-29% over-confident on fat-tailed P&L (block length is not the cause) | Third review (design) | Confidence bound too tight; rejects slightly too often | Studentized block bootstrap (Ledoit-Wolf 2008) for all Sharpe tests; bootstrap SE and effective sample size reported | fixed |
| 54 | Deflated-Sharpe trial set includes execution variants (fills, costs, hedge frequency) and assumes independent days and variants | Third review (design) | Hurdle mis-sized in both directions | Trials are signal x threshold variants only (`spec_is_trial`); deflated Sharpe uses the bootstrap's effective sample size | fixed |
| 55 | Tail metrics, crisis table and equity curves compare unequal exposure (filter ~2.6 positions vs ~21) | Third review (design) | Filter looks ~4.7x safer on CVaR; at matched volatility its worst week is worse | Volatility-matched tail metrics (`vm_*`) and mean open positions beside every level metric; raw numbers labelled at actual exposure | fixed |
| 56 | Random band in the equity figure is pointwise: 73-87% of random paths leave it somewhere | Third review (design) | A filter crossing the band means nothing | Path-calibrated band (90% of whole paths inside) plus final-value rank | fixed |
| 57 | Fixed notional gives roughly fixed vega but risk per position grows with IV, and the filter tilts to high IV | Third review (design) | Filter P&L partly reflects larger risk per trade | Robustness spec sizing notional proportional to 1 / entry IV (`sizing=inv_iv`), outside the deflated-Sharpe trials | fixed |
| 58 | Freeze record stores no git commit, config hash or grid; registry and freeze files are deletable | Third review (design) | Pre-registration cannot be audited | Freeze record stores git commit, `vrp/config.py` hash, a source fingerprint of `vrp/` + `pyproject.toml`/`uv.lock` and the grid; freeze and `evaluate_holdout` refuse on a dirty tree or without git, and the holdout refuses if either hash differs | fixed |
| 59 | Unscheduled closure (2018-12-05, announced 12-01) counted in the IV30 trading-day count from early November; same for 2025-01-09 in the holdout | Third review (look-ahead) | IV30 +0.5 vol points for 19 days; no primary decision changed | `UNSCHEDULED_CLOSURES` (closure -> announcement date) in config; the IV30 trading-day count treats a closure as a holiday only from its announcement date | fixed |
| 60 | 15:45 spot reads high before ex-dividend dates (American early-exercise premium in the nearest expiry's forward) and uses dividend amounts not yet declared | Third review (look-ahead, microstructure, tracing) | +10-40 bp spot error on ~100 days per ticker; extra early assignments | 15:45 spot is the median over the three nearest expiries with at least 7 days; ex-dividend add-back uses the last dividend already paid, not the realized amount | fixed |
| 61 | In crashes most model marks come from strikes outside the downloaded +/-15% window (XLE 2020-03: 73% of open legs model-marked) | Third review (trade tracing) | Crisis drawdown and CVaR rest largely on model prices | Crisis table reports mean open positions and the model-mark share of open legs per window; README notes it | fixed |
| 62 | Primary filter fires on 0-2% of days in most years (HAR runs ~2 vol points above realized in calm years and its error band balloons after 2020), concentrated in 2020 and 2022 | Third review (data integrity) | Few, clustered trades; weak test | Not changed: the primary test (continuous band_z over all always-sell positions) no longer depends on how often the threshold fires; the filtered strategy's few clustered trades stay a documented limit of answer 2 and the filtered-minus-always comparison | accepted |
| 63 | Smaller conventions: SPY margin should be 15% (broad-based), no exchange/OCC fees, hedge unwind charged on physically delivered shares, short proceeds earn full T-bill rate | Third review (microstructure) | Small, mixed direction | SPY margin 15% (others 20%); $0.10 exchange/OCC/ORF fee per contract per leg on entry and buy-back; README documents the remaining conventions (full T-bill rate on short proceeds, hedge unwind on delivered shares) | fixed |
| 64 | Accounting reconciles exactly on real data (271 positions recomputed independently), no look-ahead under perturbation, IV30 tracks VIX (corr 0.98) and CBOE's XLE vol index (0.996) | Third review | — | — | verified |

## Fourth review (of the third-review PR #7)

| # | Issue | Caught by | Effect if missed | Fix | Status |
|---|---|---|---|---|---|
| 65 | Freeze and holdout always refuse in the documented workflow: the analysis writes untracked figures, so the clean-tree check fails | Fourth review | Pre-registration workflow unusable as written (fails safe) | Dirty check ignores untracked outputs (figures/, data/); tracked changes and untracked source still refuse | fixed |
| 66 | Per-ticker shifted baseline breaks the filter's cross-ticker clustering; a no-skill filter ranks ~40% instead of 50% when signals coincide across tickers | Fourth review (simulation) | Baseline rank and figure band biased against the filter | Common-shift baseline becomes the reference and the figure band | fixed |
| 67 | "Last paid" dividend estimate carries XLE's irregular $0.865 (2017-09) into the next quarter | Fourth review (real data) | 15:45 spot off ~0.5-0.7% for a few weeks; possible spurious assignments | Median of the last four paid dividends | fixed |
| 68 | Pooled skill test is dominated by the noisiest ticker (one ticker 3x noisier supplies ~64% of the slope's noise) | Fourth review (simulation) | Much lower power than necessary | Pre-registered inverse-variance weights by ticker (user decision) | fixed |
| 69 | Under very persistent signal and return regimes the 63-day block over-rejects (~9% vs 5%) | Fourth review (simulation) | A marginal pass could be a false positive | Pre-registered rule: must pass at both 63- and 126-day blocks (user decision) | fixed |
| 70 | Bootstrap SE ~6-16% too small in heavy tails: minimum detectable slope, effective n and Sharpe CIs optimistic; p-values at the zero boundary are fine | Fourth review (simulation) | Overstated precision in reported intervals | Label as approximate in README and tables | fixed |
| 71 | Quintile table sorts raw band_z across tickers, so ticker level differences can look like a slope | Fourth review | Descriptive table could contradict the regression | Sort within ticker | fixed |
| 72 | Holdout summary headlines the relabelled filter-minus-always test, not the primary skill test | Fourth review | Wrong result emphasized | Headline the skill test | fixed |
| 73 | Freeze lock does not cover data inputs or the code that produced the registry; re-freezing silently overwrites | Fourth review | Holdout could run on different data or a stale registry | Hash processed inputs at freeze; registry entries carry the source hash; refuse to overwrite a freeze without an explicit flag | fixed |
| 74 | Early-assignment check still sees XLE's OCC-adjusted special dividend | Fourth review | Latent: cannot fire while entries crossing the action are blocked | Use the same dividend series as the spot | fixed |
| 75 | Smaller: final-value rank never wired into outputs; "at actual exposure" labels missing in CSVs and drawdown figure; n_boot, seed and dropped-row rules not in README; no test that entry band_z equals the signal's band_z; stale docstrings | Fourth review | Reporting gaps | Wire, label, document, test | fixed |
| 76 | Verified: XLE 2019-12 and SPY 2018-12-05 now handled correctly on real data; pre-ex-dividend spot bias down from 8-12 bp to 2-3 bp; skill test size ~4-6% at 63-day blocks; no look-ahead or leakage in the skill test | Fourth review | — | — | verified |
| 77 | Skill bootstrap weights: per-resample variance floor of 1e-300 lets roundoff variance (~1e-17) on repeated or identical draws become a weight near 1e16 | Bug review of PR #7 | Garbage slopes in a resample distorting the SE and p-value | Relative variance and x-variation floors; a ticker needs at least 3 distinct drawn dates in a resample to carry weight | fixed |
| 78 | Bootstrap block as long as the sample makes every resample a rotation (se 0, p 1) | Bug review of PR #7 | A meaningless p of 1 (or a spurious pass logic path) at short samples | Return NaN and a `block_too_long` flag, so `passes` is None; same guard in the alpha bootstrap | fixed |
| 79 | `run_all` hardcodes the 63 and 126 blocks in the skill pass rule | Bug review of PR #7 | Config and pass rule can drift apart | `skill.passes_row` reads `config.SKILL_PASS_BLOCKS`; alpha reads `ALPHA_PASS_BLOCKS` | fixed |
| 80 | `--force-refreeze` silently overwrites the previous freeze record | Bug review of PR #7 | No audit trail of a deliberate refreeze, including one after a holdout result | Record `holdout_result_existed` and keep replaced records in `previous_freezes` | fixed |
| 81 | `inputs_hash` omits the trading-calendar files the holiday-aware IV reads | Bug review of PR #7 | A changed calendar would not void a freeze | Calendar parquet files are part of the hash | fixed |
| 82 | The filter-vs-always comparison confounds skill with time in the market (#50); no standalone headline for the filtered strategy | User decision, 2026-10-25 (before any results) | Neither the skill test nor the Sharpe gap isolates what the filter adds beyond selling volatility part-time | Primary test is the alpha of filtered on always-sell daily excess returns (`vrp/analysis/alpha.py`, joint day-pair block bootstrap, 63 and 126 rule, HAC cross-check, rank among common-shift draws); standalone filtered metrics as the headline; skill test moved to supporting; SE/MDE/n_eff labelled approximate (about 6-16% small, #70) | fixed |
