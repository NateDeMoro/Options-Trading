# Preliminary Notes: Data Availability and Plan

Status: draft plan, awaiting approval. No code written yet. Researched 2026-10-23.

## Data: what's available

In short, end-of-day data that includes bid and ask exists at prices you can afford. Intraday data does not. So the backtest will be end-of-day by design.

| Source | Cost | History | Bid/ask | Vol/OI | Notes |
|---|---|---|---|---|---|
| OptionMetrics IvyDB via WRDS | Free if your school subscribes | 1996– | Closing best bid/offer | Yes | Academic standard. Covers 2008. |
| Cboe DataShop EOD | ~$25–35/mo or $250–350/yr per symbol | 2012– | 15:45 ET snapshot | Yes | Prices come from a cert-site table, so check them. Also check whether a subscription includes back history. |
| ThetaData | Free tier ~1 yr EOD; $40/$80/$160 per month | 2020 / 2016 / 2012 by tier | Yes | Yes | Third-party sources conflict on the free tier. |
| Massive (ex-Polygon) | Quotes only on the $199/mo Advanced tier | 5+ yrs | Advanced tier only | Yes | Probably misses 2020. |
| DoltHub `post-no-preference/options` | Free | 2019– | Yes | No | Queried directly (details below). |

### What I checked in DoltHub directly

- **Missing fields:** no volume, no open interest, no underlying price, no snapshot time. The table has `date, act_symbol, expiration, strike, call_put, bid, ask, vol, delta, gamma, theta, vega, rho`.
- **Strike coverage:** the chain is truncated. XLF on 2024-03-15 had 38–50 contracts per expiry.
- **Early history is thin:** XLK had only one snapshot date in early February 2019, and it was a Saturday.
- **Quote quality:** deep in-the-money spreads are ~$4.50 wide. One XLE call and put share an identical IV of 1.44, which looks wrong.
- **March 2020:** my query timed out, so I couldn't confirm coverage.

My view: DoltHub is fine for building the code, but not for final results.

## Biases built into the data

- **End-of-day only:** we hedge once a day at the close and miss intraday moves. Filling at the midpoint makes results look better than reality. Main case: sell at the bid and buy at the ask. Report the midpoint result as the optimistic bound.
- **Timing mismatch:** Cboe snapshots options at 15:45, but the stock closes at 16:00. The underlying price has to be taken at 15:45 too.
- **American options on dividend payers:** the standard (Black-Scholes) pricing formula is only an approximation here. XLE pays a high dividend, so short calls can be exercised early before the ex-dividend date.
- **Gaps in Parkinson/Garman-Klass:** these estimators ignore overnight gaps, which leaves realized vol understated. Prefer Yang-Zhang, or Garman-Klass plus an overnight term.

## Plan

1. **Data and quality checks:** load the chains and run put-call parity, crossed or zero bids, stale quotes and spread-width checks.
2. **Realized vol:** daily price bars, the realized-vol estimators, and their target windows.
3. **Implied vol:** solve for IV, then interpolate a constant-maturity 30-day at-the-money IV. The SVI surface comes later and is optional.
4. **HAR forecast:** walk-forward with a gap between train and test. Score it with RMSE, MAE, QLIKE and the Mincer-Zarnowitz regression, against trailing RV and IV as baselines.
5. **Backtest:** daily loop with hedging, costs and margin.
6. **Robustness:** thresholds chosen on training data only, cost sensitivity, crisis windows, and block-bootstrap inference.
7. **Deliverables:** README and figures (vol surface, forecast vs realized, equity curves vs baselines).

## Open decisions

1. **Data source:** does the school have WRDS with OptionMetrics? If yes, use it. If not, it's Cboe DataShop or ThetaData Standard.
2. **Trade schedule:** monthly, non-overlapping trades give about 12 per year per ETF, which is too few to tell whether the filter helps. Recommendation: open a straddle every day as an overlapping ladder.
3. **Fills:** bid/ask as the main case, midpoint as the bound?
4. **SPY:** add it as a liquid reference alongside XLE, XLF and XLK?

## Sources

- [OptionMetrics on WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/optionmetrics)
- [UNC Charlotte IvyDB](https://belkcollegeofbusiness.charlotte.edu/databases/wrds/optionmetrics-ivydb)
- [Cboe DataShop EOD](https://datashop.cboe.com/option-quotes-end-of-day-with-calcs)
- [DataShop pricing (cert)](https://datashopcert.livevol.com/option-eod-summary)
- [ThetaData subscriptions](https://docs.thetadata.us/Articles/Getting-Started/Subscriptions.html)
- [FlashAlpha comparison](https://flashalpha.com/articles/options-data-pricing-comparison-flashalpha-thetadata-polygon-spotgamma-squeezemetrics)
- [Massive pricing](https://massive.com/pricing?product=options)
- [DoltHub 2020 post](https://www.dolthub.com/blog/2020-09-30-september-dataset-spotlight)
- [iVolatility](https://www.ivolatility.com/data-download-intro/)
- [qveris free-data guide](https://qveris.ai/guides/free-historical-options-data/)
