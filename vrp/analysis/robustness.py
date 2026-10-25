"""Robustness grids, crisis windows, the variant registry and the freeze record.

Open when changing which variants are swept, which windows are reported, or how the registry /
freeze guards the holdout. Every variant run is recorded in the registry (its count and the
dispersion of its Sharpe ratios feed the deflated Sharpe). `freeze` stores the registry digest
with the chosen spec; the holdout evaluation (inference.evaluate_holdout) refuses if the registry
changed afterwards. Pre-holdout only, except the post-holdout crisis windows which stay withheld
until the holdout has been run.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vrp import config
from vrp.analysis import metrics
from vrp.backtest.costs import CostModel
from vrp.signal import VARIANTS

# five thresholds per signal variant, each in that variant's own units (z-scores, vol points, ratio)
THRESHOLDS = {"band_z": [0.0, 0.5, 1.0, 1.5, 2.0], "premium_z": [0.0, 0.5, 1.0, 1.5, 2.0],
              "spread": [0.0, 0.01, 0.02, 0.04, 0.06], "ratio": [1.0, 1.05, 1.1, 1.2, 1.3]}
FILLS = ["bidask", "fraction", "mid"]
COST_LEVELS = {"zero": 0.0, "base": 1.0, "double": 2.0}
HEDGE_EVERY = [1, 5]  # daily (main) and weekly


class HoldoutError(RuntimeError):
    """Raised when the holdout may not be evaluated (no freeze, registry changed, already run)."""


@dataclass(frozen=True)
class Spec:
    """Use as one backtest variant: signal, threshold, fill model, cost level, hedge frequency."""
    variant: str = "band_z"
    threshold: float = 1.0
    fill: str = "bidask"
    cost_level: str = "base"
    hedge_every: int = 1

    @property
    def params_prefix(self) -> str:
        """Use to match this spec's rows in the backtest output (the `params` label up to the extra)."""
        from vrp.backtest.build import params_id
        return params_id(self.cost_model(), self.hedge_every)

    @property
    def id(self) -> str:
        return f"{self.variant}>{self.threshold:g}|{self.fill}|cost={self.cost_level}|hedge={self.hedge_every}"

    def cost_model(self) -> CostModel:
        """Use to turn the spec's fill and cost level into the engine's cost model."""
        m = COST_LEVELS[self.cost_level]
        return CostModel(self.fill, config.FILL_FRACTION, config.COMMISSION_PER_CONTRACT * m,
                         config.HEDGE_COST_BPS * m)


PRIMARY = Spec()


def grid_specs() -> list[Spec]:
    """Use for the sweep: signal x threshold, plus one-at-a-time fill, cost and hedge changes."""
    out = [Spec(variant=v, threshold=k) for v in VARIANTS for k in THRESHOLDS[v]]
    out += [Spec(fill=f) for f in FILLS if f != PRIMARY.fill]
    out += [Spec(cost_level=c) for c in COST_LEVELS if c != PRIMARY.cost_level]
    out += [Spec(hedge_every=h) for h in HEDGE_EVERY if h != PRIMARY.hedge_every]
    return out


# ---- registry and freeze ----------------------------------------------------------------------

class Registry:
    """Use to record every variant run (append-only JSON list); drives the deflated Sharpe inputs."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else []

    def record(self, spec: Spec, result: dict) -> None:
        """Use after every variant run, including reruns; entries are never edited or dropped."""
        self.entries.append({"id": spec.id, "spec": asdict(spec), **result})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=1, sort_keys=True))

    def n_variants(self) -> int:
        """Use for the number of distinct variants tried (the N in the deflated Sharpe)."""
        return len({e["id"] for e in self.entries})

    def trial_variance(self) -> float:
        """Use for the variance of the daily active Sharpe across distinct variants (latest run each)."""
        latest = {e["id"]: e["sharpe_active_daily"] for e in self.entries}
        v = [x for x in latest.values() if x is not None and np.isfinite(x)]
        return float(np.var(v, ddof=1)) if len(v) > 1 else 0.0

    def digest(self) -> str:
        """Use to detect any change to the registry after freezing."""
        return hashlib.sha256(json.dumps(self.entries, sort_keys=True).encode()).hexdigest()


def freeze(registry: Registry, spec: Spec, path) -> dict:
    """Use to lock the chosen spec and the registry state before the one holdout evaluation."""
    rec = {"spec": asdict(spec), "registry_digest": registry.digest(),
           "n_variants": registry.n_variants(),
           "frozen_at": pd.Timestamp.now(tz="UTC").isoformat()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


# ---- series helpers ---------------------------------------------------------------------------

def trim_to_analysis(daily: pd.DataFrame) -> pd.DataFrame:
    """Use to start the sample at the first date the always-sell strategy enters a trade
    (the first date with a defined signal), identically for every strategy and ticker."""
    a = daily[(daily["strategy"] == "always") & (daily["n_entries"] > 0)]
    if a.empty:
        return daily.iloc[0:0]
    return daily[daily["date"] >= a["date"].min()]


def returns(daily: pd.DataFrame, strategy: str, ticker: str = "COMBINED", col: str = "ret_excess"
            ) -> pd.Series:
    """Use for one strategy's daily return series indexed by date."""
    d = daily[(daily["strategy"] == strategy) & (daily["ticker"] == ticker)]
    return d.set_index("date")[col].sort_index()


def active_series(daily: pd.DataFrame, ticker: str = "COMBINED") -> pd.Series:
    """Use for filtered minus always-sell daily excess returns (the series behind the DSR)."""
    return (returns(daily, "filtered", ticker) - returns(daily, "always", ticker)).dropna()


def variant_metrics(daily: pd.DataFrame, ticker: str = "COMBINED") -> dict:
    """Use for the registry row of one variant: Sharpe of each side, their difference, active Sharpe."""
    f, a = returns(daily, "filtered", ticker), returns(daily, "always", ticker)
    act = active_series(daily, ticker)
    sd = act.std(ddof=1) if len(act) > 1 else float("nan")
    sa = float(act.mean() / sd) if np.isfinite(sd) and sd > 0 else None
    sf, sa_ = metrics.sharpe(f), metrics.sharpe(a)
    clean = lambda x: None if x is None or not np.isfinite(x) else float(x)
    return {"sharpe_filtered": clean(sf), "sharpe_always": clean(sa_),
            "sharpe_diff": clean(sf - sa_) if np.isfinite(sf) and np.isfinite(sa_) else None,
            "sharpe_active_daily": clean(sa), "n_obs": int(len(act))}


def run_sweep(specs, run_fn, registry: Registry) -> pd.DataFrame:
    """Use to run each spec via run_fn(spec) -> daily frame and tabulate it per ticker.

    Every spec is recorded in the registry (COMBINED metrics). The table has one row per
    (spec, ticker) with the Sharpe of filtered and always-sell and their difference.
    """
    rows = []
    for spec in specs:
        daily = trim_to_analysis(run_fn(spec))
        registry.record(spec, variant_metrics(daily, "COMBINED"))
        for t in sorted(daily["ticker"].unique()):
            lv = THRESHOLDS[spec.variant].index(spec.threshold) if spec.threshold in THRESHOLDS[spec.variant] else None
            rows.append({**asdict(spec), "id": spec.id, "level": lv, "ticker": t,
                         **variant_metrics(daily, t)})
    return pd.DataFrame(rows)


# ---- crisis windows ---------------------------------------------------------------------------

# (label, first day, last day, post_holdout): post-holdout windows are reported only after the holdout run
CRISIS_WINDOWS = [
    ("2018-02", "2018-02-01", "2018-02-28", False),
    ("2020-03", "2020-03-01", "2020-03-31", False),
    ("2022", "2022-01-01", "2022-12-31", False),
    ("2024-08", "2024-08-01", "2024-08-31", True),
    ("2025-04", "2025-04-01", "2025-04-30", True),
]


def _window_stats(g: pd.DataFrame) -> dict:
    """Use for one series' rows inside a crisis window: days, total return, worst day, drawdown."""
    r = g.sort_values("date")["ret_excess"]
    dd, _ = metrics.max_drawdown(r)
    return {"n_days": len(g), "total_return": float(r.sum()), "worst_day": float(r.min()),
            "max_drawdown": dd}


def crisis_table(daily: pd.DataFrame, holdout_done: bool = False, ticker: str = "COMBINED"
                 ) -> pd.DataFrame:
    """Use for per-window excess return, worst day and drawdown by strategy.

    Windows after HOLDOUT_START are withheld unless `holdout_done`; pre-holdout windows never
    include a post-holdout date.
    """
    rows = []
    d = daily[daily["ticker"] == ticker]
    for label, lo, hi, post in CRISIS_WINDOWS:
        if post and not holdout_done:
            continue
        lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
        if not post:
            hi = min(hi, pd.Timestamp(config.HOLDOUT_START) - pd.Timedelta(days=1))
        for name, g in d[d["date"].between(lo, hi)].groupby("strategy"):
            draws = [x for _, x in g.groupby("params")] if name == "random" else [g]
            per = pd.DataFrame([_window_stats(x) for x in draws])  # random: median over its draws
            rows.append({"window": label, "strategy": name, **per.median().to_dict()})
    return pd.DataFrame(rows, columns=["window", "strategy", "n_days", "total_return",
                                       "worst_day", "max_drawdown"])
