"""Robustness grids, crisis windows, the variant registry and the freeze record.

Open when changing which variants are swept, which windows are reported, or how the registry /
freeze guards the holdout. Every variant run is recorded in the registry (its count and the
dispersion of its filtered-strategy daily Sharpe ratios feed the deflated Sharpe). Every sweep
spec and the primary are scored on one common sample (from the latest first-entry date across
specs, or the fixed config.PRIMARY_SAMPLE_START), so Sharpe ratios, the heatmap and the trial variance compare like with like. `freeze` stores the registry digest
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


class RegistryError(RuntimeError):
    """Raised when the registry cannot support a deflated Sharpe (fewer than two scored variants)."""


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

    def _latest(self) -> dict:
        """Use for the latest filtered daily Sharpe of each distinct variant tried with current code
        (value may be NaN or None when the Sharpe was undefined). Old-format entries without the
        field are excluded; a rerun without it replaces (and drops) the older run."""
        latest = {}
        for e in self.entries:
            latest.pop(e["id"], None)
            if "sharpe_filtered_daily" in e:
                latest[e["id"]] = e["sharpe_filtered_daily"]
        return latest

    def _trials(self) -> dict:
        """Use for the variants with a finite filtered daily Sharpe (the trial variance's inputs).
        Raises RegistryError with fewer than two (an old-format registry, or a single run: nothing
        to deflate by)."""
        finite = {k: x for k, x in self._latest().items() if x is not None and np.isfinite(x)}
        if len(finite) < 2:
            raise RegistryError(
                f"{len(finite)} registry variants have a filtered daily Sharpe (need at least 2); "
                "the registry is from old code or the grid was not run - re-run the sweep "
                "(delete the old registry first)")
        return finite

    def n_variants(self) -> int:
        """Use for the number of distinct variants tried (the N in the deflated Sharpe): every
        variant run with current code, including ones whose Sharpe was undefined, so a variant that
        never traded still counts as a trial. Raises like trial_variance when it cannot be used."""
        self._trials()
        return len(self._latest())

    def trial_variance(self) -> float:
        """Use for the variance of the filtered strategy's daily Sharpe across distinct variants
        (latest run each, finite values only)."""
        return float(np.var(list(self._trials().values()), ddof=1))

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

def first_entry_date(daily: pd.DataFrame):
    """Use for the first date the always-sell strategy enters a trade (its first defined signal);
    NaT when it never does."""
    a = daily[(daily["strategy"] == "always") & (daily["n_entries"] > 0)]
    return a["date"].min() if len(a) else pd.NaT


def trim_from(daily: pd.DataFrame, start) -> pd.DataFrame:
    """Use to cut every strategy and ticker to the rows on or after one common start date."""
    return daily[daily["date"] >= pd.Timestamp(start)]


def trim_to_analysis(daily: pd.DataFrame) -> pd.DataFrame:
    """Use to start one spec's sample at its own first always-sell entry; sweeps use the later
    common start across specs (common_start) instead."""
    start = first_entry_date(daily)
    return daily.iloc[0:0] if pd.isna(start) else trim_from(daily, start)


def common_start(dailies) -> pd.Timestamp:
    """Use for the latest first-entry date across specs' daily frames (NaT if any never enters)."""
    starts = [first_entry_date(d) for d in dailies]
    return pd.NaT if not starts or any(pd.isna(x) for x in starts) else max(starts)


def returns(daily: pd.DataFrame, strategy: str, ticker: str = "COMBINED", col: str = "ret_excess"
            ) -> pd.Series:
    """Use for one strategy's daily return series indexed by date."""
    d = daily[(daily["strategy"] == strategy) & (daily["ticker"] == ticker)]
    return d.set_index("date")[col].sort_index()


def active_series(daily: pd.DataFrame, ticker: str = "COMBINED") -> pd.Series:
    """Use for filtered minus always-sell daily excess returns (the series behind the DSR)."""
    return (returns(daily, "filtered", ticker) - returns(daily, "always", ticker)).dropna()


def variant_metrics(daily: pd.DataFrame, ticker: str = "COMBINED") -> dict:
    """Use for the registry row of one variant: Sharpe of each side, their difference, the filtered
    strategy's daily (per-period) Sharpe for the deflated Sharpe, and the active daily Sharpe."""
    f, a = returns(daily, "filtered", ticker), returns(daily, "always", ticker)
    act = active_series(daily, ticker)
    sd = act.std(ddof=1) if len(act) > 1 else float("nan")
    sa = float(act.mean() / sd) if np.isfinite(sd) and sd > 0 else None
    sf, sa_ = metrics.sharpe(f), metrics.sharpe(a)
    fr = f.dropna()
    fsd = fr.std(ddof=1) if len(fr) > 1 else float("nan")
    sf_daily = float(fr.mean() / fsd) if np.isfinite(fsd) and fsd > 0 else None
    clean = lambda x: None if x is None or not np.isfinite(x) else float(x)
    return {"sharpe_filtered": clean(sf), "sharpe_always": clean(sa_),
            "sharpe_diff": clean(sf - sa_) if np.isfinite(sf) and np.isfinite(sa_) else None,
            "sharpe_filtered_daily": clean(sf_daily), "sharpe_active_daily": clean(sa),
            "n_obs": int(len(act))}


def run_sweep(specs, run_fn, registry: Registry, start=None) -> pd.DataFrame:
    """Use to run each spec via run_fn(spec) -> daily frame and tabulate it per ticker.

    Every spec is first run, then all are trimmed to one common start (`start` when given, as the
    pipeline does with config.PRIMARY_SAMPLE_START; else the latest first-entry date across specs;
    column `common_start`) before anything is scored or recorded, so the registry
    Sharpe ratios, the trial variance and the heatmap share one sample. Every spec is recorded in
    the registry (COMBINED metrics). The table has one row per (spec, ticker) with the Sharpe of
    filtered and always-sell and their difference.
    """
    specs = list(specs)
    dailies = [run_fn(spec) for spec in specs]
    start = common_start(dailies) if start is None else pd.Timestamp(start)
    rows = []
    for spec, daily in zip(specs, dailies):
        daily = daily.iloc[0:0] if pd.isna(start) else trim_from(daily, start)
        registry.record(spec, variant_metrics(daily, "COMBINED"))
        for t in sorted(daily["ticker"].unique()):
            lv = THRESHOLDS[spec.variant].index(spec.threshold) if spec.threshold in THRESHOLDS[spec.variant] else None
            rows.append({**asdict(spec), "id": spec.id, "level": lv, "ticker": t,
                         "common_start": start, **variant_metrics(daily, t)})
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
