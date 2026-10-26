"""Robustness grids, crisis windows, the variant registry and the freeze record.

Open when changing which variants are swept, which windows are reported, or how the registry /
freeze guards the holdout. Every variant run is recorded in the registry (its count and the
dispersion of its filtered-strategy daily Sharpe ratios feed the deflated Sharpe); only the signal x
threshold variants count as trials (execution variants - fill, cost level, hedge frequency, sizing
- change how a signal is traded, not which signal is chosen). Every sweep
spec and the primary are scored on one common sample (from the latest first-entry date across
specs, or the fixed config.PRIMARY_SAMPLE_START), so Sharpe ratios, the heatmap and the trial variance compare like with like. `freeze` stores the registry digest
with the chosen spec, the git commit, a hash of vrp/config.py, a fingerprint of all sources under
vrp/ plus pyproject.toml and uv.lock, a hash of the processed inputs (chains, underlying and rates
files) and the grid; it refuses on a dirty tree (untracked files under figures/ and data/ are
ignored) or without git, if any trial entry in the registry was produced by different sources
(each entry carries its source_hash), and if a freeze record or a holdout result already exists
unless `force_refreeze` is passed. The holdout evaluation (inference.evaluate_holdout) refuses if the
registry, the config hash, the source fingerprint or the inputs hash changed afterwards, or the tree
is dirty (docs, notes and tests may change). Pre-holdout only, except the post-holdout crisis windows which stay withheld
until the holdout has been run.
"""
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vrp import config, progress
from vrp.analysis import metrics
from vrp.backtest.costs import CostModel
from vrp.signal import VARIANTS

# five thresholds per signal variant, each in that variant's own units (z-scores, vol points, ratio)
THRESHOLDS = {"band_z": [0.0, 0.5, 1.0, 1.5, 2.0], "premium_z": [0.0, 0.5, 1.0, 1.5, 2.0],
              "spread": [0.0, 0.01, 0.02, 0.04, 0.06], "ratio": [1.0, 1.05, 1.1, 1.2, 1.3]}
FILLS = ["bidask", "fraction", "mid"]
COST_LEVELS = {"zero": 0.0, "base": 1.0, "double": 2.0}
HEDGE_EVERY = [1, 5]  # daily (main) and weekly
RANDOM_STRATEGIES = ("random", "random_common")  # shifted-pattern baselines: per-ticker and common shift
SIZINGS = ["fixed", "inv_iv"]  # fixed notional per entry (main) and notional proportional to 1 / IV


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
    sizing: str = "fixed"  # "inv_iv": notional proportional to 1 / entry IV (robustness only)

    @property
    def params_prefix(self) -> str:
        """Use to match this spec's rows in the backtest output (the `params` label up to the extra)."""
        from vrp.backtest.build import params_id
        return params_id(self.cost_model(), self.hedge_every, sizing=self.sizing)

    @property
    def id(self) -> str:
        base = f"{self.variant}>{self.threshold:g}|{self.fill}|cost={self.cost_level}|hedge={self.hedge_every}"
        return base if self.sizing == "fixed" else f"{base}|sizing={self.sizing}"

    @property
    def is_trial(self) -> bool:
        """Use to tell a signal x threshold variant (a deflated-Sharpe trial) from an execution or
        sizing variant of the primary."""
        return spec_is_trial(asdict(self))

    def cost_model(self) -> CostModel:
        """Use to turn the spec's fill and cost level into the engine's cost model."""
        return CostModel(self.fill).scaled(COST_LEVELS[self.cost_level])


def spec_is_trial(spec: dict) -> bool:
    """Use for a spec dict (a registry entry's `spec`): True when it only varies signal and threshold
    at the primary fill, cost level, hedge frequency and (default) sizing."""
    d = asdict(PRIMARY)
    return all(spec.get(k, d[k]) == d[k] for k in ("fill", "cost_level", "hedge_every", "sizing"))


PRIMARY = Spec()


def grid_specs() -> list[Spec]:
    """Use for the sweep: signal x threshold, plus one-at-a-time fill, cost, hedge and sizing changes."""
    out = [Spec(variant=v, threshold=k) for v in VARIANTS for k in THRESHOLDS[v]]
    out += [Spec(fill=f) for f in FILLS if f != PRIMARY.fill]
    out += [Spec(cost_level=c) for c in COST_LEVELS if c != PRIMARY.cost_level]
    out += [Spec(hedge_every=h) for h in HEDGE_EVERY if h != PRIMARY.hedge_every]
    out += [Spec(sizing=z) for z in SIZINGS if z != PRIMARY.sizing]
    return out


# ---- registry and freeze ----------------------------------------------------------------------

class Registry:
    """Use to record every variant run (append-only JSON list); drives the deflated Sharpe inputs."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else []

    def record(self, spec: Spec, result: dict) -> None:
        """Use after every variant run, including reruns; entries are never edited or dropped. Each
        entry carries the source_hash of the code that produced it (freeze checks it)."""
        self.entries.append({"id": spec.id, "spec": asdict(spec), "source_hash": source_hash(), **result})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=1, sort_keys=True))

    def _latest(self) -> dict:
        """Use for the latest filtered daily Sharpe of each distinct signal x threshold trial tried
        with current code (value may be NaN or None when the Sharpe was undefined). Execution and
        sizing variants are not trials and are skipped. Old-format entries without the field are
        excluded; a rerun without it replaces (and drops) the older run."""
        latest = {}
        for e in self.entries:
            if not spec_is_trial(e.get("spec", {})):
                continue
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

    def stale_source_ids(self) -> list:
        """Use for the ids of signal x threshold trials (latest run each) whose entry was produced by
        sources other than the current ones, or has no source_hash (an old-format entry)."""
        now = source_hash()
        latest = {}
        for e in self.entries:
            if spec_is_trial(e.get("spec", {})):
                latest[e["id"]] = e
        return sorted(i for i, e in latest.items() if e.get("source_hash") != now)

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


def source_hash() -> str:
    """Use for the fingerprint of every input that moves a result: the sha256 over all Python
    sources under vrp/ plus pyproject.toml and uv.lock (relative path and bytes, in sorted order).
    Docs, notes and tests are outside it, so they may change after the freeze."""
    files = sorted(f for f in (config.ROOT / "vrp").rglob("*.py") if "__pycache__" not in f.parts)
    files += [config.ROOT / "pyproject.toml", config.ROOT / "uv.lock"]
    h = hashlib.sha256()
    for f in files:
        if f.exists():
            h.update(f.relative_to(config.ROOT).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def is_dirty(status: str) -> bool:
    """Use for the clean-tree check on `git status --porcelain --untracked-files=all` output: True
    when any tracked file changed or any untracked file sits outside config.DIRTY_IGNORE_UNTRACKED
    (generated figures/ and data/ outputs are ignored; untracked source such as vrp/ is not)."""
    for line in status.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip().strip('"')
        if line.startswith("??") and path.startswith(tuple(config.DIRTY_IGNORE_UNTRACKED)):
            continue
        return True
    return False


def provenance() -> dict:
    """Use for the audit trail of the code that produced a freeze: the git commit (recorded for
    reference only) and whether the working tree had uncommitted changes (None when git is
    unavailable; untracked figures/ and data/ outputs do not count), the sha256 of vrp/config.py (every parameter that moves a result) and the
    source fingerprint of all of vrp/ plus the dependency files."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(config.ROOT), *args], capture_output=True, text=True,
                                  check=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=all")
    return {"git_commit": commit.strip() if commit else None,
            "git_dirty": None if status is None else is_dirty(status),
            "config_hash": hashlib.sha256((config.ROOT / "vrp" / "config.py").read_bytes()).hexdigest(),
            "source_hash": source_hash()}


def inputs_hash(chains_dir=None, underlying_dir=None, rates_path=None, calendar_dir=None) -> str:
    """Use for the fingerprint of the processed data a result was computed from: sha256 over the
    chain parquet files, the underlying parquet files, the rates file and the trading-calendar
    parquet files (the holiday-aware IV time reads them; name and bytes, sorted).
    Defaults are the config paths. Everything the holdout will read (including any holdout-period
    downloads) must be in place before freezing, since any change voids the freeze."""
    chains = Path(config.CHAINS if chains_dir is None else chains_dir)
    under = Path(config.RAW_UNDERLYING if underlying_dir is None else underlying_dir)
    rates = Path(config.RAW_RATES if rates_path is None else rates_path)
    cal = Path(config.RAW_CALENDAR if calendar_dir is None else calendar_dir)
    files = [("chains", f) for f in sorted(chains.glob("*.parquet"))]
    files += [("underlying", f) for f in sorted(under.glob("*.parquet"))]
    files += [("rates", rates)] if rates.exists() else []
    files += [("calendar", f) for f in sorted(cal.glob("*.parquet"))]
    h = hashlib.sha256()
    for kind, f in files:
        h.update(f"{kind}/{f.name}".encode() + b"\0")
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def require_clean(info: dict, when: str) -> None:
    """Use before freezing and before the holdout: raises HoldoutError unless git is available, the
    commit is known and the working tree is clean (so the fingerprints describe committed code)."""
    if not info.get("git_commit") or info.get("git_dirty") is not False:
        raise HoldoutError(f"cannot {when}: the git commit is unavailable or the working tree is dirty "
                           f"(commit={info.get('git_commit')}, dirty={info.get('git_dirty')}); commit first")


def grid_description() -> dict:
    """Use for the registered grid as stored in the freeze record: every spec plus the axes."""
    return {"specs": [asdict(s) for s in grid_specs()], "thresholds": THRESHOLDS, "fills": FILLS,
            "cost_levels": COST_LEVELS, "hedge_every": HEDGE_EVERY, "sizings": SIZINGS}


def check_provenance(rec: dict) -> None:
    """Use before the holdout run: raises HoldoutError unless git is available and the tree is clean,
    and the vrp/config.py hash and the source fingerprint match the frozen ones. Commits that only
    touch docs, notes or tests do not void the holdout; a record without provenance is refused. The
    hash of the processed inputs (inputs_hash) must match too."""
    frozen = rec.get("provenance")
    if not frozen:
        raise HoldoutError("the freeze record has no provenance (config hash, source hash); re-freeze")
    now = provenance()
    require_clean(now, "run the holdout")
    if not rec.get("inputs_hash"):
        raise HoldoutError("the freeze record has no inputs hash; re-freeze")
    if rec["inputs_hash"] != inputs_hash():
        raise HoldoutError("the processed inputs (chains, underlying, rates) changed after freezing; "
                           "the holdout is void")
    for key, what in (("config_hash", "vrp/config.py hash"), ("source_hash", "vrp source fingerprint")):
        if frozen.get(key) != now[key]:
            raise HoldoutError(f"{what} changed after freezing ({frozen.get(key)} -> {now[key]}); "
                               "the holdout is void")


def freeze(registry: Registry, spec: Spec, path, provenance_info: dict | None = None,
           holdout_path=None, force_refreeze: bool = False) -> dict:
    """Use to lock the chosen spec, the registry state, the code (commit, dirty flag, config hash),
    the processed inputs (inputs_hash) and the grid before the one holdout evaluation.

    Refuses on a dirty tree or without git; if any signal x threshold trial in the registry was
    produced by different sources than the current ones; if a freeze record already exists at
    `path`; or if a holdout result exists at `holdout_path`. `force_refreeze=True` (the CLI's
    --force-refreeze) lifts the last two refusals only: re-freezing replaces the record and is
    visible in `refrozen_at`; the record then also carries `holdout_result_existed` and keeps every
    replaced record in `previous_freezes` (an audit trail, oldest first).
    """
    info = provenance_info or provenance()
    require_clean(info, "freeze")
    if not force_refreeze:
        if Path(path).exists():
            raise HoldoutError(f"a freeze record already exists ({path}); pass force_refreeze "
                               "(--force-refreeze) to replace it")
        if holdout_path is not None and Path(holdout_path).exists():
            raise HoldoutError(f"a holdout result exists ({holdout_path}); freezing now would "
                               "follow the result - pass force_refreeze (--force-refreeze) to override")
    stale = registry.stale_source_ids()
    if stale:
        raise HoldoutError(f"{len(stale)} registry trials were produced by different sources than the "
                           f"current ones (e.g. {stale[0]}); re-run the sweep on a fresh registry")
    rec = {"spec": asdict(spec), "registry_digest": registry.digest(),
           "n_variants": registry.n_variants(), "grid": grid_description(),
           "provenance": info, "inputs_hash": inputs_hash(),
           "frozen_at": pd.Timestamp.now(tz="UTC").isoformat()}
    if force_refreeze:
        rec["holdout_result_existed"] = bool(holdout_path is not None and Path(holdout_path).exists())
    if force_refreeze and Path(path).exists():
        rec["refrozen_at"] = rec["frozen_at"]
        prior = json.loads(Path(path).read_text())
        rec["previous_freezes"] = [*prior.pop("previous_freezes", []), prior]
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
    dailies = []
    for i, spec in enumerate(specs, 1):
        log = config.BACKTEST_PROGRESS
        if log:
            progress.emit(f"spec {i}/{len(specs)} start {spec.id}")
        t0 = time.monotonic()
        dailies.append(run_fn(spec))
        if log:
            progress.emit(f"spec {i}/{len(specs)} done {spec.id} in {progress.fmt_secs(time.monotonic() - t0)}")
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
    """Use for one series' rows inside a crisis window: days, total return, worst day, drawdown,
    mean open positions (the exposure behind those levels) and the share of open legs marked by
    the model rather than a quote (strikes outside the downloaded window or unusable quotes)."""
    r = g.sort_values("date")["ret_excess"]
    dd, _ = metrics.max_drawdown(r)
    legs = float(g["n_open_legs"].sum()) if "n_open_legs" in g else float("nan")
    marks = float(g["n_model_marks"].sum()) if "n_model_marks" in g else float("nan")
    return {"n_days": len(g), "total_return": float(r.sum()), "worst_day": float(r.min()),
            "max_drawdown": dd, "mean_open": float(g["n_open"].mean()) if "n_open" in g else float("nan"),
            "model_mark_share": marks / legs if legs > 0 else float("nan")}


def crisis_table(daily: pd.DataFrame, holdout_done: bool = False, ticker: str = "COMBINED"
                 ) -> pd.DataFrame:
    """Use for per-window excess return, worst day and drawdown by strategy, with mean open
    positions and the model-mark share of open legs next to them (levels are at actual exposure).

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
            draws = [x for _, x in g.groupby("params")] if name in RANDOM_STRATEGIES else [g]
            per = pd.DataFrame([_window_stats(x) for x in draws])  # random: median over its draws
            rows.append({"window": label, "strategy": name, **per.median().to_dict()})
    return pd.DataFrame(rows, columns=["window", "strategy", "n_days", "total_return",
                                       "worst_day", "max_drawdown", "mean_open", "model_mark_share"])
