"""Progress lines for the long backtest runs.

Open when changing what the replay or sweep progress lines show. `emit` writes a line to stderr and
appends it to data/results/progress.log (config.PROGRESS_LOG); it does nothing unless progress is
on (config.BACKTEST_PROGRESS, set by the CLIs), so tests stay quiet.
"""
import sys
import time
from pathlib import Path

from vrp import config


def enabled(flag: bool | None = None) -> bool:
    """Use to resolve a per-call `progress` argument against config.BACKTEST_PROGRESS."""
    return config.BACKTEST_PROGRESS if flag is None else bool(flag)


def fmt_secs(s: float) -> str:
    """Use to print a duration as h:mm:ss."""
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def emit(msg: str, path=None) -> None:
    """Use to write one timestamped progress line to stderr and append it to the progress log."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, file=sys.stderr, flush=True)
    p = Path(config.PROGRESS_LOG if path is None else path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(line + "\n")


class Counter:
    """Use for done/total progress of one build.run: `tick` logs a finished replay with elapsed and a
    rough ETA (elapsed / done * remaining). A no-op when `on` is False."""

    def __init__(self, total: int, on: bool, path=None):
        self.total, self.on, self.path, self.done = total, on, path, 0
        self.t0 = time.monotonic()

    def tick(self, name: str, label: str, ticker: str, secs: float, quiet: bool = False) -> None:
        self.done += 1
        if not self.on:
            return
        el = time.monotonic() - self.t0
        eta = el / self.done * (self.total - self.done)
        tag = " (baseline input)" if quiet else ""
        emit(f"[{self.done}/{self.total}] {name} {label or '-'} {ticker}{tag} {secs:.1f}s "
             f"elapsed {fmt_secs(el)} eta {fmt_secs(eta)}", self.path)
