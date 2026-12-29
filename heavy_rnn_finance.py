#!/usr/bin/env python3
"""Heavy-tailed recurrent neural networks for fat-tailed stock returns.

Everything lives in this one file so the whole method can be read top to bottom:

1. Load daily prices: a local CSV snapshot, Yahoo Finance through ``yfinance``,
   or a synthetic heavy-tailed price series for an imaginary company.
2. Turn prices into daily log returns and build inputs that only use
   information known at each day's close (no look-ahead).
3. Build recurrent networks whose recurrent weights follow a symmetric Levy
   alpha-stable law. ``alpha = 2`` is the usual Gaussian case; smaller ``alpha``
   gives heavier tails (a few very strong connections). The scaling and the
   finite-size "edge of chaos" estimate follow Xie, Mihalas and Kusmierz
   (NeurIPS 2025).
4. Forecast the whole distribution of tomorrow's return with a Student-t output
   and compare against finance baselines (random walk, EWMA, GARCH(1,1)-t).
5. Score point accuracy, log score, Value-at-Risk backtests and run
   Diebold-Mariano tests, then save tables and figures.

Usage::

    python heavy_rnn_finance.py run --config config.yaml
    python heavy_rnn_finance.py run --config config.yaml --source yfinance
    python heavy_rnn_finance.py run --config config.yaml --quick
    python heavy_rnn_finance.py download --ticker NVDA --out data/NVDA_daily.csv

This is educational code. Nothing here is investment advice.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import logging
import math
import platform
import re
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import special, stats
from torch import nn
from torch.nn import functional as F

LOGGER = logging.getLogger("heavy_rnn_finance")

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

PERCENT = 100.0
MAD_TO_STD = 1.4826  # turns a median absolute deviation into a Gaussian-consistent std
MIN_DF = 2.0  # Student-t degrees of freedom stay above 2 so the variance is finite
LOG_SCALE_BOUNDS = (-8.0, 5.0)  # clamp for predicted log-scales (in target-scale units)
FAMILIES = ("student_t", "normal")
EVAL_SPLITS = ("train", "val", "test")

# Independent random-number streams, so changing one component never shifts another.
STREAM_RESERVOIR = 101
STREAM_LYAPUNOV = 102
STREAM_RNN_TORCH = 201
STREAM_RNN_INIT = 202
STREAM_RNN_SHUFFLE = 203
STREAM_CRITICAL_GAIN = 204
STREAM_SIMULATION = 301

# Reference categorical palette (fixed order) and neutral inks for figures.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e6e5e1"
CRITICAL = "#d03b3b"
ALPHA_SLOTS = (0, 1, 2, 4, 5, 6, 7)  # palette slot 3 (yellow) is kept for GARCH-t
GARCH_COLOR = PALETTE[3]


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    """Where the prices come from and how the timeline is split."""

    source: str = "csv"  # "csv" | "yfinance" | "synthetic"
    ticker: str = "NVDA"
    csv_path: str = "data/NVDA_daily.csv"
    start: str = "2004-01-01"  # first price used (the first year only warms the models up)
    end: str | None = None  # last price used; None means everything available
    train_start: str = "2005-01-01"  # samples are assigned to splits by their *target* date
    train_end: str = "2019-12-31"
    val_end: str = "2021-12-31"  # everything after this date is the test period
    synthetic_days: int = 5800
    synthetic_seed: int = 2024

    def __post_init__(self) -> None:
        if self.source not in {"csv", "yfinance", "synthetic"}:
            raise ValueError(f"data.source must be csv, yfinance or synthetic, got {self.source!r}")
        dates = [pd.Timestamp(d) for d in (self.start, self.train_start, self.train_end, self.val_end)]
        if not dates[0] < dates[1] < dates[2] < dates[3]:
            raise ValueError("Dates must satisfy start < train_start < train_end < val_end")
        if self.end is not None and pd.Timestamp(self.end) <= dates[3]:
            raise ValueError("data.end must be after val_end, otherwise there is no test period")


@dataclass(frozen=True)
class ReservoirConfig:
    """Heavy-tailed echo state network (fixed recurrent weights, trained readout)."""

    size: int = 300
    alphas: tuple[float, ...] = (1.0, 1.5, 2.0)
    gains: tuple[float, ...] = (0.1, 0.2, 0.5, 1.0, 2.0)
    input_scale: float = 0.5
    bias_scale: float = 0.2
    leak: float = 1.0
    ridge_grid: tuple[float, ...] = (1.0e-2, 1.0e-1, 1.0, 10.0)
    n_seeds: int = 5
    lbfgs_max_iter: int = 200
    lyapunov_burn_in: int = 100

    def __post_init__(self) -> None:
        _check(self.size >= 2, "reservoir.size must be at least 2")
        _check(all(0.0 < a <= 2.0 for a in self.alphas), "reservoir.alphas must lie in (0, 2]")
        _check(all(g > 0 for g in self.gains), "reservoir.gains must be positive")
        _check(0.0 < self.leak <= 1.0, "reservoir.leak must lie in (0, 1]")
        _check(all(r >= 0 for r in self.ridge_grid), "reservoir.ridge_grid must be non-negative")
        _check(self.n_seeds >= 1, "reservoir.n_seeds must be at least 1")


@dataclass(frozen=True)
class RNNVariant:
    """One trained recurrent model: cell type, recurrent initialisation and output head."""

    name: str
    cell: str = "rnn"  # "rnn" (tanh Elman network) | "lstm"
    init: str = "default"  # "default" (PyTorch) | "alpha_stable"
    alpha: float | None = None
    head: str = "student_t"  # "student_t" | "normal"

    def __post_init__(self) -> None:
        _check(self.cell in {"rnn", "lstm"}, f"{self.name}: cell must be rnn or lstm")
        _check(self.init in {"default", "alpha_stable"}, f"{self.name}: unknown init {self.init!r}")
        _check(self.head in FAMILIES, f"{self.name}: head must be one of {FAMILIES}")
        if self.init == "alpha_stable":
            _check(self.cell == "rnn", f"{self.name}: alpha_stable init is implemented for cell=rnn")
            _check(self.alpha is not None and 0 < self.alpha <= 2, f"{self.name}: alpha in (0, 2] needed")


def _default_variants() -> tuple[RNNVariant, ...]:
    return (
        RNNVariant("LSTM-t", cell="lstm"),
        RNNVariant("RNN-N", head="normal"),
        RNNVariant("RNN-t"),
        RNNVariant("HT-RNN-t a=2.0", init="alpha_stable", alpha=2.0),
        RNNVariant("HT-RNN-t a=1.5", init="alpha_stable", alpha=1.5),
        RNNVariant("HT-RNN-t a=1.0", init="alpha_stable", alpha=1.0),
    )


@dataclass(frozen=True)
class RNNConfig:
    """Recurrent networks trained end to end with backpropagation through time."""

    hidden_size: int = 64
    window: int = 60
    gain_multiplier: float = 1.0  # recurrent gain = multiplier * finite-size critical gain g*
    variants: tuple[RNNVariant, ...] = dataclasses.field(default_factory=_default_variants)
    n_seeds: int = 5
    learning_rate: float = 1.0e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    max_epochs: int = 150
    patience: int = 15
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        _check(self.hidden_size >= 2 and self.window >= 2, "rnn.hidden_size and rnn.window must be >= 2")
        _check(self.n_seeds >= 1 and self.max_epochs >= 1, "rnn.n_seeds and rnn.max_epochs must be >= 1")
        _check(len({v.name for v in self.variants}) == len(self.variants), "rnn.variants names must be unique")


@dataclass(frozen=True)
class EvalConfig:
    var_levels: tuple[float, ...] = (0.01, 0.05)
    interval: float = 0.90
    ewma_lambda: float = 0.94

    def __post_init__(self) -> None:
        _check(all(0 < q < 0.5 for q in self.var_levels), "evaluation.var_levels must lie in (0, 0.5)")
        _check(0 < self.interval < 1, "evaluation.interval must lie in (0, 1)")
        _check(0 < self.ewma_lambda < 1, "evaluation.ewma_lambda must lie in (0, 1)")


@dataclass(frozen=True)
class ForecastConfig:
    horizon: int = 20
    n_paths: int = 5000

    def __post_init__(self) -> None:
        _check(self.horizon >= 1 and self.n_paths >= 10, "forecast.horizon >= 1 and n_paths >= 10 needed")


@dataclass(frozen=True)
class Config:
    seed: int = 7
    output_dir: str = "outputs"
    threads: int = 0  # 0 keeps PyTorch's default number of CPU threads
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    reservoir: ReservoirConfig = dataclasses.field(default_factory=ReservoirConfig)
    rnn: RNNConfig = dataclasses.field(default_factory=RNNConfig)
    evaluation: EvalConfig = dataclasses.field(default_factory=EvalConfig)
    forecast: ForecastConfig = dataclasses.field(default_factory=ForecastConfig)


class DataError(RuntimeError):
    """Prices could not be obtained (no network, unknown ticker, empty download)."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _build(cls: type, raw: Mapping[str, Any] | None) -> Any:
    """Build a frozen dataclass from a mapping, rejecting unknown keys (typos fail loudly)."""
    raw = dict(raw or {})
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise ValueError(f"Unknown key(s) for {cls.__name__}: {unknown}. Allowed: {sorted(names)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def config_from_dict(raw: Mapping[str, Any]) -> Config:
    raw = dict(raw)
    rnn_raw = dict(raw.pop("rnn", None) or {})
    variants = rnn_raw.pop("variants", None)
    if variants is not None:
        rnn_raw["variants"] = tuple(_build(RNNVariant, v) for v in variants)
    sections = {
        "data": _build(DataConfig, raw.pop("data", None)),
        "reservoir": _build(ReservoirConfig, raw.pop("reservoir", None)),
        "rnn": _build(RNNConfig, rnn_raw),
        "evaluation": _build(EvalConfig, raw.pop("evaluation", None)),
        "forecast": _build(ForecastConfig, raw.pop("forecast", None)),
    }
    top = _build(Config, raw)
    return dataclasses.replace(top, **sections)


class _ConfigLoader(yaml.SafeLoader):
    """SafeLoader that also reads numbers such as 1e-3 as floats (plain YAML 1.1 needs 1.0e-3)."""


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as handle:
        return config_from_dict(yaml.load(handle, Loader=_ConfigLoader) or {})


def quick_config(cfg: Config) -> Config:
    """A tiny version of ``cfg`` that exercises every code path in about a minute."""
    variants = [v for v in cfg.rnn.variants if v.cell == "rnn"][:1]
    variants += [v for v in cfg.rnn.variants if v.init == "alpha_stable"][:1]
    return dataclasses.replace(
        cfg,
        reservoir=dataclasses.replace(
            cfg.reservoir,
            size=60,
            alphas=tuple(sorted({min(cfg.reservoir.alphas), max(cfg.reservoir.alphas)})),
            gains=tuple(cfg.reservoir.gains[:: max(1, len(cfg.reservoir.gains) // 3)][:3]),
            ridge_grid=cfg.reservoir.ridge_grid[-1:],
            n_seeds=1,
            lbfgs_max_iter=50,
        ),
        rnn=dataclasses.replace(
            cfg.rnn, hidden_size=16, window=20, variants=tuple(variants), n_seeds=1, max_epochs=2, patience=2
        ),
        forecast=dataclasses.replace(cfg.forecast, horizon=5, n_paths=200),
    )


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def make_rng(*keys: int) -> np.random.Generator:
    """Independent, reproducible random generator for a tuple of integer keys."""
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def torch_seed(*keys: int) -> int:
    return int(make_rng(*keys).integers(0, 2**31 - 1))


def robust_scale(values: np.ndarray, axis: int | None = 0) -> np.ndarray:
    """Median absolute deviation scaled to match the std of Gaussian data.

    Under fat tails the sample std is dominated by a handful of extreme days,
    so the MAD is the more stable yardstick for scaling inputs.
    """
    values = np.asarray(values, dtype=float)
    center = np.median(values, axis=axis, keepdims=True)
    scale = MAD_TO_STD * np.median(np.abs(values - center), axis=axis)
    return np.where(scale > 0, scale, 1.0)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inverse_softplus(value: float) -> float:
    return float(value + math.log(-math.expm1(-value)))


def configure_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    LOGGER.handlers.clear()
    LOGGER.setLevel(level)
    LOGGER.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


# -----------------------------------------------------------------------------
# Data: loading prices
# -----------------------------------------------------------------------------


def download_prices(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Daily split- and dividend-adjusted OHLCV from Yahoo Finance via ``yfinance``.

    ``end`` is exclusive (a yfinance convention).
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("yfinance is not installed. Run `pip install yfinance`.") from exc
    try:
        frame = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=True, actions=False)
    except Exception as exc:  # yfinance raises different network errors depending on its HTTP backend
        raise DataError(
            f"Could not download {ticker!r} from Yahoo Finance ({type(exc).__name__}: {exc}). "
            "Check your internet connection, or run with --source csv to use the bundled snapshot."
        ) from exc
    if frame is None or frame.empty:
        raise DataError(f"Yahoo Finance returned no rows for {ticker!r}; check the ticker and connection.")
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)  # keep the exchange's local calendar date
    frame.index = index.normalize()
    frame.index.name = "Date"
    columns = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in frame.columns]
    return frame[columns]


def read_price_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    lookup = {c.lower().strip(): c for c in frame.columns}
    if "date" not in lookup or "close" not in lookup:
        raise ValueError(f"{path}: the CSV needs at least 'Date' and 'Close' columns")
    frame = frame.rename(
        columns={lookup[k]: k.title() for k in ("date", "open", "high", "low", "close", "volume") if k in lookup}
    )
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.set_index("Date")


def make_synthetic_prices(
    start: str,
    n_days: int,
    seed: int,
    initial_price: float = 50.0,
    drift: float = 5.0e-4,
    omega: float = 1.5e-5,
    arch: float = 0.08,
    garch: float = 0.90,
    nu: float = 4.0,
) -> pd.DataFrame:
    """Closing prices of an imaginary company with fat tails and volatility clustering.

    Daily log returns follow a GARCH(1,1) process with standardized Student-t
    shocks. The defaults give an unconditional daily volatility of about 2.7%
    (similar to a volatile tech stock) and a tail index of ``nu = 4``.
    """
    _check(arch + garch < 1, "synthetic GARCH parameters must satisfy arch + garch < 1")
    rng = make_rng(seed)
    variance = omega / (1.0 - arch - garch)
    shocks = rng.standard_t(nu, size=n_days) * math.sqrt((nu - 2.0) / nu)  # unit-variance t shocks
    returns = np.empty(n_days)
    for t in range(n_days):
        eps = math.sqrt(variance) * shocks[t]
        returns[t] = drift + eps
        variance = omega + arch * eps * eps + garch * variance
    close = initial_price * np.exp(np.cumsum(returns))
    dates = pd.bdate_range(start=start, periods=n_days, name="Date")
    return pd.DataFrame({"Close": close}, index=dates)


def validate_prices(frame: pd.DataFrame) -> pd.DataFrame:
    if "Close" not in frame.columns:
        raise ValueError("Price data must contain a 'Close' column")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        dupes = frame.index[frame.index.duplicated()].unique()[:5]
        raise ValueError(f"Duplicate dates in price data, for example {list(dupes)}")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    if close.isna().any():
        raise ValueError(f"{int(close.isna().sum())} missing or non-numeric closing prices")
    if (close <= 0).any():
        raise ValueError("Closing prices must be strictly positive")
    frame = frame.copy()
    frame["Close"] = close.astype(float)
    return frame


def load_prices(cfg: DataConfig, snapshot_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load prices for ``cfg`` and describe where they came from."""
    if cfg.source == "csv":
        path = Path(cfg.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Use --source yfinance to download fresh data.")
        frame = read_price_csv(path)
        info = {"source": "csv", "path": str(path), "sha256": file_sha256(path)}
    elif cfg.source == "yfinance":
        frame = download_prices(cfg.ticker, start=cfg.start)
        info = {"source": "yfinance", "ticker": cfg.ticker, "downloaded_at": pd.Timestamp.now().isoformat()}
        if snapshot_path is not None:
            frame.to_csv(snapshot_path)
            info["snapshot"] = str(snapshot_path)
    else:
        frame = make_synthetic_prices(cfg.start, cfg.synthetic_days, cfg.synthetic_seed)
        info = {"source": "synthetic", "seed": cfg.synthetic_seed, "days": cfg.synthetic_days}
    frame = validate_prices(frame).loc[cfg.start : cfg.end]
    if len(frame) < 100:
        raise ValueError(f"Only {len(frame)} price rows between {cfg.start} and {cfg.end}")
    info.update(first_date=str(frame.index[0].date()), last_date=str(frame.index[-1].date()), rows=len(frame))
    return frame, info


# -----------------------------------------------------------------------------
# Data: returns, features and splits
# -----------------------------------------------------------------------------


def raw_return_features(returns: np.ndarray) -> np.ndarray:
    """Inputs known at day t's close: the return r_t and its size |r_t|.

    |r_t| matters because volatility depends on the size of moves, not their
    sign, and a tanh network fed only r_t would treat up and down days as
    mirror images.
    """
    returns = np.asarray(returns, dtype=float)
    return np.stack([returns, np.abs(returns)], axis=-1)


@dataclass(frozen=True)
class ReturnData:
    """Aligned arrays where row t is a forecast made at day t's close for day t+1."""

    dates: pd.DatetimeIndex  # forecast origin t
    target_dates: pd.DatetimeIndex  # day t+1 (NaT on the last row)
    returns: np.ndarray  # r_t, log return from day t-1 to day t
    target: np.ndarray  # r_{t+1} (NaN on the last row, which is the live "future" forecast)
    close: np.ndarray  # adjusted close on day t
    features: np.ndarray  # (T, 2) robust-scaled inputs
    split: np.ndarray  # warmup | train | val | test | future
    feature_center: np.ndarray
    feature_scale: np.ndarray
    target_scale: float  # robust scale of training returns; models learn targets in these units

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    def mask(self, name: str) -> np.ndarray:
        return self.split == name

    def span(self, name: str) -> tuple[int, int]:
        """First index and one-past-last index of a contiguous split."""
        idx = np.flatnonzero(self.mask(name))
        if idx.size == 0:
            raise ValueError(f"Split {name!r} is empty")
        return int(idx[0]), int(idx[-1]) + 1

    def scale_features(self, returns: np.ndarray) -> np.ndarray:
        return (raw_return_features(returns) - self.feature_center) / self.feature_scale


def build_return_data(prices: pd.DataFrame, cfg: DataConfig) -> ReturnData:
    close = prices["Close"].astype(float)
    log_returns = np.log(close).diff().iloc[1:]
    dates = pd.DatetimeIndex(log_returns.index)
    returns = log_returns.to_numpy()
    target = np.append(returns[1:], np.nan)
    target_dates = pd.DatetimeIndex(list(dates[1:]) + [pd.NaT])

    split = np.full(len(dates), "warmup", dtype=object)
    train_start, train_end, val_end = (pd.Timestamp(d) for d in (cfg.train_start, cfg.train_end, cfg.val_end))
    tgt = np.asarray(target_dates)
    split[(tgt >= np.datetime64(train_start)) & (tgt <= np.datetime64(train_end))] = "train"
    split[(tgt > np.datetime64(train_end)) & (tgt <= np.datetime64(val_end))] = "val"
    split[tgt > np.datetime64(val_end)] = "test"
    split[-1] = "future"
    for name in EVAL_SPLITS:
        if not np.any(split == name):
            raise ValueError(f"The {name} split is empty; check the dates in the data section of the config")

    raw = raw_return_features(returns)
    train = split == "train"
    center = np.median(raw[train], axis=0)
    scale = robust_scale(raw[train], axis=0)
    target_scale = float(robust_scale(target[train], axis=None))
    return ReturnData(
        dates=dates,
        target_dates=target_dates,
        returns=returns,
        target=target,
        close=close.loc[dates].to_numpy(),
        features=(raw - center) / scale,
        split=split,
        feature_center=center,
        feature_scale=scale,
        target_scale=target_scale,
    )


# -----------------------------------------------------------------------------
# Fat-tail diagnostics
# -----------------------------------------------------------------------------


def hill_tail_index(values: np.ndarray, k_fraction: float = 0.05, min_k: int = 10) -> float:
    """Hill estimate of the tail index from the largest ``k`` positive values.

    Smaller numbers mean fatter tails: a Student-t with nu degrees of freedom
    has tail index nu; a Levy alpha-stable law with alpha < 2 has tail index alpha.
    """
    values = np.sort(np.asarray(values, dtype=float)[np.asarray(values) > 0])[::-1]
    k = max(min_k, int(k_fraction * values.size))
    if values.size <= k:
        return float("nan")
    xi = np.mean(np.log(values[:k] / values[k]))
    return float(1.0 / xi) if xi > 0 else float("inf")


def max_to_sum_ratio(values: np.ndarray, p: float) -> np.ndarray:
    """Running max(|x|^p) / sum(|x|^p). It drifts to 0 only if E|x|^p is finite."""
    powered = np.abs(np.asarray(values, dtype=float)) ** p
    return np.maximum.accumulate(powered) / np.cumsum(powered)


def summarize_returns(data: ReturnData) -> pd.DataFrame:
    rows = []
    for name in EVAL_SPLITS:
        mask = data.mask(name)
        r = data.target[mask]
        fourth = r**4
        rows.append(
            {
                "split": name,
                "first_target_date": str(data.target_dates[mask][0].date()),
                "last_target_date": str(data.target_dates[mask][-1].date()),
                "days": int(mask.sum()),
                "mean_pct": PERCENT * r.mean(),
                "std_pct": PERCENT * r.std(ddof=1),
                "robust_std_pct": PERCENT * float(robust_scale(r, axis=None)),
                "skew": float(stats.skew(r)),
                "excess_kurtosis": float(stats.kurtosis(r)),
                "min_pct": PERCENT * r.min(),
                "max_pct": PERCENT * r.max(),
                "hill_left_tail": hill_tail_index(-r),
                "hill_right_tail": hill_tail_index(r),
                "largest_day_share_of_4th_moment": float(fourth.max() / fourth.sum()),
                "largest_10_days_share_of_variance": float(np.sort(r**2)[-10:].sum() / np.sum(r**2)),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Heavy-tailed (Levy alpha-stable) weights
# -----------------------------------------------------------------------------


def sample_symmetric_alpha_stable(shape: int | tuple[int, ...], alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Symmetric alpha-stable samples with unit scale, E[exp(ikX)] = exp(-|k|^alpha).

    Uses the Chambers-Mallows-Stuck (1976) method. ``alpha = 2`` gives a Gaussian
    with variance 2 and ``alpha = 1`` gives a standard Cauchy. Because the
    uniforms are always drawn in the same order, the same ``rng`` state gives
    coupled samples across different ``alpha`` (useful for fair comparisons).
    """
    if not 0.0 < alpha <= 2.0:
        raise ValueError(f"alpha must lie in (0, 2], got {alpha}")
    v = rng.uniform(-math.pi / 2.0, math.pi / 2.0, size=shape)
    w = rng.exponential(1.0, size=shape)
    return np.sin(alpha * v) / np.cos(v) ** (1.0 / alpha) * (np.cos((1.0 - alpha) * v) / w) ** ((1.0 - alpha) / alpha)


def alpha_stable_matrix(n_rows: int, n_cols: int, alpha: float, gain: float, rng: np.random.Generator) -> np.ndarray:
    """Random weights W_ij = gain * Z_ij / n_cols**(1/alpha), with Z_ij symmetric alpha-stable.

    The n**(-1/alpha) factor keeps each unit's summed input of order one as the
    network grows (the generalized central limit theorem), as in Xie et al. (2025).
    """
    return gain * sample_symmetric_alpha_stable((n_rows, n_cols), alpha, rng) / n_cols ** (1.0 / alpha)


def critical_gain(n: int, alpha: float, rng: np.random.Generator, n_trials: int = 2000) -> float:
    """Finite-size gain g* where a linearized random network turns from stable to chaotic.

    Implements the annealed estimate g* = exp(-E[Xi]), Xi = (1/alpha) ln(mean_j |z_j|^alpha),
    z_j ~ L_alpha(1), from Xie, Mihalas and Kusmierz (2025). For alpha = 2 and
    large n this tends to 1/sqrt(2); for alpha < 2 it shrinks slowly as n grows.
    """
    z = sample_symmetric_alpha_stable((n_trials, n), alpha, rng)
    xi = np.log(np.mean(np.abs(z) ** alpha, axis=1)) / alpha
    return float(np.exp(-xi.mean()))


# -----------------------------------------------------------------------------
# Recurrent dynamics: states, Lyapunov exponent, dimensionality
# -----------------------------------------------------------------------------


def run_tanh_network(
    weight: np.ndarray,
    input_weight: np.ndarray,
    bias: np.ndarray,
    inputs: np.ndarray,
    leak: float = 1.0,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run h_t = (1 - a) h_{t-1} + a tanh(W h_{t-1} + U x_t + b) over a sequence.

    Returns the states and the tanh derivatives (needed for Lyapunov exponents).
    """
    steps, size = inputs.shape[0], weight.shape[0]
    drive = inputs @ input_weight.T + bias
    states = np.empty((steps, size))
    derivs = np.empty((steps, size))
    h = np.zeros(size) if initial_state is None else np.array(initial_state, dtype=float)
    for t in range(steps):
        u = np.tanh(weight @ h + drive[t])
        derivs[t] = 1.0 - u * u
        h = (1.0 - leak) * h + leak * u
        states[t] = h
    return states, derivs


def max_lyapunov_exponent(
    weight: np.ndarray,
    derivs: np.ndarray,
    leak: float,
    start: int,
    stop: int,
    rng: np.random.Generator,
    burn_in: int = 100,
) -> float:
    """Largest Lyapunov exponent along a driven trajectory (Benettin's method).

    Negative: small perturbations die out, so the state is a stable "echo" of
    the input history. Positive: perturbations grow (chaos). Near zero: the edge
    of chaos. The Jacobian of one step is (1 - a) I + a diag(tanh') W.
    """
    if stop - start <= burn_in:
        raise ValueError("Trajectory too short for the requested burn-in")
    v = rng.standard_normal(weight.shape[0])
    v /= np.linalg.norm(v)
    total = 0.0
    for i, t in enumerate(range(start, stop)):
        v = (1.0 - leak) * v + leak * derivs[t] * (weight @ v)
        norm = float(np.linalg.norm(v))
        if norm == 0.0 or not math.isfinite(norm):
            return float("-inf") if norm == 0.0 else float("nan")
        v /= norm
        if i >= burn_in:
            total += math.log(norm)
    return total / (stop - start - burn_in)


def participation_ratio(states: np.ndarray) -> float:
    """(sum of covariance eigenvalues)^2 / sum of squares: how many directions the activity uses."""
    eig = np.clip(np.linalg.eigvalsh(np.cov(states, rowvar=False)), 0.0, None)
    denom = float(np.sum(eig**2))
    return float(np.sum(eig) ** 2 / denom) if denom > 0 else 0.0


# -----------------------------------------------------------------------------
# Predictive distributions
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecast:
    """Predictive distribution of next-day log returns (raw units), one entry per row."""

    family: str
    loc: np.ndarray
    scale: np.ndarray
    df: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check(self.family in FAMILIES, f"Unknown family {self.family!r}")
        _check(self.loc.shape == self.scale.shape, "loc and scale must have the same shape")
        finite = np.isfinite(self.scale)
        _check(bool(np.all(self.scale[finite] > 0)), "scales must be positive")
        if self.family == "student_t":
            _check(self.df is not None and self.df.shape == self.loc.shape, "student_t needs df per row")

    def _dist(self) -> Any:
        if self.family == "student_t":
            return stats.t(df=self.df, loc=self.loc, scale=self.scale)
        return stats.norm(loc=self.loc, scale=self.scale)

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        return self._dist().logpdf(y)

    def cdf(self, y: np.ndarray | float) -> np.ndarray:
        return self._dist().cdf(y)

    def ppf(self, q: float) -> np.ndarray:
        return self._dist().ppf(q)

    def subset(self, mask: np.ndarray) -> Forecast:
        return Forecast(self.family, self.loc[mask], self.scale[mask], None if self.df is None else self.df[mask])

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        if self.family == "student_t":
            return self.loc + self.scale * rng.standard_t(self.df)
        return self.loc + self.scale * rng.standard_normal(self.loc.shape)


def torch_nll(
    y: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor, df: torch.Tensor | None, family: str
) -> torch.Tensor:
    """Element-wise negative log-likelihood of a Student-t or Gaussian forecast."""
    if family == "student_t":
        return -torch.distributions.StudentT(df, loc, scale).log_prob(y)
    return -torch.distributions.Normal(loc, scale).log_prob(y)


def mean_nll_percent(forecast: Forecast, y: np.ndarray) -> float:
    """Average negative log-likelihood with returns measured in percent (lower is better)."""
    return float(np.mean(-forecast.logpdf(y)) + math.log(PERCENT))


# -----------------------------------------------------------------------------
# Heavy-tailed echo state network (fixed reservoir + trained readout)
# -----------------------------------------------------------------------------


class HeavyTailedReservoir:
    """Fixed random recurrent network with alpha-stable recurrent weights.

    Only the recurrent matrix is heavy-tailed. Input weights and biases are
    Gaussian for every alpha, so alpha is the single thing that changes.
    """

    def __init__(
        self,
        n_inputs: int,
        size: int,
        alpha: float,
        gain: float,
        input_scale: float,
        bias_scale: float,
        leak: float,
        rng: np.random.Generator,
    ) -> None:
        self.alpha, self.gain, self.leak = float(alpha), float(gain), float(leak)
        self.weight = alpha_stable_matrix(size, size, alpha, gain, rng)
        self.input_weight = rng.normal(0.0, input_scale / math.sqrt(n_inputs), size=(size, n_inputs))
        self.bias = rng.normal(0.0, bias_scale, size=size)

    @property
    def size(self) -> int:
        return int(self.weight.shape[0])

    def run(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return run_tanh_network(self.weight, self.input_weight, self.bias, inputs, self.leak)

    def step(self, states: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """One batched update: states (P, N), inputs (P, d)."""
        u = np.tanh(states @ self.weight.T + inputs @ self.input_weight.T + self.bias)
        return (1.0 - self.leak) * states + self.leak * u


@dataclass(frozen=True)
class LinearDistributionReadout:
    """loc = w.f + b and log-scale = v.f + c on standardized features; one global df."""

    family: str
    feature_mean: np.ndarray
    feature_std: np.ndarray
    w_loc: np.ndarray
    b_loc: float
    w_log_scale: np.ndarray
    b_log_scale: float
    df: float | None

    def predict(self, features: np.ndarray, target_scale: float) -> Forecast:
        z = (features - self.feature_mean) / self.feature_std
        loc = (z @ self.w_loc + self.b_loc) * target_scale
        log_scale = np.clip(z @ self.w_log_scale + self.b_log_scale, *LOG_SCALE_BOUNDS)
        scale = np.exp(log_scale) * target_scale
        df = None if self.df is None else np.full(loc.shape, self.df)
        return Forecast(self.family, loc, scale, df)


def fit_linear_readout(
    features: np.ndarray, y_scaled: np.ndarray, family: str, ridge: float, max_iter: int = 300
) -> LinearDistributionReadout:
    """Fit a linear Student-t (or Gaussian) readout by penalized maximum likelihood with L-BFGS."""
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std > 1e-8, std, np.inf)  # constant features are switched off
    z = torch.as_tensor((features - mean) / std, dtype=torch.float64)
    y = torch.as_tensor(y_scaled, dtype=torch.float64)
    p = z.shape[1]
    w_loc = torch.zeros(p, dtype=torch.float64, requires_grad=True)
    w_ls = torch.zeros(p, dtype=torch.float64, requires_grad=True)
    b_loc = torch.tensor(float(np.median(y_scaled)), dtype=torch.float64, requires_grad=True)
    b_ls = torch.tensor(math.log(float(robust_scale(y_scaled, axis=None))), dtype=torch.float64, requires_grad=True)
    params = [w_loc, b_loc, w_ls, b_ls]
    raw_df = None
    if family == "student_t":
        raw_df = torch.tensor(_inverse_softplus(5.0 - MIN_DF), dtype=torch.float64, requires_grad=True)
        params.append(raw_df)
    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loc = z @ w_loc + b_loc
        scale = torch.exp((z @ w_ls + b_ls).clamp(*LOG_SCALE_BOUNDS))
        df = None if raw_df is None else MIN_DF + F.softplus(raw_df)
        loss = torch_nll(y, loc, scale, df, family).mean() + ridge * (w_loc.square().sum() + w_ls.square().sum())
        loss.backward()
        return loss

    optimizer.step(closure)
    if not all(torch.isfinite(t).all() for t in params):
        raise FloatingPointError("Readout optimisation produced non-finite parameters")
    return LinearDistributionReadout(
        family=family,
        feature_mean=mean,
        feature_std=std,
        w_loc=w_loc.detach().numpy().copy(),
        b_loc=b_loc.item(),
        w_log_scale=w_ls.detach().numpy().copy(),
        b_log_scale=b_ls.item(),
        df=None if raw_df is None else float((MIN_DF + F.softplus(raw_df)).item()),
    )


@dataclass
class ReservoirRun:
    reservoir: HeavyTailedReservoir
    readout: LinearDistributionReadout
    forecast: Forecast  # every row of the data
    final_state: np.ndarray
    lyapunov: float
    participation: float


def reservoir_features(states: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    return np.hstack([states, inputs])


def build_reservoir(data: ReturnData, cfg: Config, alpha: float, gain: float, seed_idx: int) -> HeavyTailedReservoir:
    """Same seed -> same underlying random numbers for every alpha and gain (common random numbers)."""
    rc = cfg.reservoir
    return HeavyTailedReservoir(
        data.n_features,
        rc.size,
        alpha,
        gain,
        rc.input_scale,
        rc.bias_scale,
        rc.leak,
        rng=make_rng(cfg.seed, STREAM_RESERVOIR, seed_idx),
    )


def run_reservoir_sweep(data: ReturnData, cfg: Config) -> pd.DataFrame:
    """Scan alpha x gain x ridge x seed; record dynamics and log scores.

    Model selection only ever looks at ``nll_val``. ``nll_test`` is stored so the
    sensitivity of the *test* score to the gain can be shown afterwards, clearly
    labelled as a post-hoc check.
    """
    rc = cfg.reservoir
    train, val, test = data.mask("train"), data.mask("val"), data.mask("test")
    start, stop = data.span("train")
    y_scaled = data.target / data.target_scale
    rows = []
    total = len(rc.alphas) * len(rc.gains) * rc.n_seeds
    done, t0 = 0, time.perf_counter()
    for seed_idx in range(rc.n_seeds):
        for alpha in rc.alphas:
            for gain in rc.gains:
                res = build_reservoir(data, cfg, alpha, gain, seed_idx)
                states, derivs = res.run(data.features)
                lyap = max_lyapunov_exponent(
                    res.weight,
                    derivs,
                    res.leak,
                    start,
                    stop,
                    rng=make_rng(cfg.seed, STREAM_LYAPUNOV, seed_idx),
                    burn_in=rc.lyapunov_burn_in,
                )
                pr = participation_ratio(states[train])
                feats = reservoir_features(states, data.features)
                for ridge in rc.ridge_grid:
                    readout = fit_linear_readout(feats[train], y_scaled[train], "student_t", ridge, rc.lbfgs_max_iter)
                    fc = readout.predict(feats, data.target_scale)
                    rows.append(
                        {
                            "alpha": alpha,
                            "gain": gain,
                            "seed": seed_idx,
                            "ridge": ridge,
                            "lyapunov": lyap,
                            "participation_ratio": pr,
                            "nll_train": mean_nll_percent(fc.subset(train), data.target[train]),
                            "nll_val": mean_nll_percent(fc.subset(val), data.target[val]),
                            "nll_test": mean_nll_percent(fc.subset(test), data.target[test]),
                            "df": readout.df,
                        }
                    )
                done += 1
                if done % max(1, total // 10) == 0 or done == total:
                    LOGGER.info("  reservoir sweep %d/%d (%.0fs)", done, total, time.perf_counter() - t0)
    return pd.DataFrame(rows)


def select_reservoir_configs(sweep: pd.DataFrame) -> pd.DataFrame:
    """Per alpha, the (gain, ridge) with the lowest validation NLL averaged over seeds."""
    agg = sweep.groupby(["alpha", "gain", "ridge"], as_index=False)["nll_val"].mean()
    best = agg.loc[agg.groupby("alpha")["nll_val"].idxmin()].reset_index(drop=True)
    return best.rename(columns={"nll_val": "mean_nll_val"})


def gain_curve(sweep: pd.DataFrame, metric: str = "nll_val") -> pd.DataFrame:
    """Seed-mean ``metric`` per (alpha, gain), using the ridge that is best on *validation* at that gain."""
    cols = list(dict.fromkeys(["nll_val", metric]))
    agg = sweep.groupby(["alpha", "gain", "ridge"], as_index=False)[cols].mean()
    best = agg.loc[agg.groupby(["alpha", "gain"])["nll_val"].idxmin()]
    return best[["alpha", "gain", "ridge", metric]].reset_index(drop=True)


def gain_robustness(
    sweep: pd.DataFrame, reference_nll: float, shares: Sequence[float] = (0.8, 0.9, 0.95), metric: str = "nll_val"
) -> pd.DataFrame:
    """How wide is the range of gains that captures most of the achievable improvement?

    For each alpha, a gain counts as "good" if its score achieves at least
    ``share`` of the best improvement over ``reference_nll`` (a model that
    ignores the recent history of returns).
    """
    curve = gain_curve(sweep, metric)
    rows = []
    for share in shares:
        for alpha, grp in curve.groupby("alpha"):
            best = grp[metric].min()
            threshold = reference_nll - share * (reference_nll - best)
            good = grp.loc[grp[metric] <= threshold, "gain"]
            rows.append(
                {
                    "metric": metric,
                    "share": share,
                    "alpha": alpha,
                    "best": best,
                    "improvement_vs_reference": reference_nll - best,
                    "good_gain_min": good.min(),
                    "good_gain_max": good.max(),
                    "good_gain_decades": math.log10(good.max() / good.min()) if len(good) else float("nan"),
                    "n_good_gains": int(len(good)),
                }
            )
    return pd.DataFrame(rows)


def fit_final_reservoirs(data: ReturnData, cfg: Config, selected: pd.DataFrame) -> dict[float, list[ReservoirRun]]:
    rc = cfg.reservoir
    train = data.mask("train")
    start, stop = data.span("train")
    y_scaled = data.target / data.target_scale
    runs: dict[float, list[ReservoirRun]] = {}
    for _, row in selected.iterrows():
        alpha = float(row["alpha"])
        runs[alpha] = []
        for seed_idx in range(rc.n_seeds):
            res = build_reservoir(data, cfg, alpha, float(row["gain"]), seed_idx)
            states, derivs = res.run(data.features)
            feats = reservoir_features(states, data.features)
            readout = fit_linear_readout(
                feats[train], y_scaled[train], "student_t", float(row["ridge"]), rc.lbfgs_max_iter
            )
            lyap = max_lyapunov_exponent(
                res.weight,
                derivs,
                res.leak,
                start,
                stop,
                rng=make_rng(cfg.seed, STREAM_LYAPUNOV, seed_idx),
                burn_in=rc.lyapunov_burn_in,
            )
            runs[alpha].append(
                ReservoirRun(
                    res,
                    readout,
                    readout.predict(feats, data.target_scale),
                    states[-1].copy(),
                    lyap,
                    participation_ratio(states[train]),
                )
            )
    return runs


def simulate_reservoir_paths(
    run: ReservoirRun, data: ReturnData, horizon: int, n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """Monte Carlo paths of future log returns, feeding each simulated day back into the network."""
    states = np.repeat(run.final_state[None, :], n_paths, axis=0)
    inputs = np.repeat(data.features[-1][None, :], n_paths, axis=0)
    paths = np.empty((n_paths, horizon))
    for k in range(horizon):
        fc = run.readout.predict(reservoir_features(states, inputs), data.target_scale)
        paths[:, k] = fc.sample(rng)
        inputs = data.scale_features(paths[:, k])
        states = run.reservoir.step(states, inputs)
    return paths


# -----------------------------------------------------------------------------
# Recurrent networks trained end to end
# -----------------------------------------------------------------------------


class DistributionHead(nn.Module):
    """Maps a hidden state to (loc, scale, df). df is one learned number shared by all days.

    Tail thickness is a slow, hard-to-estimate property (it takes many extreme
    days to pin down), so it is not allowed to change from day to day.
    """

    def __init__(self, in_features: int, family: str, init_df: float = 5.0) -> None:
        super().__init__()
        _check(family in FAMILIES, f"Unknown family {family!r}")
        self.family = family
        self.linear = nn.Linear(in_features, 2)
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)
        self.raw_df = nn.Parameter(torch.tensor(_inverse_softplus(init_df - MIN_DF))) if family == "student_t" else None

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        out = self.linear(hidden)
        loc = out[..., 0]
        scale = torch.exp(out[..., 1].clamp(*LOG_SCALE_BOUNDS))
        df = None if self.raw_df is None else MIN_DF + F.softplus(self.raw_df)
        return loc, scale, df


class RecurrentForecaster(nn.Module):
    def __init__(self, n_inputs: int, hidden_size: int, cell: str, family: str) -> None:
        super().__init__()
        self.cell = cell
        if cell == "rnn":
            self.rnn: nn.Module = nn.RNN(n_inputs, hidden_size, nonlinearity="tanh", batch_first=True)
        elif cell == "lstm":
            self.rnn = nn.LSTM(n_inputs, hidden_size, batch_first=True)
        else:
            raise ValueError(f"Unknown cell {cell!r}")
        self.head = DistributionHead(hidden_size, family)

    def forward(self, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        out, _ = self.rnn(windows)
        return self.head(out[:, -1])

    def set_recurrent_weight(self, weight: np.ndarray) -> None:
        if self.cell != "rnn":
            raise ValueError("Only the tanh RNN supports a custom recurrent matrix here")
        with torch.no_grad():
            self.rnn.weight_hh_l0.copy_(torch.as_tensor(weight, dtype=self.rnn.weight_hh_l0.dtype))

    def numpy_rnn_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rnn = self.rnn
        bias = (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach().double().numpy()
        return rnn.weight_hh_l0.detach().double().numpy(), rnn.weight_ih_l0.detach().double().numpy(), bias


def sliding_windows(features: np.ndarray, window: int) -> np.ndarray:
    """(T - window + 1, window, d) array; entry i ends at row i + window - 1."""
    view = np.lib.stride_tricks.sliding_window_view(features, (window, features.shape[1]))
    return np.ascontiguousarray(view[:, 0])


def recurrent_diagnostics(
    model: RecurrentForecaster, data: ReturnData, rng: np.random.Generator, burn_in: int
) -> dict[str, float]:
    """Edge-of-chaos and tail diagnostics for a tanh RNN, run continuously over the training period."""
    w, w_in, b = model.numpy_rnn_weights()
    _, derivs = run_tanh_network(w, w_in, b, data.features)
    start, stop = data.span("train")
    return {
        "lyapunov": max_lyapunov_exponent(w, derivs, 1.0, start, stop, rng, burn_in),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(w)))),
        "weight_tail_index": hill_tail_index(np.abs(w).ravel()),
    }


@dataclass
class TrainedRun:
    model: RecurrentForecaster
    forecast: Forecast  # every row; NaN where no full window exists
    info: dict[str, Any]


@torch.no_grad()
def _predict_windows(model: RecurrentForecaster, windows: torch.Tensor, batch: int = 2048) -> tuple[np.ndarray, ...]:
    model.eval()
    locs, scales, df = [], [], None
    for i in range(0, len(windows), batch):
        loc, scale, df_t = model(windows[i : i + batch])
        locs.append(loc.double().numpy())
        scales.append(scale.double().numpy())
        df = None if df_t is None else float(df_t)
    return np.concatenate(locs), np.concatenate(scales), df


def train_recurrent_model(variant: RNNVariant, data: ReturnData, cfg: Config, seed_idx: int) -> TrainedRun:
    """Train one RNN/LSTM variant with Adam and early stopping on the validation log score.

    Each sample is the last ``rnn.window`` days of inputs; the target is the next day's return.
    The best-on-validation weights are kept, and forecasts are returned for every row that has
    a full window of history.
    """
    rc = cfg.rnn
    torch.manual_seed(torch_seed(cfg.seed, STREAM_RNN_TORCH, seed_idx))  # same default init for every variant
    model = RecurrentForecaster(data.n_features, rc.hidden_size, variant.cell, variant.head)
    info: dict[str, Any] = {"variant": variant.name, "seed": seed_idx, "gain": float("nan")}
    if variant.init == "alpha_stable":
        assert variant.alpha is not None
        g_star = critical_gain(rc.hidden_size, variant.alpha, make_rng(cfg.seed, STREAM_CRITICAL_GAIN))
        gain = rc.gain_multiplier * g_star
        model.set_recurrent_weight(
            alpha_stable_matrix(
                rc.hidden_size, rc.hidden_size, variant.alpha, gain, make_rng(cfg.seed, STREAM_RNN_INIT, seed_idx)
            )
        )
        info.update(gain=gain, critical_gain=g_star)
    if variant.cell == "rnn":
        diag = recurrent_diagnostics(
            model, data, make_rng(cfg.seed, STREAM_LYAPUNOV, seed_idx), cfg.reservoir.lyapunov_burn_in
        )
        info.update({f"{k}_init": v for k, v in diag.items()})

    window = rc.window
    windows = torch.as_tensor(sliding_windows(data.features, window), dtype=torch.float32)
    rows = np.arange(window - 1, len(data.features))
    y_rows = torch.as_tensor(data.target[rows] / data.target_scale, dtype=torch.float32)
    idx = {name: torch.as_tensor(np.flatnonzero(data.split[rows] == name)) for name in ("train", "val")}
    if len(idx["train"]) == 0 or len(idx["val"]) == 0:
        raise ValueError("Not enough history for the RNN window; reduce rnn.window or move data.start earlier")

    optimizer = torch.optim.Adam(model.parameters(), lr=rc.learning_rate, weight_decay=rc.weight_decay)
    # Every variant sees the same mini-batch order for a given seed (common random numbers).
    shuffler = torch.Generator().manual_seed(torch_seed(cfg.seed, STREAM_RNN_SHUFFLE, seed_idx))
    best_val, best_state, best_epoch, waited = float("inf"), copy.deepcopy(model.state_dict()), -1, 0
    for epoch in range(rc.max_epochs):
        model.train()
        order = idx["train"][torch.randperm(len(idx["train"]), generator=shuffler)]
        for start in range(0, len(order), rc.batch_size):
            batch = order[start : start + rc.batch_size]
            loc, scale, df = model(windows[batch])
            loss = torch_nll(y_rows[batch], loc, scale, df, variant.head).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{variant.name}: non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), rc.grad_clip)
            optimizer.step()
        loc, scale, df = _predict_windows(model, windows[idx["val"]])
        val_nll = float(
            torch_nll(
                y_rows[idx["val"]].double(),
                torch.as_tensor(loc),
                torch.as_tensor(scale),
                None if df is None else torch.tensor(df, dtype=torch.float64),
                variant.head,
            ).mean()
        )
        if val_nll < best_val - 1e-6:
            best_val, best_state, best_epoch, waited = val_nll, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= rc.patience:
                break
    model.load_state_dict(best_state)
    info.update(best_epoch=best_epoch, epochs_run=epoch + 1)
    if variant.cell == "rnn":
        diag = recurrent_diagnostics(
            model, data, make_rng(cfg.seed, STREAM_LYAPUNOV, seed_idx), cfg.reservoir.lyapunov_burn_in
        )
        info.update({f"{k}_trained": v for k, v in diag.items()})

    loc, scale, df = _predict_windows(model, windows)
    full_loc = np.full(len(data.features), np.nan)
    full_scale = np.full(len(data.features), np.nan)
    full_loc[rows] = loc * data.target_scale
    full_scale[rows] = scale * data.target_scale
    family = variant.head
    forecast = Forecast(family, full_loc, full_scale, None if df is None else np.full(len(full_loc), df))
    info["df"] = df
    return TrainedRun(model, forecast, info)


# -----------------------------------------------------------------------------
# Finance baselines
# -----------------------------------------------------------------------------


def static_t_forecast(data: ReturnData) -> tuple[Forecast, dict[str, float]]:
    """Random walk with a fixed Student-t distribution fitted to training returns."""
    df, loc, scale = stats.t.fit(data.target[data.mask("train")])
    n = len(data.target)
    return Forecast("student_t", np.full(n, loc), np.full(n, scale), np.full(n, df)), {
        "df": df,
        "loc": loc,
        "scale": scale,
    }


def ewma_normal_forecast(data: ReturnData, lam: float, init_days: int = 60) -> Forecast:
    """RiskMetrics: sigma^2_{t+1} = lam * sigma^2_t + (1 - lam) r_t^2, zero mean, Gaussian."""
    var = float(np.var(data.returns[:init_days]))
    out = np.empty(len(data.returns))
    for t, r in enumerate(data.returns):
        var = lam * var + (1.0 - lam) * r * r
        out[t] = var
    return Forecast("normal", np.zeros_like(out), np.sqrt(out))


@dataclass(frozen=True)
class GarchTParams:
    """GARCH(1,1) with standardized Student-t shocks, in raw (not percent) return units."""

    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float

    def variance_path(self, returns: np.ndarray) -> np.ndarray:
        """out[t] = Var(r_{t+1} | information at t), using the recursion from the first day."""
        persistence = self.alpha + self.beta
        var = self.omega / (1.0 - persistence) if persistence < 1 else float(np.var(returns))
        out = np.empty(len(returns))
        for t, r in enumerate(returns):
            eps = r - self.mu
            var = self.omega + self.alpha * eps * eps + self.beta * var
            out[t] = var
        return out

    def t_scale(self, variance: np.ndarray) -> np.ndarray:
        """Scale of a standard Student-t whose variance equals ``variance``."""
        return np.sqrt(variance * (self.nu - 2.0) / self.nu)


def fit_garch_t(data: ReturnData) -> GarchTParams:
    """Maximum likelihood GARCH(1,1)-t on the training returns using the ``arch`` package."""
    from arch import arch_model

    series = pd.Series(PERCENT * data.returns, index=data.dates)
    start, stop = data.span("train")
    # Row i forecasts returns[i + 1], so the training *returns* sit at positions start+1 ... stop.
    model = arch_model(series, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(first_obs=start + 1, last_obs=stop + 1, disp="off", show_warning=False)
    p = res.params
    return GarchTParams(
        mu=float(p["mu"]) / PERCENT,
        omega=float(p["omega"]) / PERCENT**2,
        alpha=float(p["alpha[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]),
    )


def garch_t_forecast(data: ReturnData, params: GarchTParams) -> Forecast:
    variance = params.variance_path(data.returns)
    n = len(variance)
    return Forecast("student_t", np.full(n, params.mu), params.t_scale(variance), np.full(n, params.nu))


def simulate_garch_paths(
    params: GarchTParams, next_variance: float, horizon: int, n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    var = np.full(n_paths, next_variance)
    paths = np.empty((n_paths, horizon))
    for k in range(horizon):
        shock = rng.standard_t(params.nu, size=n_paths) * math.sqrt((params.nu - 2.0) / params.nu)
        eps = np.sqrt(var) * shock
        paths[:, k] = params.mu + eps
        var = params.omega + params.alpha * eps * eps + params.beta * var
    return paths


# -----------------------------------------------------------------------------
# Evaluation: scores and statistical tests
# -----------------------------------------------------------------------------


def kupiec_pof_test(violations: np.ndarray, level: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test. Returns (LR statistic, p-value)."""
    v = np.asarray(violations, dtype=bool)
    n, x = v.size, int(v.sum())
    phat = x / n
    ll_null = special.xlogy(n - x, 1.0 - level) + special.xlogy(x, level)
    ll_alt = special.xlogy(n - x, 1.0 - phat) + special.xlogy(x, phat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_test(violations: np.ndarray, level: float) -> tuple[float, float]:
    """Christoffersen (1998) conditional coverage test: right rate *and* no clustering.

    Returns (LR_cc, p-value) where LR_cc = LR_pof + LR_independence ~ chi2(2).
    """
    v = np.asarray(violations, dtype=int)
    prev, curr = v[:-1], v[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    ll_null = special.xlogy(n00 + n10, 1.0 - pi) + special.xlogy(n01 + n11, pi)
    ll_alt = (
        special.xlogy(n00, 1.0 - pi0)
        + special.xlogy(n01, pi0)
        + special.xlogy(n10, 1.0 - pi1)
        + special.xlogy(n11, pi1)
    )
    lr_ind = max(0.0, -2.0 * (ll_null - ll_alt))
    lr_cc = kupiec_pof_test(violations, level)[0] + lr_ind
    return float(lr_cc), float(stats.chi2.sf(lr_cc, 2))


def pinball_loss(y: np.ndarray, quantile: np.ndarray, level: float) -> np.ndarray:
    """Quantile (pinball) loss: a proper score for a forecast of the ``level`` quantile."""
    diff = y - quantile
    return np.maximum(level * diff, (level - 1.0) * diff)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    """Diebold-Mariano (1995) test with a Newey-West variance. Negative stat: model A has lower loss."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = d.size
    if max_lag is None:
        max_lag = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    centered = d - d.mean()
    var = float(np.dot(centered, centered) / n)
    for lag in range(1, max_lag + 1):
        var += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(np.dot(centered[lag:], centered[:-lag]) / n)
    if var <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / math.sqrt(var / n)
    return float(stat), float(2.0 * stats.norm.sf(abs(stat)))


def daily_losses(forecast: Forecast, y: np.ndarray, var_levels: Sequence[float]) -> dict[str, np.ndarray]:
    losses = {
        "nll": -forecast.logpdf(y) + math.log(PERCENT),
        "abs_error": PERCENT * np.abs(y - forecast.loc),
    }
    for q in var_levels:
        losses[f"pinball_{q:g}"] = PERCENT * pinball_loss(y, forecast.ppf(q), q)
    return losses


def evaluate_forecast(forecast: Forecast, y: np.ndarray, cfg: EvalConfig) -> dict[str, float]:
    """All test metrics for one forecast (rows already restricted to the evaluation period)."""
    loc = forecast.loc
    err = y - loc
    nonzero = (np.sign(loc) != 0) & (np.sign(y) != 0)
    metrics: dict[str, float] = {
        "nll": mean_nll_percent(forecast, y),
        "mae_pct": PERCENT * float(np.mean(np.abs(err))),
        "rmse_pct": PERCENT * float(np.sqrt(np.mean(err**2))),
        "price_mape_pct": PERCENT * float(np.mean(np.abs(np.expm1(loc - y)))),
        "hit_rate": float(np.mean(np.sign(loc[nonzero]) == np.sign(y[nonzero]))) if nonzero.any() else float("nan"),
        "up_day_share": float(np.mean(y > 0)),
    }
    lo, hi = forecast.ppf((1 - cfg.interval) / 2), forecast.ppf((1 + cfg.interval) / 2)
    metrics["interval_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
    pit = forecast.cdf(y)
    metrics["pit_ks_stat"] = float(stats.kstest(pit, "uniform").statistic)
    for q in cfg.var_levels:
        var_q = forecast.ppf(q)
        breaches = y < var_q
        metrics[f"var{q:g}_breach_rate"] = float(breaches.mean())
        metrics[f"var{q:g}_kupiec_p"] = kupiec_pof_test(breaches, q)[1]
        metrics[f"var{q:g}_christoffersen_p"] = christoffersen_test(breaches, q)[1]
        metrics[f"var{q:g}_pinball"] = PERCENT * float(np.mean(pinball_loss(y, var_q, q)))
    return metrics


@dataclass
class ModelResult:
    name: str
    group: str  # baseline | reservoir | trained
    forecasts: list[Forecast]
    info: list[dict[str, Any]]


def evaluate_models(
    results: Sequence[ModelResult], data: ReturnData, cfg: EvalConfig, reference: str = "GARCH-t"
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Per-seed metrics, a summary with Diebold-Mariano tests against ``reference``, and daily losses.

    The daily losses of multi-seed models are averaged over seeds before testing,
    so the tests ask whether the method beats the reference on average over seeds.
    """
    test = data.mask("test")
    y = data.target[test]
    per_seed, mean_losses = [], {}
    for res in results:
        seed_losses = []
        for seed, fc in enumerate(res.forecasts):
            row = {"model": res.name, "group": res.group, "seed": seed}
            for split in ("train", "val"):
                mask = data.mask(split)
                row[f"nll_{split}"] = mean_nll_percent(fc.subset(mask), data.target[mask])
            row.update(evaluate_forecast(fc.subset(test), y, cfg))
            per_seed.append(row)
            seed_losses.append(daily_losses(fc.subset(test), y, cfg.var_levels))
        mean_losses[res.name] = {k: np.mean([s[k] for s in seed_losses], axis=0) for k in seed_losses[0]}
    by_seed = pd.DataFrame(per_seed)

    zero_mae = PERCENT * np.abs(y)  # random walk point forecast: tomorrow's return is zero
    metric_cols = [c for c in by_seed.columns if c not in {"model", "group", "seed"}]
    summary_rows = []
    for res in results:
        grp = by_seed[by_seed["model"] == res.name]
        row: dict[str, Any] = {"model": res.name, "group": res.group, "n_seeds": len(grp)}
        for col in metric_cols:
            row[col] = grp[col].mean()
            row[f"{col}_std"] = grp[col].std(ddof=1) if len(grp) > 1 else 0.0
        losses = mean_losses[res.name]
        if reference in mean_losses and res.name != reference:
            ref = mean_losses[reference]
            row["dm_nll_vs_ref_stat"], row["dm_nll_vs_ref_p"] = diebold_mariano(losses["nll"], ref["nll"])
            q = min(cfg.var_levels)
            key = f"pinball_{q:g}"
            row["dm_pinball_vs_ref_stat"], row["dm_pinball_vs_ref_p"] = diebold_mariano(losses[key], ref[key])
        row["dm_mae_vs_zero_stat"], row["dm_mae_vs_zero_p"] = diebold_mariano(losses["abs_error"], zero_mae)
        summary_rows.append(row)
    return by_seed, pd.DataFrame(summary_rows), mean_losses


def default_comparisons(names: Sequence[str]) -> list[tuple[str, str]]:
    """Head-to-head pairs that isolate one design choice at a time."""
    pairs = []
    for prefix in ("HT-ESN a=", "HT-RNN-t a="):
        control = f"{prefix}2.0"
        if control in names:
            pairs += [(n, control) for n in names if n.startswith(prefix) and n != control]
    for a, b in (("RNN-t", "RNN-N"), ("HT-RNN-t a=2.0", "RNN-t"), ("LSTM-t", "RNN-t"), ("GARCH-t", "EWMA-N")):
        if a in names and b in names:
            pairs.append((a, b))
    return pairs


def pairwise_tests(
    mean_losses: Mapping[str, Mapping[str, np.ndarray]], pairs: Sequence[tuple[str, str]], cfg: EvalConfig
) -> pd.DataFrame:
    """Diebold-Mariano tests for model A vs model B (negative mean difference: A is better)."""
    rows = []
    keys = ["nll"] + [f"pinball_{q:g}" for q in cfg.var_levels]
    for a, b in pairs:
        for key in keys:
            diff = mean_losses[a][key] - mean_losses[b][key]
            stat, p = diebold_mariano(mean_losses[a][key], mean_losses[b][key])
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "loss": key,
                    "mean_diff": float(diff.mean()),
                    "dm_stat": stat,
                    "p_value": p,
                }
            )
    return pd.DataFrame(rows)


def summary_markdown(summary: pd.DataFrame, cfg: EvalConfig) -> str:
    """Compact Markdown table of the headline test metrics."""
    q_lo, q_hi = min(cfg.var_levels), max(cfg.var_levels)

    def fmt(row: pd.Series, col: str, digits: int, scale: float = 1.0) -> str:
        value = row.get(col, float("nan"))
        if value is None or not np.isfinite(value):
            return "n/a"
        std = row.get(f"{col}_std", 0.0)
        text = f"{value * scale:.{digits}f}"
        if row["n_seeds"] > 1 and np.isfinite(std):
            text += f" ± {std * scale:.{digits}f}"
        return text

    def pval(row: pd.Series, col: str) -> str:
        value = row.get(col, float("nan"))
        if value is None or not np.isfinite(value):
            return "n/a"
        return "<0.001" if value < 0.001 else f"{value:.3f}"

    header = (
        f"| Model | NLL | MAE % | Hit rate | VaR {q_lo:.0%} breaches % | Kupiec p | VaR {q_hi:.0%} breaches % "
        f"| Kupiec p | Pinball {q_lo:.0%} | DM p (NLL vs GARCH-t) |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {fmt(row, 'nll', 3)} | {fmt(row, 'mae_pct', 3)} | {fmt(row, 'hit_rate', 3)} "
            f"| {fmt(row, f'var{q_lo:g}_breach_rate', 2, 100)} | {pval(row, f'var{q_lo:g}_kupiec_p')} "
            f"| {fmt(row, f'var{q_hi:g}_breach_rate', 2, 100)} | {pval(row, f'var{q_hi:g}_kupiec_p')} "
            f"| {fmt(row, f'var{q_lo:g}_pinball', 4)} | {pval(row, 'dm_nll_vs_ref_p')} |"
        )
    return header + "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# Forward-looking forecasts
# -----------------------------------------------------------------------------


def next_day_table(results: Sequence[ModelResult], data: ReturnData, cfg: EvalConfig) -> pd.DataFrame:
    """Forecast for the first trading day after the data ends (seed forecasts averaged by quantile)."""
    last_close = float(data.close[-1])
    origin = data.dates[-1]
    lo_q, hi_q = (1 - cfg.interval) / 2, (1 + cfg.interval) / 2
    rows = []
    for res in results:
        fcs = [fc.subset(np.array([len(data.target) - 1])) for fc in res.forecasts]
        median = np.mean([fc.ppf(0.5)[0] for fc in fcs])
        lo = np.mean([fc.ppf(lo_q)[0] for fc in fcs])
        hi = np.mean([fc.ppf(hi_q)[0] for fc in fcs])
        row = {
            "model": res.name,
            "origin_date": str(origin.date()),
            "forecast_for": str((origin + pd.offsets.BDay(1)).date()),
            "last_close": last_close,
            "median_price": last_close * math.exp(median),
            f"price_low_{cfg.interval:.0%}": last_close * math.exp(lo),
            f"price_high_{cfg.interval:.0%}": last_close * math.exp(hi),
            "prob_up": float(np.mean([1.0 - fc.cdf(0.0)[0] for fc in fcs])),
        }
        for q in cfg.var_levels:
            row[f"var{q:g}_return_pct"] = PERCENT * float(np.mean([fc.ppf(q)[0] for fc in fcs]))
        rows.append(row)
    return pd.DataFrame(rows)


def fan_quantiles(
    paths: np.ndarray, last_close: float, levels: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95)
) -> pd.DataFrame:
    prices = last_close * np.exp(np.cumsum(paths, axis=1))
    q = np.quantile(prices, levels, axis=0)
    frame = pd.DataFrame(q.T, columns=[f"q{lvl:g}" for lvl in levels])
    frame.insert(0, "trading_day", np.arange(1, paths.shape[1] + 1))
    frame["prob_above_last_close"] = np.mean(prices > last_close, axis=0)
    return frame


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "font.size": 9.5,
            "lines.linewidth": 1.5,
            "figure.dpi": 110,
            "savefig.dpi": 150,
        }
    )
    return plt


def alpha_color(alpha: float, alphas: Sequence[float]) -> str:
    """Fixed colour per alpha (by sorted position), never cycled; extra alphas fall back to grey."""
    order = sorted(set(alphas))
    if alpha not in order or order.index(alpha) >= len(ALPHA_SLOTS):
        return INK_SECONDARY
    return PALETTE[ALPHA_SLOTS[order.index(alpha)]]


def plot_data_overview(data: ReturnData, ticker: str, path: Path) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    shades = {"train": "#efeeea", "val": "#e4e3de", "test": "#d9d8d2"}
    for name, color in shades.items():
        mask = data.mask(name)
        for ax in axes:
            ax.axvspan(data.target_dates[mask][0], data.target_dates[mask][-1], color=color, lw=0, zorder=0)
        axes[0].text(
            data.target_dates[mask][0],
            1.01,
            f" {name}",
            transform=axes[0].get_xaxis_transform(),
            color=INK_SECONDARY,
            fontsize=8.5,
            va="bottom",
        )
    axes[0].semilogy(data.dates, data.close, color=PALETTE[0], lw=1.2)
    axes[0].set_ylabel("Adjusted close (log scale)")
    axes[0].set_title(f"{ticker}: price and daily log returns", pad=16)
    axes[1].plot(data.dates, PERCENT * data.returns, color=PALETTE[0], lw=0.6)
    axes[1].set_ylabel("Daily log return (%)")
    axes[1].set_xlim(data.dates[0], data.dates[-1])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tails(data: ReturnData, t_params: dict[str, float], path: Path) -> None:
    plt = _pyplot()
    r = data.target[data.mask("train")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    z = np.sort(np.abs(r - np.median(r)))[::-1]
    survival = np.arange(1, z.size + 1) / z.size
    grid = np.geomspace(z[z > 0].min(), z.max() * 1.5, 200)
    sd = r.std(ddof=1)
    ax.loglog(PERCENT * z, survival, ".", color=INK, ms=3, label="NVDA training days")
    ax.loglog(PERCENT * grid, 2 * stats.norm.sf(grid / sd), color=PALETTE[0], label="Normal fit")
    ax.loglog(
        PERCENT * grid,
        2 * stats.t.sf(grid / t_params["scale"], t_params["df"]),
        color=PALETTE[1],
        label=f"Student-t fit (df = {t_params['df']:.1f})",
    )
    ax.set_ylim(0.5 / z.size, 1.2)
    ax.set_xlabel("Size of daily move |r| (%), log scale")
    ax.set_ylabel("Share of days with a move this large or larger")
    ax.set_title("Big moves are far more common than a bell curve says")
    ax.legend(loc="lower left")
    ax = axes[1]
    for i, p in enumerate((1, 2, 3, 4)):
        ratio = max_to_sum_ratio(r, p)
        ax.plot(np.arange(1, r.size + 1), ratio, color=PALETTE[i], label=f"p = {p}")
        ax.annotate(
            f"p={p}",
            (r.size, ratio[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=INK_SECONDARY,
            fontsize=8,
            va="center",
        )
    ax.set_xlabel("Number of training days n")
    ax.set_ylabel("max |r|^p / sum |r|^p")
    ax.set_title("Max-to-sum plot: does moment p settle down?")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_gain_sweep(
    sweep: pd.DataFrame, references: Mapping[str, float], critical: Mapping[float, float], path: Path
) -> None:
    plt = _pyplot()
    alphas = sorted(sweep["alpha"].unique())
    best_ridge = sweep.groupby(["alpha", "gain", "ridge"], as_index=False)["nll_val"].mean()
    best_ridge = best_ridge.loc[best_ridge.groupby(["alpha", "gain"])["nll_val"].idxmin(), ["alpha", "gain", "ridge"]]
    best = sweep.merge(best_ridge, on=["alpha", "gain", "ridge"])
    stats_ = (
        best.groupby(["alpha", "gain"])
        .agg(
            lyap=("lyapunov", "mean"),
            lyap_sd=("lyapunov", "std"),
            nll=("nll_val", "mean"),
            nll_sd=("nll_val", "std"),
            pr=("participation_ratio", "mean"),
            pr_sd=("participation_ratio", "std"),
        )
        .reset_index()
        .fillna({"lyap_sd": 0.0, "nll_sd": 0.0, "pr_sd": 0.0})
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        ("lyap", "Largest Lyapunov exponent", "A. Edge of chaos in the driven reservoir"),
        ("nll", "Validation NLL (lower is better)", "B. Forecast quality vs gain"),
        ("pr", "Participation ratio", "C. How many directions the activity uses"),
    ]
    for ax, (key, ylabel, title) in zip(axes, panels, strict=True):
        for alpha in alphas:
            s = stats_[stats_["alpha"] == alpha]
            color = alpha_color(alpha, alphas)
            ax.plot(s["gain"], s[key], "-o", color=color, ms=3.5, label=f"α = {alpha:g}")
            ax.fill_between(s["gain"], s[key] - s[f"{key}_sd"], s[key] + s[f"{key}_sd"], color=color, alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("Recurrent gain g (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].axhline(0.0, color=INK_SECONDARY, lw=0.8)
    for alpha in alphas:
        if alpha in critical:
            axes[0].plot(
                [critical[alpha]],
                [0.0],
                marker="^",
                ms=8,
                clip_on=False,
                ls="none",
                color=alpha_color(alpha, alphas),
                transform=axes[0].get_xaxis_transform(),
            )
    axes[0].text(
        0.02,
        0.96,
        "▲ on the axis: theory g* for an input-free network",
        transform=axes[0].transAxes,
        fontsize=8,
        color=INK_SECONDARY,
        va="top",
    )
    for label, value in references.items():
        axes[1].axhline(value, color=INK_SECONDARY, lw=0.8)
        axes[1].annotate(
            label,
            (0.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(4, -11),
            textcoords="offset points",
            ha="left",
            fontsize=8,
            color=INK_SECONDARY,
        )
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_posthoc_test_curve(
    sweep: pd.DataFrame, references: Mapping[str, float], selected: pd.DataFrame, path: Path
) -> None:
    """Test NLL against gain (ridge picked on validation). A sensitivity check, not a selection tool."""
    plt = _pyplot()
    curve = gain_curve(sweep, "nll_test")
    alphas = sorted(curve["alpha"].unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for alpha in alphas:
        c = curve[curve["alpha"] == alpha]
        color = alpha_color(alpha, alphas)
        ax.plot(c["gain"], c["nll_test"], "-o", color=color, ms=3.5, label=f"α = {alpha:g}")
        chosen = selected.loc[selected["alpha"] == alpha, "gain"]
        if len(chosen):
            y = c.loc[np.isclose(c["gain"], float(chosen.iloc[0])), "nll_test"]
            ax.plot([float(chosen.iloc[0])], y, "o", ms=9, mfc="none", mec=color, mew=1.5)
    for label, value in references.items():
        ax.axhline(value, color=INK_SECONDARY, lw=0.8)
        ax.annotate(
            label,
            (0.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(4, 3),
            textcoords="offset points",
            ha="left",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Recurrent gain g (log scale)")
    ax.set_ylabel("Test NLL (lower is better)")
    ax.set_title("Post-hoc check: test score vs gain (not used to pick models)")
    ax.text(
        0.98,
        0.14,
        "open circles: gains picked on validation",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _quantile_average(forecasts: Sequence[Forecast], q: float) -> np.ndarray:
    return np.mean([fc.ppf(q) for fc in forecasts], axis=0)


def plot_test_forecasts(
    data: ReturnData,
    best: ModelResult,
    garch: ModelResult,
    color: str,
    cfg: EvalConfig,
    path: Path,
    last_days: int = 250,
) -> None:
    plt = _pyplot()
    idx = np.flatnonzero(data.mask("test"))[-last_days:]
    dates = data.target_dates[idx]
    actual_price = data.close[idx] * np.exp(data.target[idx])
    sub = [fc.subset(idx) for fc in best.forecasts]
    lo_q, hi_q = (1 - cfg.interval) / 2, (1 + cfg.interval) / 2
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)
    ax = axes[0]
    ax.fill_between(
        dates,
        data.close[idx] * np.exp(_quantile_average(sub, lo_q)),
        data.close[idx] * np.exp(_quantile_average(sub, hi_q)),
        color=color,
        alpha=0.25,
        lw=0,
        label=f"{best.name}: {cfg.interval:.0%} next-day range",
    )
    ax.plot(
        dates,
        data.close[idx] * np.exp(_quantile_average(sub, 0.5)),
        color=color,
        lw=1.2,
        label=f"{best.name}: median forecast",
    )
    ax.plot(dates, actual_price, color=INK, lw=1.0, label="Actual close")
    ax.set_ylabel("Price (USD)")
    ax.set_title(f"Next-day forecasts over the last {len(idx)} test days", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax = axes[1]
    q = min(cfg.var_levels)
    y = PERCENT * data.target[idx]
    ax.bar(dates, y, width=1.0, color="#bdbcb6", lw=0, label="Actual daily return")
    var_best = PERCENT * _quantile_average(sub, q)
    var_garch = PERCENT * _quantile_average([fc.subset(idx) for fc in garch.forecasts], q)
    ax.plot(dates, var_best, color=color, lw=1.2, label=f"{best.name}: {q:.0%} VaR")
    ax.plot(dates, var_garch, color=GARCH_COLOR, lw=1.2, label=f"GARCH-t: {q:.0%} VaR")
    breach = y < var_best
    ax.plot(dates[breach], y[breach], "v", color=CRITICAL, ms=6, ls="none", label=f"Breach of {best.name} VaR")
    ax.set_ylabel("Daily log return (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_var_backtest(summary: pd.DataFrame, cfg: EvalConfig, path: Path) -> None:
    plt = _pyplot()
    levels = sorted(cfg.var_levels)
    fig, axes = plt.subplots(1, len(levels), figsize=(5.2 * len(levels), 0.42 * len(summary) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    names = summary["model"].tolist()[::-1]
    for ax, q in zip(axes, levels, strict=True):
        col = f"var{q:g}_breach_rate"
        vals = PERCENT * summary.set_index("model").loc[names, col].to_numpy()
        ax.barh(names, vals, color=PALETTE[0], height=0.6)
        ax.axvline(PERCENT * q, color=INK, lw=1.0)
        ax.annotate(
            f"target {q:.0%}",
            (PERCENT * q, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, -10),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
        for yi, v in enumerate(vals):
            ax.annotate(
                f"{v:.2f}%",
                (v, yi),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_SECONDARY,
            )
        ax.set_xlabel("Share of test days below the VaR line (%)")
        ax.set_title(f"{q:.0%} Value-at-Risk breaches")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals.max(), PERCENT * q) * 1.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fan(
    data: ReturnData, fans: Mapping[str, pd.DataFrame], colors: Mapping[str, str], path: Path, history_days: int = 120
) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(fans), figsize=(5.4 * len(fans), 4), sharey=True)
    axes = np.atleast_1d(axes)
    hist_x = np.arange(-history_days + 1, 1)
    hist_y = data.close[-history_days:]
    last = float(data.close[-1])
    for ax, (name, fan) in zip(axes, fans.items(), strict=True):
        x = np.concatenate([[0], fan["trading_day"].to_numpy()])

        def band(col: str, fan: pd.DataFrame = fan) -> np.ndarray:
            return np.concatenate([[last], fan[col].to_numpy()])

        color = colors[name]
        ax.plot(hist_x, hist_y, color=INK, lw=1.0, label="History")
        ax.fill_between(x, band("q0.05"), band("q0.95"), color=color, alpha=0.18, lw=0, label="5-95% of paths")
        ax.fill_between(x, band("q0.25"), band("q0.75"), color=color, alpha=0.35, lw=0, label="25-75% of paths")
        ax.plot(x, band("q0.5"), color=color, lw=1.5, label="Median path")
        ax.axvline(0, color=INK_SECONDARY, lw=0.8)
        ax.set_title(f"{name}: next {len(fan)} trading days")
        ax.set_xlabel(f"Trading days from {data.dates[-1].date()}")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Price (USD)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------------


def _versions() -> dict[str, str]:
    import scipy

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
    }
    for name in ("arch", "yfinance", "matplotlib"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = "not installed"
    return versions


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_pipeline(cfg: Config) -> dict[str, Any]:
    """Run every experiment in ``cfg`` and write tables, figures and logs to ``cfg.output_dir``."""
    t_start = time.perf_counter()
    out = Path(cfg.output_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out / "run.log")
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    LOGGER.info("Output directory: %s", out)

    prices, data_info = load_prices(cfg.data, snapshot_path=out / "prices_snapshot.csv")
    data = build_return_data(prices, cfg.data)
    label = cfg.data.ticker if cfg.data.source != "synthetic" else "Synthetic company"
    LOGGER.info(
        "Data: %s rows from %s to %s (%s)",
        data_info["rows"],
        data_info["first_date"],
        data_info["last_date"],
        data_info["source"],
    )
    for name in EVAL_SPLITS:
        mask = data.mask(name)
        LOGGER.info(
            "  %-5s %5d days, targets %s to %s",
            name,
            mask.sum(),
            data.target_dates[mask][0].date(),
            data.target_dates[mask][-1].date(),
        )

    summary_returns = summarize_returns(data)
    summary_returns.to_csv(out / "data_summary.csv", index=False)
    plot_data_overview(data, label, fig_dir / "fig1_data_overview.png")

    # Baselines ----------------------------------------------------------------
    LOGGER.info("Fitting baselines (random walk + static t, EWMA, GARCH(1,1)-t)")
    static_fc, t_params = static_t_forecast(data)
    plot_tails(data, t_params, fig_dir / "fig2_fat_tails.png")
    garch_params = fit_garch_t(data)
    LOGGER.info("  GARCH-t: %s", {k: round(v, 6) for k, v in dataclasses.asdict(garch_params).items()})
    baselines = [
        ModelResult("RW-t (static)", "baseline", [static_fc], [t_params]),
        ModelResult("EWMA-N", "baseline", [ewma_normal_forecast(data, cfg.evaluation.ewma_lambda)], [{}]),
        ModelResult("GARCH-t", "baseline", [garch_t_forecast(data, garch_params)], [dataclasses.asdict(garch_params)]),
    ]

    # Heavy-tailed echo state networks -----------------------------------------
    LOGGER.info(
        "Reservoir sweep: alphas=%s gains=%s ridge=%s seeds=%d size=%d",
        cfg.reservoir.alphas,
        cfg.reservoir.gains,
        cfg.reservoir.ridge_grid,
        cfg.reservoir.n_seeds,
        cfg.reservoir.size,
    )
    sweep = run_reservoir_sweep(data, cfg)
    sweep.to_csv(out / "reservoir_sweep.csv", index=False)
    selected = select_reservoir_configs(sweep)
    val = data.mask("val")
    references = {
        name: mean_nll_percent(r.forecasts[0].subset(val), data.target[val])
        for name, r in (("GARCH-t", baselines[2]), ("RW-t (static)", baselines[0]))
    }
    test = data.mask("test")
    test_references = {
        name: mean_nll_percent(r.forecasts[0].subset(test), data.target[test])
        for name, r in (("GARCH-t", baselines[2]), ("RW-t (static)", baselines[0]))
    }
    robustness = pd.concat(
        [
            gain_robustness(sweep, references["RW-t (static)"], metric="nll_val"),
            gain_robustness(sweep, test_references["RW-t (static)"], metric="nll_test"),  # post-hoc only
        ]
    )
    robustness.to_csv(out / "reservoir_robustness.csv", index=False)
    gstar_rng = make_rng(cfg.seed, STREAM_CRITICAL_GAIN)
    critical = {a: critical_gain(cfg.reservoir.size, a, gstar_rng) for a in cfg.reservoir.alphas}
    main_robust = robustness[(robustness["metric"] == "nll_val") & (robustness["share"] == 0.9)]
    selected = selected.merge(
        main_robust[["alpha", "good_gain_min", "good_gain_max", "good_gain_decades", "n_good_gains"]], on="alpha"
    )
    selected["theory_critical_gain"] = selected["alpha"].map(critical)
    plot_gain_sweep(sweep, references, critical, fig_dir / "fig3_gain_sweep.png")

    runs = fit_final_reservoirs(data, cfg, selected)
    reservoir_results = []
    for alpha, alpha_runs in runs.items():
        info = [
            {
                "alpha": alpha,
                "gain": r.reservoir.gain,
                "ridge": float(selected.loc[selected.alpha == alpha, "ridge"].iloc[0]),
                "lyapunov": r.lyapunov,
                "participation_ratio": r.participation,
                "df": r.readout.df,
            }
            for r in alpha_runs
        ]
        reservoir_results.append(
            ModelResult(f"HT-ESN a={alpha:.1f}", "reservoir", [r.forecast for r in alpha_runs], info)
        )
    for res in reservoir_results:
        sel = selected[selected.alpha == res.info[0]["alpha"]].iloc[0]
        LOGGER.info(
            "  %s: gain=%.3g ridge=%.0e val NLL=%.4f lyapunov=%.3f",
            res.name,
            sel["gain"],
            sel["ridge"],
            sel["mean_nll_val"],
            np.mean([i["lyapunov"] for i in res.info]),
        )
    selected.to_csv(out / "reservoir_selected.csv", index=False)
    plot_posthoc_test_curve(sweep, test_references, selected, fig_dir / "fig6_posthoc_test_vs_gain.png")
    pd.DataFrame([dict(i, seed=k) for r in reservoir_results for k, i in enumerate(r.info)]).to_csv(
        out / "reservoir_final_info.csv", index=False
    )

    # Trained recurrent networks -----------------------------------------------
    trained_results = []
    for variant in cfg.rnn.variants:
        t0 = time.perf_counter()
        trained = [train_recurrent_model(variant, data, cfg, s) for s in range(cfg.rnn.n_seeds)]
        trained_results.append(
            ModelResult(variant.name, "trained", [t.forecast for t in trained], [t.info for t in trained])
        )
        LOGGER.info("  trained %s (%d seeds, %.0fs)", variant.name, cfg.rnn.n_seeds, time.perf_counter() - t0)
    pd.DataFrame([i for r in trained_results for i in r.info]).to_csv(out / "trained_rnn_info.csv", index=False)

    # Evaluation ----------------------------------------------------------------
    all_results = baselines + reservoir_results + trained_results
    by_seed, summary, mean_losses = evaluate_models(all_results, data, cfg.evaluation)
    by_seed.to_csv(out / "test_metrics_by_seed.csv", index=False)
    pairwise = pairwise_tests(mean_losses, default_comparisons([r.name for r in all_results]), cfg.evaluation)
    pairwise.to_csv(out / "pairwise_tests.csv", index=False)
    summary.to_csv(out / "test_metrics_summary.csv", index=False)
    (out / "test_metrics_summary.md").write_text(summary_markdown(summary, cfg.evaluation), encoding="utf-8")
    plot_var_backtest(summary, cfg.evaluation, fig_dir / "fig4_var_backtest.png")

    best_alpha = min(runs, key=lambda a: float(selected.loc[selected.alpha == a, "mean_nll_val"].iloc[0]))
    best_res = next(r for r in reservoir_results if r.info[0]["alpha"] == best_alpha)
    best_color = alpha_color(best_alpha, cfg.reservoir.alphas)
    plot_test_forecasts(data, best_res, baselines[2], best_color, cfg.evaluation, fig_dir / "fig5_test_forecasts.png")

    # Forward-looking forecasts ------------------------------------------------
    next_day = next_day_table(all_results, data, cfg.evaluation)
    next_day.to_csv(out / "forecast_next_day.csv", index=False)
    sim_rng = make_rng(cfg.seed, STREAM_SIMULATION)
    per_seed_paths = max(1, cfg.forecast.n_paths // len(runs[best_alpha]))
    esn_paths = np.vstack(
        [simulate_reservoir_paths(r, data, cfg.forecast.horizon, per_seed_paths, sim_rng) for r in runs[best_alpha]]
    )
    garch_var = garch_params.variance_path(data.returns)[-1]
    garch_paths = simulate_garch_paths(garch_params, garch_var, cfg.forecast.horizon, cfg.forecast.n_paths, sim_rng)
    fans = {
        best_res.name: fan_quantiles(esn_paths, data.close[-1]),
        "GARCH-t": fan_quantiles(garch_paths, data.close[-1]),
    }
    pd.concat([f.assign(model=n) for n, f in fans.items()]).to_csv(out / "forecast_fan.csv", index=False)
    plot_fan(data, fans, {best_res.name: best_color, "GARCH-t": GARCH_COLOR}, fig_dir / "fig7_forecast_fan.png")

    # Predictions (test period, every seed) for anyone who wants to re-score.
    frames = []
    for res in all_results:
        for seed, fc in enumerate(res.forecasts):
            sub = fc.subset(test)
            frames.append(
                pd.DataFrame(
                    {
                        "model": res.name,
                        "seed": seed,
                        "origin_date": data.dates[test],
                        "target_date": data.target_dates[test],
                        "actual_return": data.target[test],
                        "loc": sub.loc,
                        "scale": sub.scale,
                        "df": np.nan if sub.df is None else sub.df,
                        "family": sub.family,
                    }
                )
            )
    pd.concat(frames).to_csv(out / "test_predictions.csv.gz", index=False, float_format="%.8g")

    elapsed = time.perf_counter() - t_start
    run_info = {
        "config": _to_jsonable(cfg),
        "data": data_info,
        "versions": _versions(),
        "runtime_seconds": round(elapsed, 1),
        "target_scale": data.target_scale,
        "garch_t": dataclasses.asdict(garch_params),
        "static_t": t_params,
        "best_reservoir_alpha_by_validation": best_alpha,
    }
    (out / "run_info.json").write_text(json.dumps(_to_jsonable(run_info), indent=2), encoding="utf-8")
    LOGGER.info("Test summary:\n%s", summary_markdown(summary, cfg.evaluation))
    LOGGER.info("Done in %.1f minutes", elapsed / 60)
    return {
        "pairwise": pairwise,
        "data": data,
        "summary": summary,
        "by_seed": by_seed,
        "sweep": sweep,
        "selected": selected,
        "next_day": next_day,
        "fans": fans,
    }


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run all experiments")
    run.add_argument("--config", default="config.yaml", help="YAML file with all settings")
    run.add_argument("--source", choices=["csv", "yfinance", "synthetic"], help="override data.source")
    run.add_argument("--output-dir", help="override output_dir")
    run.add_argument("--quick", action="store_true", help="tiny smoke-test version of the config")
    dl = sub.add_parser("download", help="download daily prices from Yahoo Finance to a CSV file")
    dl.add_argument("--ticker", default="NVDA")
    dl.add_argument("--start", default="1999-01-01")
    dl.add_argument("--out", default="data/NVDA_daily.csv")
    args = parser.parse_args(argv)

    if args.command == "download":
        configure_logging()
        try:
            frame = validate_prices(download_prices(args.ticker, start=args.start))
        except DataError as exc:
            LOGGER.error("%s", exc)
            return 1
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, float_format="%.10g")
        LOGGER.info(
            "Saved %d rows (%s to %s) to %s", len(frame), frame.index[0].date(), frame.index[-1].date(), args.out
        )
        return 0

    cfg = load_config(args.config)
    if args.source:
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, source=args.source))
    if args.output_dir:
        cfg = dataclasses.replace(cfg, output_dir=args.output_dir)
    if args.quick:
        cfg = quick_config(cfg)
    try:
        run_pipeline(cfg)
    except (DataError, FileNotFoundError) as exc:  # data access problems get a short, readable message
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
