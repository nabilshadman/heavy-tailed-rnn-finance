"""Unit and smoke tests for heavy_rnn_finance.py. Run with:  pytest -q"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import heavy_rnn_finance as h  # noqa: E402

SYNTHETIC = h.DataConfig(
    source="synthetic",
    start="2010-01-01",
    train_start="2011-01-01",
    train_end="2014-12-31",
    val_end="2015-12-31",
    synthetic_days=1800,
    synthetic_seed=5,
)


@pytest.fixture(scope="module")
def synthetic_data() -> h.ReturnData:
    prices, _ = h.load_prices(SYNTHETIC)
    return h.build_return_data(prices, SYNTHETIC)


# --- Heavy-tailed weights -----------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_alpha_stable_characteristic_function(alpha: float) -> None:
    """E[cos(kX)] must equal exp(-|k|^alpha) for a unit-scale symmetric alpha-stable law."""
    x = h.sample_symmetric_alpha_stable(400_000, alpha, h.make_rng(1))
    for k in (0.5, 1.0, 2.0):
        assert abs(np.mean(np.cos(k * x)) - math.exp(-(k**alpha))) < 6e-3


def test_alpha_two_is_gaussian_with_variance_two() -> None:
    x = h.sample_symmetric_alpha_stable(200_000, 2.0, h.make_rng(2))
    assert abs(x.var() - 2.0) < 0.03
    assert stats.kstest(x / math.sqrt(2.0), "norm").pvalue > 0.01


def test_alpha_one_is_cauchy() -> None:
    x = h.sample_symmetric_alpha_stable(100_000, 1.0, h.make_rng(3))
    assert stats.kstest(x, "cauchy").pvalue > 0.01


def test_alpha_stable_rejects_bad_alpha() -> None:
    with pytest.raises(ValueError):
        h.sample_symmetric_alpha_stable(10, 2.5, h.make_rng(0))


def test_alpha_stable_matrix_scaling() -> None:
    """Typical weight size is gain * median|Z| / n**(1/alpha)."""
    for alpha in (1.0, 2.0):
        w = h.alpha_stable_matrix(400, 400, alpha, gain=0.7, rng=h.make_rng(4))
        z = h.sample_symmetric_alpha_stable((400, 400), alpha, h.make_rng(4))
        np.testing.assert_allclose(w, 0.7 * z / 400 ** (1 / alpha))


def test_critical_gain_gaussian_limit() -> None:
    """For alpha = 2 the finite-size estimate approaches the classic 1/sqrt(2)."""
    assert abs(h.critical_gain(4000, 2.0, h.make_rng(5), n_trials=200) - 1 / math.sqrt(2)) < 0.01


def test_critical_gain_shrinks_with_heavier_tails() -> None:
    g = {a: h.critical_gain(300, a, h.make_rng(6), n_trials=500) for a in (1.0, 1.5, 2.0)}
    assert g[1.0] < g[1.5] < g[2.0]


# --- Distributions and losses -------------------------------------------------


def test_torch_nll_matches_scipy() -> None:
    y = np.array([-0.05, 0.0, 0.01, 0.2])
    loc, scale, df = 0.001, 0.02, 3.5
    f64 = {"dtype": torch.float64}
    yt, lt, st = torch.tensor(y, **f64), torch.tensor(loc, **f64), torch.tensor(scale, **f64)
    t = h.torch_nll(yt, lt, st, torch.tensor(df, **f64), "student_t")
    np.testing.assert_allclose(t.numpy(), -stats.t.logpdf(y, df, loc, scale), rtol=1e-10)
    n = h.torch_nll(yt, lt, st, None, "normal")
    np.testing.assert_allclose(n.numpy(), -stats.norm.logpdf(y, loc, scale), rtol=1e-10)


def test_forecast_methods_and_percent_nll() -> None:
    loc, scale = np.array([0.0, 0.01]), np.array([0.02, 0.03])
    fc = h.Forecast("student_t", loc, scale, np.array([4.0, 4.0]))
    np.testing.assert_allclose(fc.ppf(0.01), stats.t.ppf(0.01, 4.0, loc, scale))
    y = np.array([0.01, -0.02])
    expected = np.mean(-stats.t.logpdf(y, 4.0, loc, scale)) + math.log(100)
    assert math.isclose(h.mean_nll_percent(fc, y), expected)
    with pytest.raises(ValueError):
        h.Forecast("student_t", loc, scale, None)


# --- Data handling ------------------------------------------------------------


def test_returns_targets_and_splits_are_aligned(synthetic_data: h.ReturnData) -> None:
    d = synthetic_data
    np.testing.assert_allclose(d.target[:-1], d.returns[1:])
    assert np.isnan(d.target[-1]) and d.split[-1] == "future"
    assert (d.target_dates[:-1] == d.dates[1:]).all()
    # Splits are decided by the date being forecast.
    assert d.target_dates[d.mask("train")].min() >= pd.Timestamp(SYNTHETIC.train_start)
    assert d.target_dates[d.mask("train")].max() <= pd.Timestamp(SYNTHETIC.train_end)
    assert d.target_dates[d.mask("test")].min() > pd.Timestamp(SYNTHETIC.val_end)
    # Row t's features only depend on the return of day t.
    np.testing.assert_allclose(d.features, d.scale_features(d.returns))


def test_scaling_uses_training_data_only() -> None:
    prices, _ = h.load_prices(SYNTHETIC)
    shocked = prices.copy()
    test_dates = shocked.index > pd.Timestamp(SYNTHETIC.val_end) + pd.Timedelta(days=5)
    shocked.loc[test_dates, "Close"] *= np.exp(np.linspace(0, 3, test_dates.sum()))
    a, b = h.build_return_data(prices, SYNTHETIC), h.build_return_data(shocked, SYNTHETIC)
    np.testing.assert_allclose(a.feature_center, b.feature_center)
    np.testing.assert_allclose(a.feature_scale, b.feature_scale)
    assert a.target_scale == b.target_scale


def test_validate_prices_rejects_bad_rows() -> None:
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    with pytest.raises(ValueError):
        h.validate_prices(pd.DataFrame({"Close": [1.0, -1.0]}, index=idx))
    with pytest.raises(ValueError):
        h.validate_prices(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx[[0, 0]]))


def test_read_price_csv_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    pd.DataFrame({"date": ["2020-01-02", "2020-01-03"], "close": [10.0, 11.0]}).to_csv(path, index=False)
    frame = h.validate_prices(h.read_price_csv(path))
    assert list(frame["Close"]) == [10.0, 11.0]


def test_download_prices_with_mocked_yfinance(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Yahoo path (not reachable offline) is checked against a fake yfinance response."""
    yf = pytest.importorskip("yfinance")
    idx = pd.date_range("2024-01-02", periods=3, freq="B", tz="America/New_York")
    fake = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 3.0],
            "High": [1.5, 2.5, 3.5],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.2, 2.2, 3.2],
            "Volume": [10, 20, 30],
        },
        index=idx,
    )

    class FakeTicker:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def history(self, **kwargs: object) -> pd.DataFrame:
            assert kwargs["auto_adjust"] is True and kwargs["interval"] == "1d"
            return fake

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    out = h.validate_prices(h.download_prices("NVDA", start="2024-01-01"))
    assert out.index.tz is None and out.index[0] == pd.Timestamp("2024-01-02")
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_download_prices_reports_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    yf = pytest.importorskip("yfinance")

    class OfflineTicker:
        def __init__(self, ticker: str) -> None:
            pass

        def history(self, **kwargs: object) -> pd.DataFrame:
            raise ConnectionError("offline")

    monkeypatch.setattr(yf, "Ticker", OfflineTicker)
    with pytest.raises(RuntimeError, match="Could not download"):
        h.download_prices("NVDA")


def test_sliding_windows_end_on_the_right_row() -> None:
    x = np.arange(20, dtype=float).reshape(10, 2)
    w = h.sliding_windows(x, 4)
    assert w.shape == (7, 4, 2)
    np.testing.assert_array_equal(w[0, -1], x[3])
    np.testing.assert_array_equal(w[-1], x[-4:])


# --- Diagnostics ---------------------------------------------------------------


def test_hill_tail_index_on_pareto() -> None:
    x = (1.0 - h.make_rng(7).uniform(size=200_000)) ** (-1 / 3.0)  # Pareto with tail index 3
    assert abs(h.hill_tail_index(x, k_fraction=0.02) - 3.0) < 0.2


def test_max_to_sum_ratio_bounds() -> None:
    r = h.max_to_sum_ratio(h.make_rng(8).standard_normal(5000), 2)
    assert r[0] == 1.0 and np.all((r > 0) & (r <= 1)) and r[-1] < 0.01


def test_lyapunov_equals_log_spectral_radius_in_linear_regime() -> None:
    """With no input and no bias the state stays at 0, the Jacobian is W, and lambda = log rho(W)."""
    n = 150
    w = h.alpha_stable_matrix(n, n, 2.0, gain=0.5, rng=h.make_rng(9))
    _, derivs = h.run_tanh_network(w, np.zeros((n, 1)), np.zeros(n), np.zeros((3000, 1)))
    lam = h.max_lyapunov_exponent(w, derivs, 1.0, 0, 3000, h.make_rng(10), burn_in=500)
    assert abs(lam - math.log(np.max(np.abs(np.linalg.eigvals(w))))) < 0.02


def test_participation_ratio_extremes() -> None:
    rng = h.make_rng(11)
    iso = rng.standard_normal((20_000, 10))
    assert abs(h.participation_ratio(iso) - 10) < 0.2
    rank1 = np.outer(rng.standard_normal(5000), rng.standard_normal(10))
    assert abs(h.participation_ratio(rank1) - 1) < 1e-6


# --- Backtests and tests ------------------------------------------------------


def test_kupiec_known_values() -> None:
    v = np.zeros(1000, dtype=bool)
    v[:10] = True  # exactly 1% breaches
    lr, p = h.kupiec_pof_test(v, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-9) and p == pytest.approx(1.0)
    v[:25] = True  # 2.5% breaches: LR from the textbook formula
    x, n, q = 25, 1000, 0.01
    expected = -2 * ((n - x) * math.log(1 - q) + x * math.log(q) - (n - x) * math.log(1 - x / n) - x * math.log(x / n))
    assert h.kupiec_pof_test(v, q)[0] == pytest.approx(expected)


def test_christoffersen_detects_clustering() -> None:
    spread = np.zeros(1000, dtype=bool)
    spread[::100] = True
    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True  # same count, all in a row
    assert h.christoffersen_test(spread, 0.01)[1] > 0.5
    assert h.christoffersen_test(clustered, 0.01)[1] < 1e-6


def test_pinball_loss() -> None:
    np.testing.assert_allclose(h.pinball_loss(np.array([1.0, -1.0]), np.array([0.0, 0.0]), 0.1), [0.1, 0.9])


def test_diebold_mariano_sign_and_symmetry() -> None:
    rng = h.make_rng(12)
    a = rng.standard_normal(500) ** 2
    b = a + 0.5 + 0.1 * rng.standard_normal(500)
    stat, p = h.diebold_mariano(a, b)
    assert stat < 0 and p < 1e-6
    assert h.diebold_mariano(b, a)[0] == pytest.approx(-stat)


# --- Models ---------------------------------------------------------------------


def test_linear_readout_recovers_student_t_parameters() -> None:
    rng = h.make_rng(13)
    y = 1.5 * rng.standard_t(4.0, size=20_000)
    noise_features = rng.standard_normal((20_000, 3))
    ro = h.fit_linear_readout(noise_features, y, "student_t", ridge=1e-3, max_iter=200)
    fc = ro.predict(noise_features, target_scale=1.0)
    assert abs(ro.df - 4.0) < 0.5
    assert abs(np.median(fc.scale) - 1.5) < 0.1
    assert abs(np.median(fc.loc)) < 0.05


def test_readout_learns_volatility_signal() -> None:
    """If |feature| drives volatility, the readout must pick it up."""
    rng = h.make_rng(14)
    f = rng.standard_normal(20_000)
    y = np.exp(0.5 * f) * rng.standard_t(5.0, size=f.size)
    ro = h.fit_linear_readout(f[:, None], y, "student_t", ridge=1e-4)
    assert ro.w_log_scale[0] == pytest.approx(0.5, abs=0.05)


def test_reservoir_common_random_numbers(synthetic_data: h.ReturnData) -> None:
    cfg = dataclasses.replace(h.Config(), reservoir=dataclasses.replace(h.ReservoirConfig(), size=40))
    r1 = h.build_reservoir(synthetic_data, cfg, alpha=1.0, gain=0.5, seed_idx=0)
    r2 = h.build_reservoir(synthetic_data, cfg, alpha=2.0, gain=3.0, seed_idx=0)
    r3 = h.build_reservoir(synthetic_data, cfg, alpha=1.0, gain=0.5, seed_idx=1)
    np.testing.assert_array_equal(r1.input_weight, r2.input_weight)
    assert not np.array_equal(r1.input_weight, r3.input_weight)


def test_reservoir_step_matches_run(synthetic_data: h.ReturnData) -> None:
    cfg = dataclasses.replace(h.Config(), reservoir=dataclasses.replace(h.ReservoirConfig(), size=30, leak=0.5))
    res = h.build_reservoir(synthetic_data, cfg, alpha=1.5, gain=1.0, seed_idx=0)
    x = synthetic_data.features[:50]
    states, _ = res.run(x)
    s = np.zeros((1, res.size))
    for t in range(50):
        s = res.step(s, x[t : t + 1])
    np.testing.assert_allclose(s[0], states[-1], atol=1e-12)


def test_garch_variance_path_matches_arch(synthetic_data: h.ReturnData) -> None:
    from arch import arch_model

    params = h.fit_garch_t(synthetic_data)
    assert 0 < params.alpha < 1 and 0 < params.beta < 1 and params.nu > 2
    series = pd.Series(100 * synthetic_data.returns, index=synthetic_data.dates)
    start, stop = synthetic_data.span("train")
    res = arch_model(series, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(
        first_obs=start + 1, last_obs=stop + 1, disp="off"
    )
    origin = stop + 100  # a validation-period date, long after the start of the recursion
    arch_var = float(res.forecast(horizon=1, start=origin, reindex=False).variance.iloc[0, 0]) / 100**2
    ours = params.variance_path(synthetic_data.returns)[origin]
    assert ours == pytest.approx(arch_var, rel=1e-6)


def test_simulations_are_reproducible_and_fan_is_ordered() -> None:
    params = h.GarchTParams(mu=0.0005, omega=1e-5, alpha=0.08, beta=0.9, nu=5.0)
    a = h.simulate_garch_paths(params, 4e-4, 10, 500, h.make_rng(15))
    b = h.simulate_garch_paths(params, 4e-4, 10, 500, h.make_rng(15))
    np.testing.assert_array_equal(a, b)
    fan = h.fan_quantiles(a, 100.0)
    q = fan[["q0.05", "q0.25", "q0.5", "q0.75", "q0.95"]].to_numpy()
    assert np.all(np.diff(q, axis=1) >= 0)


# --- Configuration and end to end -------------------------------------------------


def test_config_file_loads_with_float_types() -> None:
    cfg = h.load_config(ROOT / "config.yaml")
    assert all(isinstance(r, float) for r in cfg.reservoir.ridge_grid)
    assert isinstance(cfg.rnn.learning_rate, float)
    assert len(cfg.rnn.variants) == 6


def test_config_rejects_unknown_keys_and_reads_exponents(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("reservoir:\n  ridge_grid: [1e-3]\n")
    assert h.load_config(path).reservoir.ridge_grid == (1e-3,)
    path.write_text("reservoir:\n  sise: 10\n")
    with pytest.raises(ValueError, match="Unknown key"):
        h.load_config(path)


def test_quick_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = h.quick_config(dataclasses.replace(h.Config(), data=SYNTHETIC, output_dir=str(tmp_path)))
    result = h.run_pipeline(cfg)
    summary = result["summary"]
    assert np.isfinite(summary["nll"]).all()
    for name in (
        "test_metrics_summary.csv",
        "test_metrics_summary.md",
        "reservoir_sweep.csv",
        "forecast_fan.csv",
        "forecast_next_day.csv",
        "run_info.json",
        "figures/fig3_gain_sweep.png",
    ):
        assert (tmp_path / name).exists(), name
