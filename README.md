# Heavy-tailed recurrent networks for fat-tailed stock returns

Can an idea from neuroscience help forecast stock risk? Synapses in the brain have heavy-tailed strengths
(most connections are weak, a few are very strong), and recent theory shows that recurrent networks wired this
way stay near the "edge of chaos" over a wider range of settings. Stock returns are heavy-tailed too. This
project builds recurrent networks with heavy-tailed (Lévy alpha-stable) recurrent weights and tests whether they
forecast the daily returns of NVIDIA (NVDA) any better than standard networks and classic finance models.

Everything is in one Python file, `heavy_rnn_finance.py`, driven by one settings file, `config.yaml`. The full
write-up is in [`paper.md`](paper.md) (also as [`paper.pdf`](paper.pdf)).

> **Please read first.** This is an educational project. AI tools were used substantially in its research, coding
> and writing, so treat the results with caution. It is not investment advice, it is not intended for academic
> publication, and the code is not meant for deployment in live or quantitative trading. The goal is to share early
> results in a relatively new area, to start a discussion about the benefits and limitations of the approach, and to
> offer a proof of concept that students, researchers and practitioners can learn from and build on, including as a
> starting point for their own trading research.

## Executive summary

*Plain-language version for readers without a machine learning or quant background. The technical results follow below.*

**The question.** Stock returns have more extreme days than a bell curve predicts. Brain research suggests AI networks wired like the brain (a few very strong connections among many weak ones) are less sensitive to their settings. We tested whether that design forecasts stock risk better.

**Method.** Using NVIDIA's daily prices, we built models on 2005–2019, tuned them on 2020–2021, and tested them once on January 2022 to November 2026. Each model forecast a range of likely next-day outcomes, not a single price. Benchmarks included GARCH, a classic volatility model, and a "no change" forecast.

**Findings.**

- No model forecast tomorrow's move better than simple rules of thumb: assume no change, or guess "up" every day. AI charts that seem to "track" prices mostly repeat yesterday's price.
- The brain-inspired wiring made one model type easier to tune, but no model measurably more accurate.
- Allowing for extreme moves mattered most. With bell-curve assumptions, an AI model's losses exceeded its 1% Value-at-Risk estimate on 1.8% of days, nearly double the target; the same model with fat-tailed assumptions: 0.6%.
- Only one model, a standard AI network with fat-tailed risk built in, reliably beat GARCH, and only narrowly.
- One model beat GARCH in 2020–2021 but trailed it in 2022–2026, so short test periods can mislead.

**Implications.** Use AI for risk ranges, not price calls. Insist on fat-tailed risk assumptions, benchmark against GARCH and "no change", and test across several market periods. Results cover one stock and period, without trading costs.

## Results in more detail

Test period: 1,222 trading days from January 2022 to November 2026, scored once after all choices were made on
2020 to 2021.

- **Heavy-tailed weights made the echo state network less sensitive to its gain**, as the neuroscience theory
  predicts, but they did **not** improve its best score.
- **No heavy-tailed variant beat its Gaussian twin by a statistically meaningful margin** (all Diebold-Mariano
  p-values ≥ 0.07).
- **The output distribution mattered much more than the wiring.** Switching an RNN's output from Gaussian to
  Student-t improved the test log score about 24 times more than any change of weight distribution, and cut its
  1% Value-at-Risk breaches from 1.80% to 0.61%.
- **No model forecast the size or direction of tomorrow's move better than "no change".** The useful forecasts
  were about risk, not price.
- **The best test log score came from an LSTM with a Student-t output**, the only model that beat GARCH(1,1)-t
  significantly (p = 0.005).
- The echo state networks beat GARCH-t on validation but lost to it on test. A post-hoc check shows validation picked a gain far
  from the edge of chaos, while the test period favored a gain right at it.

| Model | NLL | MAE % | Hit rate | VaR 1% breaches % | Kupiec p | VaR 5% breaches % | Kupiec p | DM p (NLL vs GARCH-t) |
|---|---|---|---|---|---|---|---|---|
| RW-t (static) | 2.577 | 2.388 | 0.530 | 0.98 | 0.949 | 7.61 | <0.001 | <0.001 |
| EWMA-N | 2.586 | 2.393 | n/a | 1.23 | 0.440 | 4.99 | 0.990 | 0.100 |
| GARCH-t | 2.525 | 2.388 | 0.530 | 0.41 | 0.019 | 5.73 | 0.253 | n/a |
| HT-ESN a=1.0 | 2.545 | 2.392 | 0.503 | 0.85 | 0.604 | 6.43 | 0.034 | 0.006 |
| HT-ESN a=1.5 | 2.544 | 2.392 | 0.502 | 0.83 | 0.552 | 6.51 | 0.021 | 0.008 |
| HT-ESN a=2.0 | 2.546 | 2.392 | 0.506 | 0.85 | 0.594 | 6.58 | 0.017 | 0.005 |
| LSTM-t | **2.511** | 2.389 | 0.527 | 0.49 | 0.100 | 4.96 | 0.552 | 0.005 |
| RNN-N | 2.567 | 2.392 | 0.513 | 1.80 | 0.059 | 5.22 | 0.572 | 0.197 |
| RNN-t | 2.517 | 2.390 | 0.522 | 0.61 | 0.156 | 5.53 | 0.432 | 0.119 |
| HT-RNN-t a=2.0 | 2.518 | 2.392 | 0.518 | 0.69 | 0.292 | 5.55 | 0.391 | 0.166 |
| HT-RNN-t a=1.5 | 2.516 | 2.389 | 0.523 | 0.65 | 0.213 | 5.68 | 0.346 | 0.086 |
| HT-RNN-t a=1.0 | 2.518 | 2.390 | 0.514 | 0.61 | 0.169 | 5.37 | 0.478 | 0.187 |

NLL is the average negative log-likelihood of the realized returns (in percent), so lower is better. Neural
models show the mean over 5 seeds; `outputs/test_metrics_summary.csv` has standard deviations and more metrics.
"a" is the stability index α of the recurrent weights (2.0 is Gaussian, smaller is heavier-tailed).

![Gain sweep](outputs/figures/fig3_gain_sweep.png)

## Quick start

```bash
git clone <this repo> && cd <this repo>
python -m venv .venv && source .venv/bin/activate      # optional but recommended
pip install -r requirements.txt

python heavy_rnn_finance.py run --config config.yaml   # full run, about 13 minutes on 2 CPU cores
python heavy_rnn_finance.py run --config config.yaml --quick --output-dir outputs_quick   # 1-minute smoke test
pytest -q                                              # 36 tests, about 10 seconds
```

Other data sources:

```bash
# Fresh data from Yahoo Finance (needs internet); the download is saved in the output folder
python heavy_rnn_finance.py run --config config.yaml --source yfinance --output-dir outputs_fresh

# Any other ticker: download it, then point data.ticker and data.csv_path in config.yaml at the new file
# (and move the dates if the stock's history starts after 2004)
python heavy_rnn_finance.py download --ticker MSFT --start 1999-01-01 --out data/MSFT_daily.csv

# An imaginary company with GARCH-t returns (no internet needed)
python heavy_rnn_finance.py run --config config.yaml --source synthetic --output-dir outputs_synthetic
```

## Repository layout

```
heavy_rnn_finance.py     the whole method: data, models, baselines, evaluation, figures, command line
config.yaml              every setting, with comments; unknown keys raise an error
paper.md                 the write-up (abstract, executive summary, introduction, related work, method, results, ...)
paper.pdf                the same write-up as a PDF (built from paper.md with pandoc)
requirements.txt         Python dependencies (versions tested are listed at the top)
pyproject.toml           lint (ruff) and test (pytest) settings
data/NVDA_daily.csv      daily NVDA prices, 1999-01-22 to 2026-11-13 (see data/README.md for source and checks)
tests/                   pytest suite
outputs/                 results of the run described in the paper
  figures/               the seven figures used in the paper
  test_metrics_summary.* headline table (CSV and Markdown)
  test_metrics_by_seed.csv, pairwise_tests.csv, reservoir_*.csv, trained_rnn_info.csv
  forecast_next_day.csv, forecast_fan.csv, test_predictions.csv.gz
  run_info.json, run.log full settings, data checksum, library versions and the log of the run
```

## How the code works

`heavy_rnn_finance.py` reads from top to bottom in the same order as the pipeline:

1. **Configuration.** Frozen dataclasses mirror `config.yaml`. Values are validated when they load, so a typo or
   an impossible setting fails immediately.
2. **Data.** Prices come from the CSV snapshot, from Yahoo Finance via `yfinance`, or from a synthetic GARCH-t
   generator. The code computes daily log returns and builds two inputs per day, the return and its absolute
   value, scaled with the training median and MAD. Each row is a forecast made at day *t*'s close for day
   *t* + 1, and rows are assigned to train, validation or test by the date being forecast, so nothing leaks from
   the future.
3. **Heavy-tailed weights.** `sample_symmetric_alpha_stable` draws Lévy alpha-stable numbers with the
   Chambers-Mallows-Stuck method, `alpha_stable_matrix` scales them as `gain * Z / N**(1/alpha)`, and
   `critical_gain` gives the finite-size edge-of-chaos estimate from Xie, Mihalas and Kuśmierz (NeurIPS 2025).
4. **Models.**
   - `HeavyTailedReservoir` + `fit_linear_readout`: an echo state network. The heavy-tailed recurrent network is
     fixed and only a linear Student-t readout is trained (penalized maximum likelihood with L-BFGS).
   - `RecurrentForecaster` + `train_recurrent_model`: tanh RNNs or LSTMs trained end to end with Adam and early
     stopping. The recurrent matrix can start from alpha-stable weights at the critical gain.
   - Baselines: a random walk with a fixed Student-t, RiskMetrics EWMA, and GARCH(1,1)-t from the `arch` package.
5. **Diagnostics.** The largest Lyapunov exponent (does a small disturbance grow or die out?), the participation
   ratio (how many directions the activity uses), and Hill tail-index estimates.
6. **Evaluation.** Log score, MAE, hit rate, interval coverage, PIT calibration, Value-at-Risk breach rates with
   Kupiec and Christoffersen tests, pinball loss, and Diebold-Mariano tests with Newey-West variances.
7. **Forecasts.** A next-trading-day forecast from every model, and a 20-day Monte Carlo fan chart that feeds each
   simulated day back into the network.

## Design choices worth knowing

- **Returns, not prices.** A price forecast that hugs the actual price says nothing, because tomorrow's price is
  close to today's for any model. All scoring is on returns, and price forecasts are derived from them.
- **Distributions, not points.** Every model outputs a full predictive distribution. The Student-t's
  degrees-of-freedom parameter is one learned number per model, because tail thickness takes many extreme days to
  estimate.
- **Robust scaling.** Inputs are scaled by the median and MAD, not the mean and standard deviation, which a few
  extreme days can dominate.
- **Fair comparisons.** For a given seed, every alpha and gain uses the same underlying random numbers, and every
  trained variant shares the same default weights and mini-batch order. Only the factor being tested changes.
- **One look at the test set.** Selection uses validation only. The sweep also stores test scores so that
  `fig6_posthoc_test_vs_gain.png` can show sensitivity afterwards; that figure is labelled as post-hoc and is
  never used to choose a model.

## Reproducibility

The run in `outputs/` used seed 7 and took about 13 minutes on a 2-core CPU. `outputs/run_info.json` records the full
configuration, the SHA-256 of the data file and the library versions. Re-running on other hardware or library
versions can change the last digits, because floating-point results in PyTorch and L-BFGS are not bit-for-bit
identical across platforms.

## Data

`data/NVDA_daily.csv` is a snapshot of Yahoo Finance data taken from a public GitHub mirror and cross-checked
against two independent copies; `data/README.md` has the details. Yahoo data is meant for personal use, so read
Yahoo's terms before you redistribute it. If you prefer not to publish the CSV, delete it and use
`--source yfinance`.

## Main references

- E. Y. Xie, S. Mihalas and Ł. Kuśmierz, "Slow transition to low-dimensional chaos in heavy-tailed recurrent
  neural networks," NeurIPS 2025. Code: <https://github.com/AllenInstitute/HeavyRNN_public>
- Z. Jiao, X. He and S. Zhou, "Biologically plausible heavy-tailed connectivity enhances generalizations on
  cognitive tasks in recurrent neural networks," ICML 2026 poster.
- Ł. Kuśmierz, "How synaptic heavy tails and modularity shape chaotic activity in randomly connected neural
  networks," talk slides, Allen Institute, January 2026.
- N. N. Taleb, *Statistical Consequences of Fat Tails*, STEM Academic Press, 2020.
- T. Bollerslev, "A conditionally heteroskedastic time series model for speculative prices and rates of return,"
  *Review of Economics and Statistics*, 1987.

The complete list (46 references, IEEE style) is at the end of [`paper.md`](paper.md).
