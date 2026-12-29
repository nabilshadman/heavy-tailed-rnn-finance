# Data

## `NVDA_daily.csv`

Daily prices for NVIDIA Corporation (ticker NVDA), used by the default configuration.

| Item | Value |
|---|---|
| Trading days | 6,997 |
| First date | 1999-01-22 |
| Last date | 2026-11-13 |
| Columns | `Date, Open, High, Low, Close, Volume` |
| Adjustment | Split- and dividend-adjusted (yfinance `auto_adjust=True`) |
| SHA-256 | `729279bc0f01b84edd4af6688593b61c87c64d7f7fb3746f1ab0a863ae78745e` |

Only `Close` is used by the models. The other columns are kept so the file is useful for other experiments.

### Where it comes from

The file is a copy of `nasdaq/NVDA/NVDA.csv` from the public GitHub repository
[eshaanmattoo/us_stocks](https://github.com/eshaanmattoo/us_stocks) (commit `7122318`, 15 November 2026).
That repository downloads Yahoo Finance data with the `yfinance` package using `period="max"`, `interval="1d"`
and `auto_adjust=True`. Its extra `Daily_Return` column was dropped, and numbers were written with 10
significant digits.

### How it was checked

Daily log returns were compared with two independent copies of Yahoo Finance data:

| Comparison source | Overlap | Days | Same trading days? | Median abs. difference | Largest abs. difference |
|---|---|---|---|---|---|
| [mementum/backtrader](https://github.com/mementum/backtrader) `datas/nvda-1999-2014.txt` (Yahoo "Adj Close") | 1999-01-25 to 2014-12-31 | 4,011 | yes | 4.0e-7 | 2.7e-5 |
| [yennanliu/finance_data](https://github.com/yennanliu/finance_data) `data/prices/nvda.csv` (prices rounded to cents) | 2016-11-22 to 2026-11-13 | 2,508 | yes | 1.3e-4 | 3.4e-3 |

The second comparison has larger gaps only because that file rounds prices to whole cents, which matters when the
split-adjusted price was around $2 to $3 in 2016. The file also passed basic checks: no missing values, no
duplicate dates, no non-positive prices, and High/Low always bracket Open/Close. The only calendar gap longer
than five days is the market closure after 11 September 2001.

### Refreshing the data

With internet access you can rebuild the file straight from Yahoo Finance:

```bash
python heavy_rnn_finance.py download --ticker NVDA --start 1999-01-01 --out data/NVDA_daily.csv
```

or skip the file entirely and run on a fresh download (saved to `outputs/prices_snapshot.csv`):

```bash
python heavy_rnn_finance.py run --config config.yaml --source yfinance
```

Yahoo revises adjusted prices when new dividends or splits happen, so a fresh download will differ slightly from
this snapshot and the results will move a little.

### Terms of use

Yahoo Finance data is meant for personal, informational use. Read Yahoo's terms before you redistribute it. If you
would rather not publish the CSV, delete it (and add `data/*.csv` to `.gitignore`) and use `--source yfinance`.

## Synthetic data

`--source synthetic` generates prices for an imaginary company instead. Daily log returns follow a GARCH(1,1)
process with Student-t shocks (4 degrees of freedom), which gives fat tails and volatility clustering. See
`make_synthetic_prices` in `heavy_rnn_finance.py` for the exact parameters.
