# Heavy-Tailed Recurrent Networks for Fat-Tailed Stock Returns: An Out-of-Sample Study on NVIDIA

*An educational research note. AI tools were used substantially in the research, coding and writing of this work, so please treat the results with caution. It is not investment advice, it is not intended for academic publication, and the code is not meant for deployment in trading. See "Use of AI tools and intended use" before the references.*

## Abstract

Daily stock returns are fat-tailed: very large moves happen far more often than a normal distribution allows. Work in computational neuroscience shows that recurrent networks with heavy-tailed connection strengths (most links weak, a few very strong) stay near the edge of chaos over a wider range of settings. We ask whether building such heavy tails into a recurrent network helps it forecast heavy-tailed financial data. Using daily NVIDIA (NVDA) prices, we train on 2005 to 2019, select models on 2020 to 2021, and test once on 1,222 trading days from January 2022 to November 2026. Every model forecasts the full distribution of the next day's log return with a Student-t output. We compare echo state networks with fixed Lévy alpha-stable recurrent weights and tanh RNNs trained from alpha-stable initializations against standard RNN and LSTM models, a random walk, RiskMetrics EWMA and GARCH(1,1)-t, using log scores, Value-at-Risk backtests and Diebold-Mariano tests. Heavier-tailed weights made the echo state network less sensitive to its gain, as the theory predicts, but did not raise its best score. On the test period, no heavy-tailed variant beat its Gaussian counterpart significantly, while switching from a Gaussian to a Student-t output mattered far more. No model predicted the size or direction of tomorrow's move better than assuming no change. The best log score came from an LSTM with a Student-t output, the only model to beat GARCH(1,1)-t significantly.

## Executive summary for practitioners

*A plain-language version of the abstract for readers without a machine learning or quantitative finance background.*

**The question.** Stock returns have more extreme days than a bell curve predicts. Brain research suggests AI networks wired like the brain (a few very strong connections among many weak ones) are less sensitive to their settings. We tested whether that design forecasts stock risk better.

**Method.** Using NVIDIA's daily prices, we built models on 2005–2019, tuned them on 2020–2021, and tested them once on January 2022 to November 2026. Each model forecast a range of likely next-day outcomes, not a single price. Benchmarks included GARCH, a classic volatility model, and a "no change" forecast.

**Findings.**

- No model forecast tomorrow's move better than simple rules of thumb: assume no change, or guess "up" every day. AI charts that seem to "track" prices mostly repeat yesterday's price.
- The brain-inspired wiring made one model type easier to tune, but no model measurably more accurate.
- Allowing for extreme moves mattered most. With bell-curve assumptions, an AI model's losses exceeded its 1% Value-at-Risk estimate on 1.8% of days, nearly double the target; the same model with fat-tailed assumptions: 0.6%.
- Only one model, a standard AI network with fat-tailed risk built in, reliably beat GARCH, and only narrowly.
- One model beat GARCH in 2020–2021 but trailed it in 2022–2026, so short test periods can mislead.

**Implications.** Use AI for risk ranges, not price calls. Insist on fat-tailed risk assumptions, benchmark against GARCH and "no change", and test across several market periods. Results cover one stock and period, without trading costs.

## 1. Introduction

"Predict tomorrow's stock price" is one of the most popular machine learning exercises, and one of the most misleading. A chart of predicted against actual prices nearly always looks impressive, because tomorrow's price is almost exactly today's price. Any model that outputs something close to the last observed price will appear to track the series, including a model that has learned nothing at all. The real question is about the change in price, the return. Returns are hard to predict and they are fat-tailed. Mandelbrot argued in 1963 that price changes are better described by heavy-tailed stable laws than by the normal distribution [1], Fama found similar evidence for US stocks [2], and heavy tails are now one of the best-established facts in empirical finance [3]. Taleb has argued for years that the standard statistical toolkit, built around means, variances and squared errors, behaves badly in exactly this setting [4], and that single point forecasts of fat-tailed variables are a poor basis for decisions [5].

Neuroscientists have noticed that the strengths of synapses, the connections between neurons, are heavy-tailed too, and they have started to ask what that does to network dynamics. Kuśmierz, Ogawa and Toyoizumi showed that heavy-tailed weights change how a network moves from quiet to chaotic activity [6]. Xie, Mihalas and Kuśmierz found that finite recurrent networks with Lévy alpha-stable weights make this transition more gradually than Gaussian networks, so they stay near the edge of chaos over a wider range of gains, at the cost of lower-dimensional activity [7]. Jiao, He and Zhou trained recurrent networks with biologically plausible constraints, including heavy-tailed weights, and reported better generalization on cognitive tasks [8]. A recent talk by Kuśmierz summarizes how heavy tails and modular wiring shape chaotic activity [9].

The two kinds of heavy tails are different things. One describes the data, the other describes the wiring of a model, and nothing guarantees that heavy-tailed wiring helps with heavy-tailed data. That is what makes the question worth testing with care. We ask three questions:

- **RQ1.** Do heavy-tailed recurrent weights improve forecasts of the *distribution* of next-day returns, judged by the log score and by Value-at-Risk (VaR) backtests?
- **RQ2.** Do they make a model less sensitive to its recurrent gain, as the theory in [7] predicts?
- **RQ3.** How do these networks compare with standard finance baselines, including on plain point forecasts?

The contribution is practical: one readable Python file that implements the models, the baselines and the evaluation; a careful out-of-sample test on real data with significance tests; and a candid account of what carried over from neuroscience and what did not.

## 2. Background and related work

### 2.1 Fat tails in stock returns

A distribution is fat-tailed when extreme values are much more likely than a normal distribution would predict. Mandelbrot [1] and Fama [2] modelled returns with stable Paretian (Lévy alpha-stable) laws with stability index α < 2, which have infinite variance. Later studies of very large datasets found tails that decay roughly like a power law with an exponent close to 3, the so-called inverse cubic law [10]. That would make the variance finite but the fourth moment, and so the kurtosis, infinite. Cont's survey lists heavy tails next to other "stylized facts": returns are nearly uncorrelated from one day to the next, but their size is persistent (volatility clustering), and the autocorrelation of absolute returns decays slowly [3], [11].

Taleb's monograph [4] collects the statistical consequences. Under fat tails, sample averages settle down very slowly, a handful of observations can dominate a sum, and tools that square errors (variance, standard deviation, mean squared error) become unstable. He proposes a measure of how much data is needed before fat-tailed averages can be trusted [12], warns that point forecasts of fat-tailed variables mean little on their own [5], and stresses that getting the direction of a move right (a binary forecast) is not the same as getting the payoff right [13]. These ideas shaped several design choices in Section 4: forecast returns rather than prices, forecast whole distributions, scale inputs with the median and the median absolute deviation (MAD) rather than the mean and standard deviation, score forecasts with tail-aware rules, and be cautious when reading significance tests.

### 2.2 Volatility models and risk forecasts

Because the size of a return is predictable even when its sign is not, finance has long focused on forecasting volatility. ARCH [14] and GARCH [15] models let today's variance depend on recent squared returns and on yesterday's variance. Bollerslev's GARCH with Student-t shocks [16] adds fat tails and remains a hard benchmark to beat. RiskMetrics popularized an even simpler exponentially weighted moving average (EWMA) of squared returns combined with a normal distribution [17].

A common use of these forecasts is Value-at-Risk: the daily return that should only be beaten on the downside on, say, 1% of days. VaR forecasts are checked by counting breaches. Kupiec's test asks whether the breach rate matches the target [18], and Christoffersen's test also asks whether breaches bunch together [19]. More generally, a forecast distribution can be scored with a strictly proper scoring rule such as the log score [20], and two forecasters can be compared with the Diebold-Mariano test [21].

### 2.3 Neural networks for financial forecasting

The efficient-market view says that public information is priced in quickly, so returns should be close to unpredictable [22]. In line with this, Welch and Goyal found that a long list of proposed stock-market predictors fail to beat the plain historical average out of sample [23]. Neural networks have not changed that picture much for point forecasts, but they can help with distributions. LSTM networks [24] were applied to daily S&P 500 constituents by Fischer and Krauss [25]. DeepAR trains a recurrent network to output the parameters of a probability distribution instead of a single number [26]. Closest to this note, Michańków trained LSTM and CNN models with normal, Student-t and skewed Student-t likelihoods on six equity indices and found them competitive with GARCH models for VaR [27]. Reservoir computing is a cheaper alternative: an echo state network keeps a random recurrent network fixed and trains only a linear readout [28], [29]. Echo state networks have been used to forecast the realized variance of stock indices [30].

### 2.4 Heavy-tailed connectivity in recurrent networks

Random recurrent networks with Gaussian weights move from quiet to chaotic activity as their gain grows [31], and computation is often argued to work best near that boundary, the edge of chaos [32]. Heavy tails change this picture. In networks of binary neurons they produce a continuous transition with avalanches of activity [6], and heavy-tailed networks show an extended critical regime [33]. For tanh rate networks, Xie et al. [7] showed that mean-field theory for infinite networks with α < 2 predicts chaos at any gain, yet finite networks have a sharp, size-dependent transition that unfolds more gradually than in Gaussian networks, with lower-dimensional attractors. They also derived a finite-size estimate of the critical gain, which we reuse in Section 4.2, and the full version of their paper reports that heavy-tailed networks did better on a simple reservoir-computing task, which is one reason we test an echo state network here. Jiao et al. [8] linked heavy-tailed connectivity in trained networks to an effectively low-rank structure and better generalization, and Kuśmierz [9] contrasted the effects of heavy tails and modular connectivity. On the machine learning side, Martin and Mahoney found that the weight matrices of well-trained deep networks develop heavy-tailed spectra on their own [34]. In our search we did not find earlier work that tests alpha-stable recurrent weights on financial return forecasting.

## 3. Data

We use daily split- and dividend-adjusted closing prices of NVIDIA Corporation (NASDAQ: NVDA) from Yahoo Finance, as served by the `yfinance` package [35]. The repository ships a snapshot from a public GitHub mirror of that data [36], covering 22 January 1999 to 13 November 2026. We compared its daily returns with two independent copies of Yahoo data: the trading days matched exactly, and the differences were at the level of rounding (details in `data/README.md`). The code can also download fresh data directly.

Prices from 2 January 2004 onward are used; the first year only warms the models up. Each sample is a forecast made at the close of day *t* for day *t* + 1, and a sample belongs to a split according to the date being forecast:

- **Training:** 3,775 days, 3 January 2005 to 31 December 2019 (15 years).
- **Validation:** 505 days, 2020 to 2021, used for model selection and early stopping.
- **Test:** 1,222 days, 3 January 2022 to 13 November 2026, used once for the final comparison.

![Figure 1](outputs/figures/fig1_data_overview.png)

*Figure 1. NVDA adjusted close on a log scale (top) and daily log returns (bottom), with the training, validation and test periods shaded.*

Table 1 shows how fat-tailed the data is. In the training period the excess kurtosis is 11.6 (a normal distribution has 0), and the Hill estimate of the tail index [37] is about 3.1 for both gains and losses, in line with the inverse cubic law [10]. Moves larger than 10% (measured from the median) happened on 39 of the 3,775 training days. A normal distribution with the same standard deviation would expect about 3 such days; the fitted Student-t distribution expects about 43. A single day, a log return of −36.7% on 3 July 2008, accounts for 43.5% of the sum of all fourth powers in the training data. The right panel of Figure 2 is a max-to-sum plot, a diagnostic for whether a moment exists [4], [38]: for *p* = 4 the ratio never settles toward zero, which is what an infinite (or practically unknowable) fourth moment looks like.

*Table 1. Daily log returns of NVDA in each period.*

| Statistic | Train | Validation | Test |
|---|---|---|---|
| Forecast dates | 2005-01-03 to 2019-12-31 | 2020-01-02 to 2021-12-31 | 2022-01-03 to 2026-11-13 |
| Trading days | 3,775 | 505 | 1,222 |
| Mean daily log return (%) | 0.092 | 0.319 | 0.140 |
| Standard deviation (%) | 2.95 | 3.26 | 3.23 |
| Robust std, 1.4826 × MAD (%) | 2.09 | 2.50 | 2.74 |
| Skewness | -0.47 | -0.37 | 0.22 |
| Excess kurtosis (normal = 0) | 11.63 | 4.65 | 3.89 |
| Worst day (%) | -36.71 | -20.40 | -18.59 |
| Best day (%) | 26.09 | 15.83 | 21.81 |
| Hill tail index, losses | 3.10 | 3.43 | 4.37 |
| Hill tail index, gains | 3.15 | 3.90 | 3.26 |
| Share of Σr⁴ from the single biggest day | 43.5% | 40.2% | 24.6% |
| Share of Σr² from the 10 biggest days | 12.7% | 27.9% | 16.9% |

![Figure 2](outputs/figures/fig2_fat_tails.png)

*Figure 2. Left: share of training days with a move at least as large as the value on the x-axis, with normal and Student-t fits. Right: max-to-sum ratio for the first four moments.*

## 4. Method

### 4.1 What is forecast

Let $P_t$ be the adjusted close and $r_t = \ln(P_t / P_{t-1})$ the daily log return. At the close of day *t*, every model sees the history of two inputs, $x_t = (r_t, |r_t|)$, each standardized with the training median and $1.4826 \times \mathrm{MAD}$. The absolute return is included because volatility depends on the size of moves rather than their sign; a tanh network that only sees $r_t$ treats up and down days as mirror images.

Each model outputs a Student-t distribution for tomorrow's return,

$$r_{t+1} \mid \text{past} \sim \mu_t + s_t \, T_\nu ,$$

where $T_\nu$ is a standard Student-t variable with $\nu$ degrees of freedom. Location $\mu_t$ and scale $s_t$ change every day. The tail parameter $\nu$ is a single learned number per model (kept above 2 so the variance is finite), because tail thickness is a slow property that takes many extreme days to estimate [4], [12]. A Gaussian output is used only as an ablation. Price forecasts follow directly: the median price is $P_t e^{\mu_t}$, and the *q*-quantile is $P_t \exp(\mu_t + s_t F_\nu^{-1}(q))$, where $F_\nu^{-1}$ is the Student-t quantile function.

### 4.2 Heavy-tailed recurrent weights

Following [7], the recurrent weight matrix of a network with *N* units is

$$W_{ij} = \frac{g}{N^{1/\alpha}} Z_{ij}, \qquad Z_{ij} \sim S_\alpha(1),$$

where $S_\alpha(1)$ is a symmetric Lévy alpha-stable law with characteristic function $e^{-|k|^\alpha}$. With α = 2 this is a Gaussian with variance 2, the usual choice. With α = 1 it is a Cauchy distribution, whose largest entries are enormous compared with the typical ones. The $N^{-1/\alpha}$ factor keeps the summed input to each unit of order one as the network grows, and *g* is the recurrent gain. Samples are drawn with the Chambers-Mallows-Stuck method [39]. Within one random seed, every α and every gain reuses the same underlying uniform random numbers, so differences between α values come from the shape of the tails alone.

Xie et al. [7] give a finite-size estimate of the gain at which a linearized, input-free network turns chaotic, $g^* = \exp(-\mathbb{E}[\Xi])$ with $\Xi = \alpha^{-1} \ln\big(N^{-1}\sum_{j=1}^{N} |z_j|^\alpha\big)$ and $z_j \sim S_\alpha(1)$. Our implementation follows the authors' public code [40]. For N = 300 it gives g\* = 0.186, 0.408 and 0.708 for α = 1, 1.5 and 2; for N = 64 it gives 0.236, 0.456 and 0.714.

### 4.3 Model 1: heavy-tailed echo state network (HT-ESN)

The echo state network [28] runs a fixed random reservoir of N = 300 tanh units over the whole return history,

$$h_t = \tanh(W h_{t-1} + U x_t + b),$$

with alpha-stable $W$ as above, and Gaussian input weights (standard deviation $0.5/\sqrt{2}$) and biases (standard deviation 0.2) that are the same for every α. Only the readout is trained. It maps the standardized features $f_t = [h_t, x_t]$ to $\mu_t = w^\top f_t + c$ and $\ln s_t = v^\top f_t + d$, plus the single $\nu$. The readout maximizes the training log-likelihood minus a ridge penalty $\lambda(\lVert w \rVert^2 + \lVert v \rVert^2)$, using L-BFGS.

We swept α ∈ {1, 1.5, 2}, 15 gains from 0.05 to 10, and λ ∈ {0.01, 0.1, 1, 10}, with 5 independent random reservoirs per setting (900 readout fits). For each α, the gain and ridge with the best average validation log score were selected. We also recorded two dynamical diagnostics along the data-driven trajectory in the training period: the largest Lyapunov exponent, computed with Benettin's renormalization method [41], [42], which is negative when small perturbations die out and positive when they grow (chaos); and the participation ratio of the states, $(\sum_i e_i)^2 / \sum_i e_i^2$ for covariance eigenvalues $e_i$, which counts roughly how many directions the activity uses. The input scale, bias scale and leak rate (no leak) were fixed beforehand in a small pilot that only looked at the validation period.

### 4.4 Model 2: trained heavy-tailed RNN (HT-RNN-t)

The second model is a standard tanh RNN with 64 hidden units, built in PyTorch [43], that reads the last 60 trading days and feeds its final hidden state to the Student-t output. Its recurrent matrix is initialized with alpha-stable weights at the predicted edge of chaos, g = g\*(64, α); all other weights use PyTorch defaults. It is trained end to end with Adam [44] (learning rate 0.001, batch size 128, gradient clipping at 1.0) for up to 150 epochs, with early stopping when the validation log score has not improved for 15 epochs. Three controls isolate one choice at a time: the same RNN with PyTorch's default initialization (RNN-t), the same with a Gaussian output (RNN-N), and an LSTM with a Student-t output (LSTM-t). Every trained model uses 5 seeds. For a given seed, the tanh-RNN variants start from the same default weights and every variant sees the same mini-batch order.

### 4.5 Baselines

- **RW-t (static):** a random walk with one Student-t distribution fitted to all training returns (3.16 degrees of freedom). It ignores volatility clustering.
- **EWMA-N:** the RiskMetrics recipe [17], $\sigma^2_{t+1} = 0.94\,\sigma^2_t + 0.06\, r_t^2$, with zero mean and a normal distribution.
- **GARCH-t:** GARCH(1,1) with Student-t shocks [16], $\sigma^2_{t+1} = \omega + a\,\varepsilon_t^2 + b\,\sigma^2_t$, fitted by maximum likelihood on the training returns with the `arch` package [45] and then run forward with fixed parameters. The estimates are a = 0.035, b = 0.963 and 4.27 degrees of freedom, so variance shocks are very persistent (a + b = 0.9989).

### 4.6 How forecasts are scored

- **Log score (NLL).** The average negative log-likelihood of what actually happened, with returns in percent. Lower is better. It rewards a forecast for putting probability where outcomes land, so it judges the center, the spread and the tails together [20]. A difference of 0.01 means the better model gave, on average, about 1% more probability density to the realized returns.
- **Point accuracy.** Mean absolute error (MAE) of $\mu_t$ against the realized return, and the hit rate, the share of days on which the sign of $\mu_t$ was right.
- **Risk.** For VaR at 1% and 5%, the breach rate, Kupiec's test [18] and Christoffersen's conditional coverage test [19] (a small p-value means the VaR line is miscalibrated), and the pinball loss, a proper score for quantile forecasts. We also report the coverage of the central 90% interval and a Kolmogorov-Smirnov statistic of the probability integral transform (PIT), which is 0 for perfectly calibrated distributions.
- **Significance.** Diebold-Mariano tests [21] with a Newey-West variance. For multi-seed models, the daily losses are averaged over seeds first, so the test asks whether the method beats the comparison on average over random seeds.

### 4.7 Protocol and code

All parameters are fitted on the training period, all choices are made on the validation period, and the test period is scored once, with parameters frozen (no refitting). The one exception is a clearly labelled post-hoc check in Section 5.4. Everything is seeded; a full run takes about 12 to 13 minutes on a 2-core CPU.

The code lives in one file, `heavy_rnn_finance.py`, organized in the same order as this section: configuration (validated dataclasses loaded from `config.yaml`), data loading and checks, fat-tail diagnostics, alpha-stable sampling and the critical gain, network dynamics (states, Lyapunov exponent, participation ratio), predictive distributions, the HT-ESN, the trained RNNs, the finance baselines, scoring and statistical tests, forward-looking forecasts, figures, and the pipeline that ties them together. A suite of 36 unit tests checks the pieces that are easy to get wrong, for example that the sampler reproduces the alpha-stable characteristic function, that the Lyapunov estimate equals the log spectral radius in the linear case, that features never use future information, and that our GARCH recursion matches the `arch` package.

## 5. Results

### 5.1 Heavy tails widen the range of good gains (RQ2)

Figure 3 shows the gain sweep. Panel A shows the "slow transition" of [7] in a reservoir driven by real returns. The largest Lyapunov exponent crosses zero near g = 1 for α = 1 and 1.5, and between g = 1 and 1.5 for α = 2. Past the transition it grows much more slowly for heavier tails: at g = 10 it is 0.35 for α = 1 against 0.98 for α = 2. The transition happens at much larger gains than the input-free theory predicts (the triangles), which is expected because inputs and biases push units toward saturation and suppress chaos [46]. Panel C confirms the second half of the trade-off in [7]: above the transition, heavier tails give lower-dimensional activity (participation ratio at g = 10: 85, 124 and 157 for α = 1, 1.5 and 2). Below the transition the order is reversed, although all values are small there (2.6, 2.2 and 2.1 at g = 0.05).

![Figure 3](outputs/figures/fig3_gain_sweep.png)

*Figure 3. Gain sweep of the HT-ESN (mean over 5 random reservoirs, bands show ±1 standard deviation). A: largest Lyapunov exponent; triangles on the axis mark the input-free theory g\*. B: validation NLL with the best ridge at each gain, with the two baselines as horizontal lines. C: participation ratio of the reservoir states.*

Panel B carries the answer to RQ2. All three tail settings reach almost the same best validation score (2.4902, 2.4893 and 2.4903 for α = 1, 1.5 and 2; the spread across random reservoirs at these settings is about 0.002). The difference is in how forgiving each curve is. The α = 1 curve lies below the α = 2 curve at 14 of the 15 gains, and it rises much more slowly at large gains (2.537 against 2.554 at g = 10). Table 2 measures this by counting the gains that capture most of the best achievable improvement over the static random walk. With a 90% threshold, the good range runs from 0.05 to 1.5 for α = 1 (1.48 decades) but only from 0.1 to 1.0 for α = 2 (1.00 decade). The heaviest tails gave the widest range in five of the six combinations of threshold and data period we checked; the exception is the strictest threshold on the test period, where only one or two gains qualify for any α.

*Table 2. Range of "good" gains for the HT-ESN: gains whose score achieves at least the given share of the best improvement over RW-t (static). Validation drives model selection; the test rows are a post-hoc check.*

| Period | Share | α = 1 | α = 1.5 | α = 2 |
|---|---|---|---|---|
| Validation | 80% | 0.05 to 3.0 (12 gains) | 0.05 to 1.5 (10) | 0.05 to 2.0 (11) |
| Validation | 90% | 0.05 to 1.5 (10) | 0.075 to 1.5 (9) | 0.1 to 1.0 (7) |
| Validation | 95% | 0.1 to 0.75 (6) | 0.2 to 0.75 (4) | 0.2 to 0.5 (3) |
| Test (post-hoc) | 80% | 0.3 to 2.0 (6) | 0.5 to 1.5 (4) | 0.5 to 1.0 (3) |
| Test (post-hoc) | 90% | 0.5 to 1.5 (4) | 0.75 to 1.0 (2) | 0.75 to 1.0 (2) |
| Test (post-hoc) | 95% | 1.0 only (1) | 0.75 to 1.0 (2) | 0.75 to 1.0 (2) |

The selected gains were 0.2 (α = 1) and 0.3 (α = 1.5 and 2), with ridge 0.1. These are far from the edge of chaos: the Lyapunov exponents are −0.91, −0.71 and −1.05, so a small disturbance of the reservoir state shrinks by a factor of about 2 to 3 every day. Larger gains kept improving the *training* score (for α = 1, 2.311 at g = 1.5 against 2.333 at g = 0.2) while the validation score got worse, a plain case of richer dynamics fitting noise.

### 5.2 The test period (RQ1 and RQ3)

Table 3 gives the headline comparison. The best log score came from LSTM-t (2.511), which beat GARCH-t (2.525) with a Diebold-Mariano p-value of 0.005. The tanh RNNs with Student-t outputs came next (2.516 to 2.518), all slightly better than GARCH-t but none significantly so (p between 0.09 and 0.19). The HT-ESNs scored 2.544 to 2.546, significantly worse than GARCH-t (p ≤ 0.008), even though they had beaten it clearly on the validation period (2.490 against 2.517). Section 5.4 looks at that reversal.

*Table 3. Test-period results (1,222 days). Multi-seed models show mean ± standard deviation over 5 seeds. NLL uses returns in percent. "a" in model names is the stability index α of the recurrent weights.*

| Model | Test NLL ↓ | DM p vs GARCH-t | MAE (%) ↓ | Hit rate | 90% interval coverage | PIT KS ↓ |
|---|---|---|---|---|---|---|
| RW-t (static) | 2.577 | <0.001 | 2.388 | 0.530 | 0.858 | 0.064 |
| EWMA-N | 2.586 | 0.100 | 2.393 | n/a | 0.906 | 0.047 |
| GARCH-t | 2.525 | n/a | 2.388 | 0.530 | 0.899 | 0.035 |
| HT-ESN a=1.0 | 2.545 ± 0.002 | 0.006 | 2.392 ± 0.002 | 0.503 ± 0.010 | 0.878 ± 0.004 | 0.049 ± 0.002 |
| HT-ESN a=1.5 | 2.544 ± 0.002 | 0.008 | 2.392 ± 0.002 | 0.502 ± 0.004 | 0.876 ± 0.003 | 0.048 ± 0.003 |
| HT-ESN a=2.0 | 2.546 ± 0.000 | 0.005 | 2.392 ± 0.001 | 0.506 ± 0.005 | 0.874 ± 0.002 | 0.049 ± 0.001 |
| LSTM-t | 2.511 ± 0.001 | 0.005 | 2.389 ± 0.000 | 0.527 ± 0.004 | 0.904 ± 0.009 | 0.031 ± 0.002 |
| RNN-N | 2.567 ± 0.007 | 0.197 | 2.392 ± 0.001 | 0.513 ± 0.008 | 0.901 ± 0.011 | 0.032 ± 0.003 |
| RNN-t | 2.517 ± 0.002 | 0.119 | 2.390 ± 0.003 | 0.522 ± 0.011 | 0.899 ± 0.008 | 0.031 ± 0.004 |
| HT-RNN-t a=2.0 | 2.518 ± 0.003 | 0.166 | 2.392 ± 0.004 | 0.518 ± 0.006 | 0.899 ± 0.003 | 0.030 ± 0.002 |
| HT-RNN-t a=1.5 | 2.516 ± 0.002 | 0.086 | 2.389 ± 0.003 | 0.523 ± 0.011 | 0.900 ± 0.004 | 0.030 ± 0.004 |
| HT-RNN-t a=1.0 | 2.518 ± 0.002 | 0.187 | 2.390 ± 0.002 | 0.514 ± 0.007 | 0.902 ± 0.008 | 0.029 ± 0.004 |

For RQ1, the head-to-head tests in Table 4 show no statistically meaningful difference between heavy-tailed and Gaussian recurrent weights in either model family (every p-value is at least 0.07). The point estimates lean slightly toward α = 1.5: in the HT-ESN its test NLL was lower than the α = 2 reservoir built from the same random numbers in 4 of 5 seeds, and the same held for the trained HT-RNN, but the average gaps (about 0.002) are tiny. By contrast, switching the output of the default RNN from Gaussian to Student-t lowered the test NLL by 0.050, roughly 24 times the largest effect of changing the weights. The gap had been only 0.012 on the validation period and grew fourfold on the test period.

That same comparison shows how hard it is to rank forecasters under fat tails. Despite the large average gain, the Diebold-Mariano test on NLL gives p = 0.11, because the daily loss differences are themselves dominated by a few extreme days: the five days with the largest differences account for 92% of the total gap. The 5% pinball loss, which is less sensitive to single days, gives a clear verdict (p = 0.026). This is a concrete instance of Taleb's point that fat-tailed samples carry less information than their size suggests [4], [12]: 1,222 days is not a lot of data here.

*Table 4. Head-to-head Diebold-Mariano tests on the test period (negative differences favor model A).*

| Model A | Model B | Score | Mean A − B | DM p |
|---|---|---|---|---|
| HT-ESN a=1.0 | HT-ESN a=2.0 | NLL | -0.0006 | 0.559 |
| HT-ESN a=1.5 | HT-ESN a=2.0 | NLL | -0.0018 | 0.152 |
| HT-ESN a=1.5 | HT-ESN a=2.0 | Pinball 5% | -0.0018 | 0.072 |
| HT-RNN-t a=1.0 | HT-RNN-t a=2.0 | NLL | +0.0000 | 0.992 |
| HT-RNN-t a=1.5 | HT-RNN-t a=2.0 | NLL | -0.0021 | 0.160 |
| HT-RNN-t a=2.0 | RNN-t | NLL | +0.0012 | 0.434 |
| RNN-t | RNN-N | NLL | -0.0503 | 0.112 |
| RNN-t | RNN-N | Pinball 5% | -0.0046 | 0.026 |
| LSTM-t | RNN-t | NLL | -0.0052 | 0.037 |
| GARCH-t | EWMA-N | NLL | -0.0605 | 0.100 |

The full set of pairwise tests, including both pinball losses for every pair, is in `outputs/pairwise_tests.csv`.

### 5.3 Value-at-Risk backtests

Table 5 and Figure 4 look at the downside tail. At the 1% level, GARCH-t was too cautious: only 0.41% of test days fell below its VaR line, a rate Kupiec's test rejects (p = 0.019). The Gaussian-output RNN went the other way, with 1.80% breaches (p = 0.059). Apart from the static random walk (0.98%, which then fails badly at 5%), the HT-ESNs landed closest to the target (0.83% to 0.85%), and the trained Student-t models were a little conservative (0.49% to 0.69%). At the 5% level, the static random walk failed badly (7.61%, p < 0.001), as expected for a model that ignores volatility clustering, and the HT-ESNs breached too often (6.43% to 6.58%, p between 0.017 and 0.034). The trained Student-t models and GARCH-t passed both tests at 5%. On the 1% pinball loss, EWMA-N, RNN-t and HT-RNN-t with α = 1 were best (0.0974 to 0.0976 against 0.0995 for GARCH-t), but none of these differences from GARCH-t is significant (all p ≥ 0.39).

*Table 5. VaR backtests on the test period. Breach targets are 1% and 5%.*

| Model | 1% VaR breaches (%) | Kupiec p | Christoffersen p | Pinball 1% ↓ | 5% VaR breaches (%) | Kupiec p | Christoffersen p | Pinball 5% ↓ |
|---|---|---|---|---|---|---|---|---|
| RW-t (static) | 0.98 | 0.949 | 0.886 | 0.1017 | 7.61 | <0.001 | <0.001 | 0.3660 |
| EWMA-N | 1.23 | 0.440 | 0.616 | 0.0974 | 4.99 | 0.990 | 1.000 | 0.3419 |
| GARCH-t | 0.41 | 0.019 | 0.061 | 0.0995 | 5.73 | 0.253 | 0.520 | 0.3396 |
| HT-ESN a=1.0 | 0.85 ± 0.09 | 0.604 | 0.760 | 0.1024 ± 0.0008 | 6.43 ± 0.21 | 0.034 | 0.095 | 0.3549 ± 0.0015 |
| HT-ESN a=1.5 | 0.83 ± 0.04 | 0.552 | 0.763 | 0.1022 ± 0.0011 | 6.51 ± 0.11 | 0.021 | 0.060 | 0.3542 ± 0.0015 |
| HT-ESN a=2.0 | 0.85 ± 0.04 | 0.594 | 0.784 | 0.1027 ± 0.0001 | 6.58 ± 0.14 | 0.017 | 0.048 | 0.3560 ± 0.0011 |
| LSTM-t | 0.49 ± 0.19 | 0.100 | 0.221 | 0.0978 ± 0.0017 | 4.96 ± 0.49 | 0.552 | 0.499 | 0.3360 ± 0.0009 |
| RNN-N | 1.80 ± 0.41 | 0.059 | 0.110 | 0.1005 ± 0.0033 | 5.22 ± 0.46 | 0.572 | 0.739 | 0.3464 ± 0.0021 |
| RNN-t | 0.61 ± 0.09 | 0.156 | 0.327 | 0.0976 ± 0.0008 | 5.53 ± 0.26 | 0.432 | 0.635 | 0.3418 ± 0.0031 |
| HT-RNN-t a=2.0 | 0.69 ± 0.14 | 0.292 | 0.488 | 0.0981 ± 0.0016 | 5.55 ± 0.09 | 0.391 | 0.499 | 0.3400 ± 0.0025 |
| HT-RNN-t a=1.5 | 0.65 ± 0.08 | 0.213 | 0.417 | 0.0982 ± 0.0013 | 5.68 ± 0.37 | 0.346 | 0.423 | 0.3405 ± 0.0030 |
| HT-RNN-t a=1.0 | 0.61 ± 0.12 | 0.169 | 0.344 | 0.0976 ± 0.0016 | 5.37 ± 0.39 | 0.478 | 0.632 | 0.3400 ± 0.0029 |

*(p-values for multi-seed models are averaged over seeds.)*

![Figure 4](outputs/figures/fig4_var_backtest.png)

*Figure 4. Share of test days below each model's VaR line. The vertical lines mark the targets.*

The bottom panel of Figure 5 shows why the HT-ESN behaves this way. Its VaR line jumps after every large move and relaxes within days, while the GARCH-t line moves slowly. A short memory is good at catching the day after a shock and bad at keeping risk elevated through a long volatile stretch, which fits its too-narrow 90% intervals (87.5% coverage).

![Figure 5](outputs/figures/fig5_test_forecasts.png)

*Figure 5. Last 250 test days. Top: actual close, median next-day forecast and 90% range of the HT-ESN with α = 1.5 (the α with the best validation score). Bottom: daily returns with the 1% VaR lines of that model and of GARCH-t; triangles mark breaches of the HT-ESN line.*

### 5.4 Post-hoc check: why did the echo state networks fall behind?

The HT-ESNs beat GARCH-t on validation (2.490 against 2.517) but were significantly worse than it on test. Because the sweep also stored test scores (never used for selection), we can ask whether a different gain would have helped. Figure 6 says yes: on the test period, the best gain was g = 1.0 for every α, at or very near the edge of chaos found in Figure 3A, with test NLLs of 2.536 to 2.538 instead of 2.544 to 2.546 at the gains chosen on validation. Validation simply pointed at the wrong regime. One plausible reading, which we did not test directly, is that 2020 to 2021 rewarded a network that forgets quickly, while 2022 to 2026 rewarded longer memory. Two further points matter. Even the best post-hoc HT-ESN stayed behind GARCH-t (2.525), so better selection alone would not have closed the gap. And the robustness pattern from Section 5.1 shows up again on the test period: the α = 1 curve lies below the α = 2 curve at 13 of 15 gains.

![Figure 6](outputs/figures/fig6_posthoc_test_vs_gain.png)

*Figure 6. Post-hoc check. Test NLL of the HT-ESN at each gain, with the ridge still chosen on validation. Open circles mark the gains that validation picked. This figure was not used to choose any model.*

### 5.5 What training does to heavy-tailed weights

Table 6 looks inside the trained tanh RNNs. Training kept heavy tails heavy: the Hill estimate of the tail index of the recurrent weights moved from 0.98 to 1.20 for α = 1, from 1.59 to 1.66 for α = 1.5, and stayed at 6.0 for α = 2. Training also stretched the tails of PyTorch's default uniform weights (the Hill estimate fell from about 38 to about 10), a small echo of the heavy-tailed weight spectra that Martin and Mahoney found in trained deep networks [34], though they stayed far lighter than the alpha-stable ones. On average, training moved every network toward the edge of chaos (in 23 of the 25 runs): the largest Lyapunov exponent, measured along the training data, rose toward zero from below, for example from −0.48 to −0.15 for RNN-t and from −0.46 to −0.19 for HT-RNN-t with α = 1. The networks started at g\*(64, α) were already close to zero for α = 2 (−0.066), while the heavier-tailed ones started further below it. That matches the reservoir sweep, where inputs moved the transition much further from the input-free prediction for heavier tails (from 0.19 to about 1.0 for α = 1, against 0.71 to about 1.2 for α = 2).

*Table 6. Recurrent-weight diagnostics of the trained tanh RNNs (mean over 5 seeds).*

| Model | Recurrent gain | Lyapunov exp. at init | after training | Weight tail index at init | after training | Best epoch |
|---|---|---|---|---|---|---|
| RNN-N | PyTorch default | -0.479 ± 0.058 | -0.137 ± 0.052 | 37.86 | 10.11 | 19.6 |
| RNN-t | PyTorch default | -0.479 ± 0.058 | -0.147 ± 0.047 | 37.86 | 10.68 | 21.8 |
| HT-RNN-t a=2.0 | 0.714 | -0.066 ± 0.046 | -0.041 ± 0.024 | 5.99 | 6.00 | 8.6 |
| HT-RNN-t a=1.5 | 0.456 | -0.252 ± 0.097 | -0.168 ± 0.061 | 1.59 | 1.66 | 11.4 |
| HT-RNN-t a=1.0 | 0.236 | -0.462 ± 0.174 | -0.190 ± 0.075 | 0.98 | 1.20 | 15.2 |

### 5.6 Point forecasts and the random-walk lesson (RQ3)

None of the models could predict the size or the direction of tomorrow's move. Every model's MAE sits between 2.388% and 2.393%. The "no change" forecast, which is exactly what EWMA-N uses as its center, scores 2.393%, and no model beats it significantly (all Diebold-Mariano p-values are at least 0.09). Measured on prices, every model has a mean absolute percentage error of about 2.39%. The hit rates tell the same story. The stock rose on 52.95% of test days, and the models that always predict a small positive drift (RW-t and GARCH-t) score essentially that, 0.530. No network did better; the HT-ESNs, at about 0.50, did worse than simply predicting "up" every day. The top panel of Figure 5 shows the illusion that fools so many stock-prediction demos: the median forecast hugs the actual price, but only because it is yesterday's price nudged by a tiny amount. This matches the efficient-markets view [22], the out-of-sample evidence in [23], and Taleb's warnings about point forecasts and binary calls under fat tails [5], [13].

### 5.7 Looking ahead from the last day of data

The last close in the data was $162.85 on Friday 13 November 2026, after a fall of 31.9% from $239.24 on 6 October. For the next trading day (Monday 16 November), GARCH-t gave a median of $163.03, a 90% range of $155.36 to $171.08 and a 1% VaR of −8.2%. The neural networks reacted much more strongly to the recent sell-off: the HT-ESN with α = 1.5 gave a median of $163.12, a 90% range of $150.95 to $176.28 and a 1% VaR of −13.4%, and LSTM-t gave $163.07 with a range of $150.82 to $176.32. All models put the chance of an up day between 50% and 52%.

Figure 7 simulates 5,000 paths over the next 20 trading days by feeding each simulated day back into the model. After 20 days the HT-ESN gives a median of $166.54 with a 5% to 95% range of $130.95 to $209.10, and GARCH-t gives $166.99 with $133.80 to $209.56. Both put the chance of finishing above $162.85 at about 57% to 58%, which reflects the small positive drift in the training data, not a view on NVIDIA. The honest summary of these forecasts is their width: over roughly a month, a fall of about 20% and a rise of about 28% sit at the two edges of the central 90% range.

![Figure 7](outputs/figures/fig7_forecast_fan.png)

*Figure 7. Simulated price paths for the 20 trading days after 13 November 2026 (HT-ESN with α = 1.5 on the left, GARCH-t on the right).*

## 6. Discussion

**What carried over from neuroscience.** The clearest transfer is the robustness result of [7]. In a reservoir driven by real returns, heavier-tailed weights made the transition to chaos slower and made forecast quality less sensitive to the gain, on the validation period and, in a post-hoc check, mostly on the test period too. Above the transition, heavier tails also gave lower-dimensional activity, as [7] reports. Training preserved heavy tails, and it pushed the tanh RNNs toward the edge of chaos (in 23 of 25 runs), which fits the old idea that useful recurrent computation tends to happen there [32].

**What did not carry over.** Heavier tails never produced a measurably better forecaster. The best reachable score was the same for every α, and on the test period the differences were small and not significant. We also saw no generalization benefit of the kind reported in [8]: within each model family, the gap between training and test log scores differed by less than 0.01 across α. That study used a very different training method (optimal transport with Dale's principle) and very different tasks, so this is not a contradiction, only a non-replication in a new setting. One reading of all this is that the useful signal in daily returns, mostly a slow and low-dimensional volatility level, is simple enough that any reasonable network can represent it, so the fine structure of the wiring hardly matters.

**What mattered most.** The choices that finance and Taleb's work point to [4], [5] mattered more than the wiring: forecasting a distribution instead of a point, using a fat-tailed output, scoring with proper scoring rules and tail tests, and comparing with a strong classical baseline. The Gaussian-output RNN looked fine on validation and then produced almost twice the expected number of 1% VaR breaches on the test period. The LSTM was the only model to beat GARCH-t significantly, but its margin was small (0.014 in log score) and it was slightly too cautious at the 1% level.

**A practical use for heavy tails.** If tuning time is short, an alpha-stable reservoir is a cheap way to make the gain less critical. That is a real but modest benefit, not a forecasting edge.

## 7. Limitations

1. **One stock, one split.** NVIDIA was chosen with hindsight as a famous success story, so the results may not generalize to other stocks, other markets or other periods.
2. **Frozen parameters.** All models were fitted once on 2005 to 2019 and not refitted during the almost five-year test period. A rolling refit, as practitioners use, could change the ranking, especially for the HT-ESN.
3. **Short validation window.** Model selection rested on 505 days, and Section 5.4 shows it pointed the HT-ESN to the wrong regime.
4. **Limited inputs.** Models see only close-to-close returns. Intraday ranges, trading volume, market-wide returns or implied volatility could improve volatility forecasts.
5. **Simple output.** The Student-t is symmetric and its tail parameter is constant. A skewed or time-varying tail could fit better.
6. **Narrow biology.** Heavy tails were applied only to the recurrent matrix. We did not use Dale's principle, log-normal weights, the optimal-transport training of [8] or the modular structure discussed in [9].
7. **Small searches.** The LSTM and RNNs were not tuned beyond early stopping, and the reservoir's input scale, bias scale and leak were fixed by a small pilot.
8. **Testing caveats.** Diebold-Mariano tests on seed-averaged losses ignore the uncertainty of model selection, and we made many comparisons without correcting for multiple testing. The p-values are best read as rough guides.
9. **No trading.** We evaluate forecasts only. No trading rule, transaction costs or portfolio results are studied.
10. **Data.** Yahoo's adjusted prices are revised when dividends or splits occur, so a fresh download will differ slightly from the snapshot.

## 8. Conclusion

We tested an idea from neuroscience on a problem from finance: recurrent networks with heavy-tailed, alpha-stable connection strengths, used to forecast the fat-tailed daily returns of NVIDIA. The neuroscience held up on its own terms. Heavier tails slowed the transition to chaos, compressed the activity above it, and made the network less sensitive to its gain. The financial picture did not change. Heavy-tailed wiring gave no significant improvement in log scores or Value-at-Risk accuracy over Gaussian wiring, no model beat the random walk on point forecasts, and the biggest gains came from the choices finance already recommends: forecast distributions, use fat-tailed likelihoods, and compare honestly with GARCH. For students, the most transferable lesson may be the evaluation itself. A model that looks brilliant on a price chart can be useless, a model that beats the benchmark on validation can lose to it on test, and under fat tails even a large average improvement can be hard to tell apart from luck.

## Use of AI tools and intended use

AI tools and software were used substantially throughout this work: in the literature search, in writing and testing the code, and in drafting and editing this note. Every number reported here was taken from the output files that the code produces, but the work has not been independently reviewed and may still contain errors. Please treat the results with caution.

This note is not investment advice. It is not intended for academic publication, and the code is not meant to be deployed in live or quantitative trading. Its aims are narrower: to share early results from a relatively new combination of ideas, heavy-tailed neural networks and fat-tailed financial data; to start a discussion about where this approach helps and where it falls short; and to offer a working proof of concept that students, researchers and practitioners can study, reproduce and extend, whether for learning or as a starting point for their own research into trading applications.

## References

[1] B. Mandelbrot, "The variation of certain speculative prices," *J. Bus.*, vol. 36, no. 4, pp. 394–419, 1963.

[2] E. F. Fama, "The behavior of stock-market prices," *J. Bus.*, vol. 38, no. 1, pp. 34–105, 1965.

[3] R. Cont, "Empirical properties of asset returns: Stylized facts and statistical issues," *Quant. Finance*, vol. 1, no. 2, pp. 223–236, 2001.

[4] N. N. Taleb, *Statistical Consequences of Fat Tails: Real World Preasymptotics, Epistemology, and Applications*. STEM Academic Press, 2020. [Online]. Available: <https://arxiv.org/abs/2001.10488>

[5] N. N. Taleb, Y. Bar-Yam, and P. Cirillo, "On single point forecasts for fat-tailed variables," *Int. J. Forecast.*, vol. 38, no. 2, pp. 413–422, 2022, doi: 10.1016/j.ijforecast.2020.08.008.

[6] Ł. Kuśmierz, S. Ogawa, and T. Toyoizumi, "Edge of chaos and avalanches in neural networks with heavy-tailed synaptic weight distribution," *Phys. Rev. Lett.*, vol. 125, no. 2, Art. no. 028101, 2020.

[7] E. Y. Xie, S. Mihalas, and Ł. Kuśmierz, "Slow transition to low-dimensional chaos in heavy-tailed recurrent neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2025. [Online]. Available: <https://arxiv.org/abs/2505.09816>. An extended abstract appeared at the Symmetry and Geometry in Neural Representations workshop, 2025.

[8] Z. Jiao, X. He, and S. Zhou, "Biologically plausible heavy-tailed connectivity enhances generalizations on cognitive tasks in recurrent neural networks," poster, *Int. Conf. Mach. Learn. (ICML)*, 2026. [Online]. Available: <https://icml.cc/virtual/2026/poster/66256>

[9] Ł. Kuśmierz, "How synaptic heavy tails and modularity shape chaotic activity in randomly connected neural networks," presentation slides, Allen Institute, Seattle, WA, USA, Jan. 27, 2026.

[10] P. Gopikrishnan, V. Plerou, L. A. N. Amaral, M. Meyer, and H. E. Stanley, "Scaling of the distribution of fluctuations of financial market indices," *Phys. Rev. E*, vol. 60, no. 5, pp. 5305–5316, 1999.

[11] Z. Ding, C. W. J. Granger, and R. F. Engle, "A long memory property of stock market returns and a new model," *J. Empir. Finance*, vol. 1, no. 1, pp. 83–106, 1993.

[12] N. N. Taleb, "How much data do you need? An operational, pre-asymptotic metric for fat-tailedness," *Int. J. Forecast.*, vol. 35, no. 2, pp. 677–686, 2019.

[13] N. N. Taleb, "On the statistical differences between binary forecasts and real-world payoffs," *Int. J. Forecast.*, vol. 36, no. 4, pp. 1228–1240, 2020.

[14] R. F. Engle, "Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation," *Econometrica*, vol. 50, no. 4, pp. 987–1007, 1982.

[15] T. Bollerslev, "Generalized autoregressive conditional heteroskedasticity," *J. Econometrics*, vol. 31, no. 3, pp. 307–327, 1986.

[16] T. Bollerslev, "A conditionally heteroskedastic time series model for speculative prices and rates of return," *Rev. Econ. Stat.*, vol. 69, no. 3, pp. 542–547, 1987.

[17] J.P. Morgan and Reuters, *RiskMetrics: Technical Document*, 4th ed. New York, NY, USA: J.P. Morgan, 1996.

[18] P. H. Kupiec, "Techniques for verifying the accuracy of risk measurement models," *J. Derivatives*, vol. 3, no. 2, pp. 73–84, 1995.

[19] P. F. Christoffersen, "Evaluating interval forecasts," *Int. Econ. Rev.*, vol. 39, no. 4, pp. 841–862, 1998.

[20] T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and estimation," *J. Amer. Statist. Assoc.*, vol. 102, no. 477, pp. 359–378, 2007.

[21] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Stat.*, vol. 13, no. 3, pp. 253–263, 1995.

[22] E. F. Fama, "Efficient capital markets: A review of theory and empirical work," *J. Finance*, vol. 25, no. 2, pp. 383–417, 1970.

[23] I. Welch and A. Goyal, "A comprehensive look at the empirical performance of equity premium prediction," *Rev. Financ. Stud.*, vol. 21, no. 4, pp. 1455–1508, 2008.

[24] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997.

[25] T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," *Eur. J. Oper. Res.*, vol. 270, no. 2, pp. 654–669, 2018.

[26] D. Salinas, V. Flunkert, J. Gasthaus, and T. Januschowski, "DeepAR: Probabilistic forecasting with autoregressive recurrent networks," *Int. J. Forecast.*, vol. 36, no. 3, pp. 1181–1191, 2020.

[27] J. Michańków, "Forecasting probability distributions of financial returns with deep neural networks," arXiv:2508.18921, 2025.

[28] H. Jaeger, "The 'echo state' approach to analysing and training recurrent neural networks," German National Research Center for Information Technology (GMD), Sankt Augustin, Germany, GMD Rep. 148, 2001.

[29] M. Lukoševičius and H. Jaeger, "Reservoir computing approaches to recurrent neural network training," *Comput. Sci. Rev.*, vol. 3, no. 3, pp. 127–149, 2009.

[30] M. Fičura, "Forecasting stock market realized variance with echo state neural networks," *Eur. Financ. Account. J.*, vol. 12, no. 3, pp. 145–155, 2017, doi: 10.18267/j.efaj.193.

[31] H. Sompolinsky, A. Crisanti, and H. J. Sommers, "Chaos in random neural networks," *Phys. Rev. Lett.*, vol. 61, no. 3, pp. 259–262, 1988.

[32] N. Bertschinger and T. Natschläger, "Real-time computation at the edge of chaos in recurrent neural networks," *Neural Comput.*, vol. 16, no. 7, pp. 1413–1436, 2004.

[33] A. Wardak and P. Gong, "Extended Anderson criticality in heavy-tailed neural networks," *Phys. Rev. Lett.*, vol. 129, no. 4, Art. no. 048103, 2022.

[34] C. H. Martin and M. W. Mahoney, "Implicit self-regularization in deep neural networks: Evidence from random matrix theory and implications for learning," *J. Mach. Learn. Res.*, vol. 22, no. 165, pp. 1–73, 2021.

[35] R. Aroussi, "yfinance: Download market data from Yahoo! Finance's API," GitHub repository. [Online]. Available: <https://github.com/ranaroussi/yfinance>

[36] eshaanmattoo, "us_stocks: Open historical US stock market dataset," GitHub repository, commit 7122318, Nov. 2026. [Online]. Available: <https://github.com/eshaanmattoo/us_stocks>

[37] B. M. Hill, "A simple general approach to inference about the tail of a distribution," *Ann. Statist.*, vol. 3, no. 5, pp. 1163–1174, 1975.

[38] P. Embrechts, C. Klüppelberg, and T. Mikosch, *Modelling Extremal Events for Insurance and Finance*. Berlin, Germany: Springer, 1997.

[39] J. M. Chambers, C. L. Mallows, and B. W. Stuck, "A method for simulating stable random variables," *J. Amer. Statist. Assoc.*, vol. 71, no. 354, pp. 340–344, 1976.

[40] Allen Institute, "HeavyRNN_public: Code for 'Slow transition to low-dimensional chaos in heavy-tailed recurrent neural networks'," GitHub repository. [Online]. Available: <https://github.com/AllenInstitute/HeavyRNN_public>

[41] G. Benettin, L. Galgani, A. Giorgilli, and J.-M. Strelcyn, "Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 1: Theory," *Meccanica*, vol. 15, no. 1, pp. 9–20, 1980.

[42] R. Vogt, M. Puelma Touzel, E. Shlizerman, and G. Lajoie, "On Lyapunov exponents for RNNs: Understanding information propagation using dynamical systems tools," *Front. Appl. Math. Stat.*, vol. 8, Art. no. 818799, 2022.

[43] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Adv. Neural Inf. Process. Syst.*, vol. 32, 2019, pp. 8024–8035.

[44] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.

[45] K. Sheppard, "arch: Autoregressive conditional heteroskedasticity models in Python," version 9.0.0, GitHub repository. [Online]. Available: <https://github.com/bashtage/arch>

[46] L. Molgedey, J. Schuchhardt, and H. G. Schuster, "Suppressing chaos in neural networks by noise," *Phys. Rev. Lett.*, vol. 69, no. 26, p. 3717, 1992.

## Appendix A. Reproducing the results

```bash
pip install -r requirements.txt
python heavy_rnn_finance.py run --config config.yaml     # about 13 minutes on 2 CPU cores
pytest -q                                                # 36 tests, about 10 seconds
```

All tables and figures in this note come from the files in `outputs/`, which the command above regenerates. Exact numbers can differ slightly on other hardware or library versions because floating-point arithmetic in PyTorch and L-BFGS is not bit-for-bit identical across platforms.

## Appendix B. Settings

| Setting | Value |
|---|---|
| Data | NVDA daily adjusted close, 2004-01-02 to 2026-11-13 |
| Inputs | $r_t$ and $\lvert r_t \rvert$, scaled by training median and 1.4826 × MAD |
| HT-ESN | 300 units, α ∈ {1, 1.5, 2}, 15 gains from 0.05 to 10, input scale 0.5, bias scale 0.2, no leak |
| HT-ESN readout | Student-t, ridge λ ∈ {0.01, 0.1, 1, 10}, L-BFGS (200 iterations), 5 reservoirs per setting |
| Trained RNNs | 64 hidden units, 60-day window, Adam, learning rate 0.001, batch 128, clip 1.0, ≤150 epochs, patience 15, 5 seeds |
| HT-RNN init | alpha-stable recurrent weights at g = g\*(64, α) |
| GARCH-t | GARCH(1,1), constant mean, standardized Student-t shocks, fit on training returns |
| EWMA | decay 0.94, zero mean, normal |
| VaR levels | 1% and 5%; central interval 90% |
| Forecast fan | 20 trading days, 5,000 simulated paths |
