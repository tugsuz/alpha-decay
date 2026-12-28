# Alpha Decay: the half-life of a market edge

How fast does a published equity anomaly stop working once it is public, and can anyone
tell in real time which published signals will keep paying?

**Paper:** <https://tugsuz.github.io/alpha-decay/> ([PDF](https://tugsuz.github.io/alpha-decay/alpha-decay.pdf)).
Source in [`paper/alpha-decay.qmd`](paper/alpha-decay.qmd); every number in it is computed
when the page is rendered, from the two public Chen and Zimmermann files or from result
files written by the scripts here.

## Results

**Decay.** Across the 189 usable signals in the Chen and Zimmermann universe (1926 to 2024),
the mean monthly long-short return falls from 0.603% inside the publishing paper's own
sample to 0.329% after publication, a 45% decline. The median signal loses 53%. McLean
and Pontiff (2016) reported 58% on 97 anomalies; this is that number recomputed on a
universe twice the size and a decade more data.

![Each dot is one signal: the distribution of mean returns shifts down from the paper's own sample to the years after publication](output/anim_decay.gif)

![three-window decay](output/fig02_decay.png)

**What the design does not identify.** A panel regression with signal fixed effects and
date-clustered standard errors gives a post-publication coefficient of -0.272%/month
(t = -5.1) and a post-sample coefficient of -0.145 (t = -1.9). The difference between
them, which is the part of the decline that arrives with publication itself, is
-0.127 with t = -1.7. A Sun-Abraham event study, which compares each signal only with
signals not yet published in the same month, puts the post-publication change against
the five years before publication at +0.05%/month (t = 0.4), with the last decade of
data dropping out because the universe has no never-published signal to serve as a
control. The design does not separate the arbitrage channel from the selection channel
in this universe, and the paper says so.

![event time around publication](output/fig02_sunabraham.png)

**Validation.** Two signals were rebuilt from security-level CRSP data and scored month by
month against the published series. Size reproduces to within 0.002%/month (correlation
0.992). Momentum reproduces in shape and comes in 12% light, inside sampling error
(t = -1.8), with the whole gap sitting in about sixty momentum-crash months. No screen
variants were tried. The comparison also caught a signal-definition error that
correlation could not: forming momentum on months t-11 to t instead of t-12 to t-1 pulls
short-term reversal in and removes the premium, while the correlation with the published
series stays at 0.97.

**Forecasting in real time.** Standing in each month from 1995 to 2024 and knowing only
the signals published by then, a model is asked to predict each published signal's
return next month. A linear regression reaches an out-of-sample R² of 0.84% against a
zero forecast and gradient boosted trees 0.88%; the difference is not distinguishable
from zero, a small neural network does worse, and none of the models beats the signal's
own historical mean by a margin that a Diebold-Mariano test can see. Almost all of the
predictive content is in the signal's own return history; months since publication adds
nothing once that history is in the model. Holding every published signal with equal
weight earns a Sharpe ratio of 1.31; ranking by own historical mean and holding the top
fifth earns 1.36; ranking by model forecasts raises the mean return and doubles the
volatility.

![return against time since publication](output/fig05_decay.png)

**Stock-level forecasts with and without look-ahead.** The same question on individual
stocks, on the Jensen, Kelly and Pedersen US panel with 153 published characteristics as
features and test years 1995 to 2024. Every model (Huber regression, elastic net, PCR,
PLS, boosted trees with two losses, networks with one to three layers) is fitted twice:
on the characteristics whose paper had appeared before the test year, and on all of them,
which is the usual setup and contains look-ahead. The full set is ahead of the public set
in every model, every row set and every portfolio: by 0.03 to 0.19 points of out-of-sample
R² on all rows and by about 0.01 of rank IC. In the value-weighted Huber book the net
Sharpe ratio is 0.70 against 0.36, and that difference has a Ledoit-Wolf t-statistic of
2.9; the gap clears t = 2 in every book for the linear models and in none for the trees.
Costs are half the CRSP closing quoted spread, which exists for 99 percent of test
stock-months; Corwin-Schultz fills the rest and is reported as a bound, since its mega-cap
median is ten times the quoted one. The equal-weighted books earn gross Sharpe ratios of
up to 3.4 by putting most of their trading in micro and nano caps, and net 0.1 to 0.8. In
event time around each characteristic's publication, the first-pass regression put two of
ten post coefficients above |t| = 2, both for the linear model's importance; with the
Sun-Abraham estimator none of ten does, and the first-pass numbers turn out to rest on
the characteristics that were already public in 1995 and on the test years after 2015,
comparisons a cohort-robust estimator cannot make. A model refit each year does not
detectably change how much it leans on a characteristic when its paper appears. Two design decisions (dropping rows
without a CRSP return, and the cost series) were made from diagnostics before any model
was scored, and the paper says so.

![Huber model around publication](output/fig07_decomposition.png)

A later project, [Too good to trade](https://github.com/tugsuz/too-good-to-trade), looks for
look-ahead in the backtest of a language model.

## Data

Two public files from the Chen and Zimmermann Open Source Asset Pricing dataset
(<https://www.openassetpricing.com>, Data tab), placed in `data/`:

    data/PredictorLSretWide.csv   monthly long-short returns, one column per signal
    data/SignalDoc.csv            one row per signal: acronym, journal, year, sample dates

Release used: October 2025, v2.0.0. Most series run through December 2024; the
option-implied-volatility predictors end in December 2022. `data/` is gitignored because
the files are not redistributable. No WRDS subscription is needed for the decay results
or the forecasting section.

The CRSP rebuild uses CRSP monthly stock data in the CIZ layout (`crsp.msf_v2`,
`crsp.stocknames_v2`) and the Fama-French factors, pulled from WRDS by `03_crsp_pull.py`
into parquet files that are not committed. Three things in the CIZ layout change the
answer: delisting returns are already inside `mthret`, so merging `stkDelists` on top
double-counts them; the share-code and exchange-code screen is replaced by eight fields;
and `mthcap` should be used in place of `abs(prc) * shrout`.

## Running it

```bash
python 02_decay_panel.py        # three-window decay, panel regression, Sun-Abraham event study; under a minute
python 10_decay_animation.py    # the moving dot plot at the top of the page, from the three-window table
python 05_ml_panel.py           # the forecasting section; about ten minutes
python 05_ml_panel.py figures   # redraw its figures from the saved outputs

python 06_jkp_pull.py --check   # stock level: columns and a one-month profile of the JKP panel (WRDS)
python 06_jkp_pull.py           # the US stock-month panel, one parquet a year
python 09_spreads.py            # monthly closing quoted spreads from the CRSP daily file (WRDS)
python 07_stage1_models.py --robust --crsp-only   # stock-level forecasts, public against full; about a day
python 08_stage1_eventtime.py   # what the model uses, in event time around publication

python 03_crsp_pull.py          # CRSP monthly panel from WRDS, by decade, restartable
python 04_build_anomalies.py    # rebuild Size and Mom12m, score them against Chen and Zimmermann

./paper/publish.sh              # render the paper and copy it into docs/
```

`01_first_figure.py inspect` prints what the two input files contain, which is the
first thing to run after a new data release; `01_first_figure.py figure` plots one
anomaly with its publication date marked.

Needs Python 3 with pandas, numpy, matplotlib and scikit-learn; the stock-level scripts
also need pyarrow, lightgbm and torch. The WRDS scripts need the `wrds` package and a WRDS
account; the username is read from the `WRDS_USERNAME`
environment variable (`06_jkp_pull.py` stops with a message if it is unset, `03_crsp_pull.py`
prompts), the password from `~/.pgpass`, and no credential is written to any file here. The paper needs Quarto with
Jupyter, and a TeX installation for the PDF. `quarto render paper/alpha-decay.qmd
--profile course` renders the paper without the forecasting section.

Outputs in `output/` that the paper reads are committed: the three-window table, the
rebuild comparisons and the forecasting results of both panels, so the page can be rebuilt
without a WRDS subscription and without refitting the models. Every committed stock-level
file is an aggregate (R² and IC by model and year, portfolio returns by month, spreads by
size group, importance by characteristic and year); the stock-month forecasts stay in
`data/`, which is not committed.

## Method notes

Signals the original authors classify as placebos are excluded; a signal must have at
least 24 monthly observations in every window; returns are equal-weighted across signals;
the event date is the publication year in `SignalDoc.csv`, which makes the estimated
post-publication decline a lower bound if traders act on working papers. The
cluster-robust covariance is written out in numpy, and so are the two-way clustered
covariance and the Sun-Abraham estimator in `event_study.py`, which both the decay script
and the stock-level event-time script import. In the forecasting section a signal
enters only in years after its publication year, hyperparameters are chosen on the last
eight years of each training sample, and every setting tried is in
`output/ml_tuning.csv`. In the stock-level section the fitting target is clipped at the
0.1 and 99.9 percentiles of the training returns and only rows with a CRSP return enter,
a decision made from `output/stage1_target.csv` before any model was scored; forecasts are
scored on raw returns and the R² is reported on three row sets.

## License

The code is MIT licensed. The Chen and Zimmermann files are distributed by their authors
on their own terms and are not redistributed here. The CRSP-derived series in `output/`
are aggregated results, not the underlying data.

## References

Chen, A. Y. and T. Zimmermann (2022), "Open Source Cross-Sectional Asset Pricing",
*Critical Finance Review* 11(2), 207-264.

Gu, S., B. Kelly and D. Xiu (2020), "Empirical Asset Pricing via Machine Learning",
*Review of Financial Studies* 33(5), 2223-2273.

Jensen, T. I., B. Kelly and L. H. Pedersen (2023), "Is There a Replication Crisis in
Finance?", *Journal of Finance* 78(5), 2465-2518.

McLean, R. D. and J. Pontiff (2016), "Does Academic Research Destroy Stock Return
Predictability?", *Journal of Finance* 71(1), 5-32.
