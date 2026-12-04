# Predicting Russian air and drone strikes in Ukraine

**UCL MSc dissertation, awarded a distinction.** Data Science and Public Policy, 2026. Supervised by Prof. Stephen Hansen.

**The question.** Do machine-learning models beat additive models (linear regression and its relatives) at predicting Russian air and drone strikes on Ukrainian communities a day ahead?

**The answer.** It depends on what you ask. Ask *which* communities will be struck tomorrow, and boosted trees win: a daily watch list of 100 communities caught 86% of the communities struck on an average day in 2025, against 81% for a logit benchmark, and 81% against 79% in the 2026 lock box. Ask *how many* strikes a community will take, and plain linear regression wins at every horizon in both years. Machine learning improves one target and replaces no additive model outright.

## What I built

A daily panel of 1,471 Ukrainian communities (hromadas) over 1,591 days, 24 February 2022 to 3 July 2026: 2.3 million community-days and 100 features. Seven sources feed it: ACLED strike records (I wrote to ACLED and got full, unlagged access), ISW and VIINA frontline maps, NASA FIRMS satellite fire detections re-dated from UTC to Kyiv time, ERA5 weather, OpenStreetMap infrastructure, WorldPop population and the KSE Institute's local data hub. I lag every feature that changes over time by a day, so no model sees the future.

Fourteen models predict two targets, whether a community is struck and how many strikes it takes, at horizons of one, seven and thirty days: OLS, ridge, lasso, principal-component and partial-least-squares regression, a spline GLM with a group lasso, a single tree, boosted trees (xgboost), a random forest (ranger), a neural network (PyTorch) and two ensembles, against pooled and fixed-effect logits.

I fixed the rules before any model ran: every tuning grid, four evaluation splits, and 2026 as a lock box, scored once at the end. The models train on February 2022 to February 2025, tune on the rest of 2025, and score once on January to July 2026.

I judged them by out-of-sample R² for counts, precision-recall AUC and daily top-K coverage for occurrence, and Diebold–Mariano tests with Newey–West errors and week-block bootstraps for the gaps between models. The work runs to about 16,000 lines of R Markdown and Python.

## Results

**Table 1. Boosted trees put more of tomorrow's struck communities on a 100-community watch list than the logit benchmark, in both years.** Share of struck communities that were on the day's list, averaged over days. 2025: 456,010 community-days, 3.0% struck. 2026 lock box: 270,664 community-days, 4.2% struck.

| Model | 2025 | 2026 lock box |
|---|---|---|
| Logit (benchmark) | 81.4% | 78.5% |
| OLS | 85.7% | 80.2% |
| Boosted trees | 86.0% | 81.1% |
| Neural network | 85.7% | 80.9% |
| Rank ensemble | 86.0% | 81.0% |

The gap between the rank ensemble and the logit at 100 communities is 4.6 points in 2025 (95% bootstrap interval 4.1 to 5.0; Diebold–Mariano t = 19.4) and 2.5 points in 2026 (2.0 to 3.1; t = 8.6). Boosted trees alone match the ensemble.

**Table 2. Linear regression predicts how many strikes land better than any machine-learning model, at every horizon.** Out-of-sample R² against the training mean, predictions cut off at zero.

| Model | Next day, 2025 | Next 30 days, 2025 | Next day, 2026 | Next 30 days, 2026 |
|---|---|---|---|---|
| OLS | 0.630 | 0.886 | 0.704 | 0.935 |
| Boosted trees | 0.605 | 0.826 | 0.701 | 0.933 |
| Random forest | 0.584 | 0.748 | 0.692 | 0.905 |
| Neural network | 0.485 | 0.591 | 0.615 | 0.802 |

**Why the two targets split.** Strike history carries almost everything. The boosted trees put 98.7% of their split gain on the three in-community strike-history windows (Figure 1), and the lasso's largest coefficient is sixty-nine times the largest outside that block. Whether a strike lands is a threshold question: the single tree's first two splits on the 30-day window already sort 97% of community-days into a group struck 0.2% of the time and 0.6% of community-days into a group struck 64% of the time, and trees find thresholds. How many strikes land is a level that the same features track in a straight line, so flexibility buys nothing and costs variance.

![Where the boosted trees find their split gain](figures/fig_gbrt_gain_strike_history.png)

*Figure 1. Share of the boosted trees' split gain by feature, next-day occurrence model. The strike-history block takes 98.7% of the total.*

![Actual and predicted weekly strikes, 2025 and 2026](figures/fig_weekly_lockbox_count.png)

*Figure 2. Weekly strikes over all of Ukraine, actual and predicted by the ten count models. Every model under-predicts the escalation, and the neural network runs about a quarter low in both years.*

**Where every model is blind.** On community-days with no strike in the previous 30 days (87% of days, 5% of strikes), every model's precision-recall AUC falls to about 0.01, four times a base rate of 0.2% but four times almost nothing. Models built on history forecast continuation, not outbreak. That is the problem the next piece of work should solve.

## What is here, and what is not

`results/` holds the tables behind the dissertation as CSV files, and `figures/` holds nine figures. Everything here is an aggregate: a model's score over a year, a test statistic, or a weekly total over all of Ukraine.

The data, the per-community predictions and the notebooks that read them are not here. ACLED's terms of use forbid redistributing its data, whole or in part, and the panel and the prediction files are built row by row from it. The dissertation is under examination; I can share the full text and code on request once UCL releases the mark.

| File | What it shows |
|---|---|
| `results/occurrence_2025_validation.csv`, `results/occurrence_2026_lockbox.csv` | Every model on tomorrow's occurrence: PR-AUC, ROC-AUC, top-50/100/250 coverage, R². |
| `results/counts_r2_2025_validation.csv`, `results/counts_r2_2026_lockbox.csv` | Every model on counts: R² at one, seven and thirty days. |
| `results/watchlist_gap_2025_validation.csv`, `results/watchlist_gap_2026_lockbox.csv` | Ensemble minus logit coverage at K = 50, 100, 250, with bootstrap intervals and DM t. |
| `results/splits_2025_validation.csv`, `results/splits_2026_lockbox.csv` | The occurrence comparison inside the four pre-registered splits (overall, deep rear, hard cases, never occupied). |
| `results/dm_tests_*.csv` | Pairwise Diebold–Mariano t-statistics, row model minus column model; a negative entry means the row model's errors are smaller. |
| `results/ensemble_leave_one_out_2025_validation.csv` | R² of the equal-weight ensemble with each model removed in turn. |
| `results/nn_seed_sensitivity_2025.csv` | The neural network refit under five seeds: counts move 0.40 to 0.50, occurrence 0.450 to 0.458. |
| `figures/` | Lasso coefficients, spline response curves, the tree's first splits, boosted-tree gain shares, weekly strikes and monthly rolling R² across both years. |

## Sources

ACLED (2026), Data on Ukraine, [acleddata.com](https://acleddata.com); Institute for the Study of War control-of-terrain maps and VIINA 2.0 (Zhukov and Ayers, 2023); NASA FIRMS; ERA5 (Hersbach et al., 2020) via the Open-Meteo historical weather API; OpenStreetMap; WorldPop (2020); KSE Institute (2026), KSE-Loc-Data-Hub. Aggregate numbers derived from ACLED are shown under ACLED's Terms of Use; cite ACLED if you reuse them.

Ahmed Elamin · [linkedin.com/in/ahmedelamin04](https://linkedin.com/in/ahmedelamin04)
