---
title: Comparing Models
description: Tests, confidence sets, rank uncertainty and how to read them
---

A difference in MAE between two models is not yet a finding. `EvaluationReport` has five methods that say whether it is one, built on a study of what these tests do on a large set of stored forecasts (including pairs of seeds of one model, where every "difference" is a false alarm).

| Method | Question |
|--------|----------|
| [`leaderboard()`](#leaderboard) | How do the models line up, and how far is each from the benchmark? |
| [`tests()`](#testing-against-a-benchmark) | Which models differ from the benchmark, after correcting for testing several? |
| [`mcs()`](#model-confidence-set) | Which models can the data not tell from the best one? |
| [`ranks()`](#ranking-uncertainty) | How decisive is the ranking? |
| [`compare()`](#two-models) | What do we know about these two models? |

The same numbers can go into `summary()` and the `by_*()` tables through [`DMEvaluator`](/epftoolbox2/evaluators/dm/) and [`MCSEvaluator`](/epftoolbox2/evaluators/mcs/), and so into the exporters.

## The rules they share

- **Common keys.** A forecast is identified by `(run_date, target_date, hour, horizon)`. Each comparison uses the keys its models all hold, with a finite prediction and actual, and nothing else. In `tests()`, `compare()` and `leaderboard()` that is per pair, so a model with missing forecasts leaves the other pairs alone. In `mcs()` and `ranks()` the whole set of models is the comparison, so it is the keys all of them hold.
- **Every table prints n.** `n_days` and `n_forecasts` are the days and forecasts behind each row. Start with `report.forecast_counts()` to see what each model produced.
- **Daily loss.** The tests run on the mean absolute error of each (run date, horizon) over the periods that exist on those keys, so DST days work as they are. `df.attrs["partial_days"]` counts the days with only part of their periods in common, with a warning: `n_days` counts them like whole ones, the test weighs every day the same, and the ratio every forecast.
- **Horizons.** `tests()` has one set of rows per horizon. `horizon="all"` averages the daily losses of all horizons per run date, which is also what the other methods do by default (`horizon=2` picks one). Such a comparison is tested [by run date and by target day](#pooled-horizons).
- **Two-sided at 5 %.** A positive statistic means the model is better than the benchmark.
- **Fixed seeds.** Same data, same numbers. The seed is a parameter of every method that resamples.
- **One frequency.** Results at different frequencies raise `ValueError`: period 5 of an hourly model and of a 15-minute model are different times of the day. A daily run (`freq="1D"`) is compared with an hourly model through `report.aggregate()`, see [Daily runs](/epftoolbox2/model-pipeline/results/#daily-runs).

## Pooled horizons

With several horizons in one comparison (`horizon="all"`, `summary()`, and `mcs()`, `ranks()`, `compare()` and `leaderboard()` by default), a run
date's loss is the mean over its horizons, and one target day is forecast from several run dates: issued every day at horizons 1 to 7,
two neighbouring run dates share six of their seven target days. Most of an error belongs to its target day (the price nobody foresaw), so
those losses are strongly autocorrelated, 0.8 from one run date to the next, which a Newey-West lag of 5 or blocks of a week don't
cover. The default test and bootstraps are therefore made twice, on the losses by run date and on the same errors grouped by target
day, and the more cautious answer counts:

- `statistic` and `p_value` are those of the grouping with the larger variance, and `mde` is the larger one.
- The interval of the ratio, and the rank interval of `ranks()`, cover both. `p_best` is from the grouping that is less sure of the first model.
- A model is in the confidence set if either grouping keeps it: its p-value is the larger of the two.

The means are the same either way: MAEs, ratios and ranks don't depend on the grouping, and `n_days` counts run dates.
`tests()` (per horizon label), `mcs()`, `ranks()`, `compare()` and `leaderboard()` have the number of target days in
`df.attrs["target_days"]` when they were used; `summary()` and the `by_*` tables don't say. `verdict` and the sets need 30 target days
too, and models that share one target day only (every group of `by_day()`) have no test, whatever the number of run dates.

How often equally accurate models are called different, in % of 2,000 simulated years of daily issues (1,500 for the interval and the set).
Where there are two numbers, the first is with the run dates alone:

| 365 run dates | DM test at 5 % | 95 % interval without 1 | 90 % set drops one of three |
| --- | --- | --- | --- |
| Horizon 1 | 4.9 | 5.5 | 11.0 |
| Horizons 1-2 | 5.8 → 5.1 | 6.6 → 5.4 | 13.3 → 11.0 |
| Horizons 1-3 | 6.9 → 4.9 | 7.1 → 5.9 | 15.9 → 12.3 |
| Horizons 1-7 | 12.9 → 5.1 | 11.7 → 5.7 | 21.5 → 11.9 |
| Horizons 1 and 7 | 16.5 → 5.0 | 14.2 → 5.5 | 21.7 → 11.3 |
| Horizons 1-14 | 23.6 → 4.9 | 21.1 → 5.7 | 31.1 → 11.6 |
| Horizons 1-7, errors autocorrelated over days | 9.2 → 6.8 | 9.3 → 6.9 | 18.2 → 14.6 |
| Horizons 1-7, errors half the target day's, half the run date's | 7.1 → 6.6 | 7.0 → 6.3 | 14.0 → 13.7 |

The last two rows are where it is not exact. An error that belongs to the run date (a model that got that day's inputs wrong at every horizon)
is what the run dates see and the target days miss, and with much of both kinds the larger of the two variances is a little small: 9 % for
the DM test at horizons 1-14. On half a year (182 run dates) such cases reach 8 to 9 % at horizons 1-7, where one horizon has 5 to 9 %.

Pooling adds little evidence when the errors are the target day's: seven forecasts of a day are not seven days. A model whose own error is
8 % smaller was found by the DM test in 34 % of the years at horizons 1-7 and in 33 % at horizon 1; the 49 % of the run dates alone came with
the false alarms above.

A comparison whose issues share no target day (one horizon, or Fridays at horizons 1 to 7) is tested once, by run date. A setting given by hand
is used as it is, by run date alone: a `lag` for the test and `mde`, a `block` for the interval, the set and the ranks. Each leaves the other at
its default, so give both or neither. `variance="plain"` and `p_plain` allow for no dependence, as epftoolbox does, and pooled horizons are
where that costs most: in the simulation of horizons 1-7 they called equally accurate models different 45 % of the time. Read them for one
horizon only.

## Exact clones

Two models with the same predictions on the keys compared, bit for bit, are one model to a test. An `AverageEnsemble` with `top=1`
is a clone of what it chose as a matter of course, so these tables take clones as they are, and `df.attrs["clones"]` holds their groups: per
horizon in `tests()`, per evaluator in `summary()` (when it has a `DMEvaluator` or an `MCSEvaluator`), and one list in the others.

- **A Holm family holds distinct tests.** In `tests()`, `leaderboard()` and `DMEvaluator` the keys compared are each model's with the
  benchmark. Two models are one hypothesis when their slices against the benchmark, the keys they share with it and their predictions
  there, are the same. They count once in `m` and share a `p_holm`, so adding a `top=1` ensemble can't change a verdict about another
  model. Models that differ only where the benchmark has no forecast are one test; a gap on a key the benchmark has makes two, on
  different forecasts.
- **A model that repeats the benchmark tests nothing.** Whatever else it lacks, if its predictions on the keys it shares with the benchmark
  are the benchmark's, its row reads `ratio` 1, `p_value` 1, `no difference`, and it doesn't count in `m`: the benchmark less one day
  says as little as the benchmark.
- **A confidence set and a ranking are made without the extra copies.** `mcs()`, `MCSEvaluator` and `ranks()` compare on the keys of the
  whole set, read clones there, and give each twin the result of the model they are, so their numbers for the other models are what they
  would be without the clone. Twins share a rank, the next model has the next rank, and their chance of being best isn't split between
  them. A confidence set takes 3 models with clones counted once: fewer gives NaN with a warning, whatever the number of names.

Models with the same losses and other predictions, one always as far above the actual as the other is below, are not clones: `mcs()` raises
and `ranks()` warns, as they did.

## Vintage classes

A model that reads a series whose archive holds the latest revision is scored on values written after its issue day. Two models that
read one series with different [classes](/epftoolbox2/model-pipeline/information-set/#vintage-classes), one its day-ahead snapshot and
one its latest revision, say, are not compared like for like. `tests()`, `compare()`, `leaderboard()` and a table with a
`DMEvaluator` column warn then, and say which in `df.attrs["vintages"]`: series, model, class. `tests()` and the DM column compare
each model with the benchmark, `compare()` its two models and `leaderboard()` all of them. Only declared classes count, so a rule
without one never warns, and a table of models that agree is what it was, attributes included.

## Test length

One test year resolves differences of about 5 % of the MAE. Gaps of 1–2 % need about 2,700 days, so with one year most small gaps will read `no difference`, and that is the right answer. The `mde` column gives the minimum detectable effect for each pair: the difference (as a share of the benchmark's MAE) this test length would detect with 80 % power.

| Length | What happens |
|--------|--------------|
| span below 365 | A note in `df.attrs["note"]` |
| span below 182 | Also a warning |
| `n_days` below 30 | Also no `verdict` and no confidence sets (`in_90`, ...): the normal approximation of the test rejects a true null 9 % of the time at 30 days and 35 % at 3 |
| `n_days` (or the target days of [pooled horizons](#pooled-horizons), if fewer) up to one block (7) | Also no interval and no rank uncertainty: one block covers all the days, so every resample is the same |

The **span** is the calendar days from the first run date to the last, both counted: it says whether the seasons are in. `n_days` counts
the days with forecasts, and the verdict, the bootstrap intervals and the Newey-West lag read it. With a forecast on every day the two
are equal and the messages are as they were. A run that issues on some weekdays only (`issue_days=`, see
[Some weekdays only](/epftoolbox2/model-pipeline/time-and-calendars/#some-weekdays-only)) has more span than days: 104 Fridays are
`n_days` 104 over a span of 722 days, so there is no note and no warning, and the default lag is 4. A run of every day with holes warns a
little less for the same reason. When the two differ the message gives both: "rests on 30 days of forecasts over 204 calendar days".

## Testing against a benchmark

```python
report.tests(benchmark="OLS")
#    model benchmark  horizon  n_days  n_forecasts    mae  mae_benchmark  ratio  ci_low  ci_high  statistic  p_value  p_holm  m    mde        verdict
# 0  Lasso       OLS        1     365         8760  24.81          26.02  0.954   0.921    0.986       2.90   0.0037  0.0074  2  0.052         better
# 1   Mean       OLS        1     365         8760  25.77          26.02  0.990   0.958    1.024       0.61   0.5440  0.5440  2  0.050  no difference
```

- **`ratio`** is `mae / mae_benchmark` on the pair's forecasts, with a 95 % bootstrap interval in blocks of 7 issue days: a week of a run of every day, seven weeks of a run on Fridays (`block` counts observations, as `n_days` does). Read this first: how large is the difference, and how well is it known?
- **`p_value`** is the DM test on the daily loss with a Newey-West variance (lag 5 at 365 days). On pairs of seeds of one model it rejected 7.5 % of the time at one horizon, near the nominal 5 %; see [Pooled horizons](#pooled-horizons) for `horizon="all"`. `variance="plain"` reproduces the tables of epftoolbox.
- **`p_holm`** corrects for testing `m` models against one reference, and **`verdict`** reads it at 5 %. In the study the correction turned 12 "better than LEAR" into 8. Holm runs within a horizon; testing several horizons is one more family of tests to keep in mind. `verdict` stays empty when the test and the ratio point in opposite directions, which takes days of very different lengths.
- **`mde`** is measured with the Newey-West variance whichever `variance` the test uses, so it does not move with that choice.
- `benchmark` defaults to the one of the report's `DMEvaluator`. The same comparison on another benchmark is one more call.

### Per-hour DM is a heatmap

```python
report.tests(benchmark="OLS", by="hour")
```

One row per (model, horizon, hour), without `p_holm` and `verdict`, and with a note in `df.attrs["descriptive"]`. Use it to see where in the day two models differ, never to say that one is better: on pairs of seeds of one model, per-hour tests with Holm over the hours flagged a difference 37 % of the time. Seeds of a network differ persistently in hour-specific errors, which cancels out in the daily loss.

## Model confidence set

```python
report.mcs()
#     model  n_days  n_forecasts    mae  ratio_to_best  p_value  in_90  in_75
# 0   Lasso     365         8760  24.81          1.000    1.000   True   True
# 1    Mean     365         8760  25.77          1.039    0.170   True  False
# 2     OLS     365         8760  26.02          1.049    0.012  False  False
```

The set of models the data cannot tell from the best: `in_90` is the 90 % set and `in_75` the 75 % set. It takes at least 3 models, counting [exact clones](#exact-clones) once. Use it when there is no natural reference, and read the width of the set: several members means the data does not pick a winner.

Since the whole set is the comparison, one model with few forecasts cuts the sample of all. `df.attrs` holds `n_days`, `n_forecasts` and `limited_by`, the models that lack forecasts the others have, with how many. Leave such a model out with `models=[...]`.

## Ranking uncertainty

```python
report.ranks()
#     model  n_days  n_forecasts    mae  rank  p_best  rank_low  rank_high
# 0   Lasso     365         8760  24.81     1   0.610         1          2
# 1    Mean     365         8760  25.77     2   0.300         1          3
# 2     OLS     365         8760  26.02     3   0.090         2          3
```

`p_best` is the share of bootstrap samples of days in which a model has the lowest MAE, and `rank_low`, `rank_high` a 90 % interval of its rank. In the study the best single model's `p_best` was only 0.50–0.65, so a first place in a table is a weaker claim than it looks. As in `mcs()`, it runs on the keys all the models hold, and `models=[...]` chooses the set.

## Two models

```python
report.compare("Lasso", "OLS")
#        a    b  horizon  n_days  n_forecasts  mae_a  mae_b  ratio  ci_low  ci_high  statistic  p_plain   p_hac  hours_a_better  hours_b_better  hours_tested    mde
# 0  Lasso  OLS        1     365         8760  24.81  26.02  0.954   0.921    0.986       2.90   0.0041  0.0037               4               0            24  0.052
```

One row. `ratio` is `mae_a / mae_b`, so below 1 means `a` is better, and a positive `statistic` says the same. `p_plain` and `p_hac` are the DM p-values with the two variances. `hours_a_better` and `hours_b_better` count the hours where a per-hour DM (plain variance, Holm over the hours) rejects: descriptive, see above.

## Leaderboard

```python
report.leaderboard(benchmark="OLS")
#    model  n_forecasts    MAE  n_days  n_common  ratio  ci_low  ci_high  p_value  p_holm
# 0  Lasso         8760  24.81     365      8760  0.954   0.921    0.986   0.0037  0.0074
# 1   Mean         8760  25.77     365      8760  0.990   0.958    1.024   0.5440  0.5440
# 2    OLS         8760  26.02     365      8760  1.000     NaN      NaN      NaN     NaN
```

One row per model, sorted by MAE. `n_forecasts` and `MAE` are the model's own, and `n_days`, `n_common` and the rest are on the forecasts it shares with the benchmark. When the models have different forecast sets (even of the same size) the MAE column compares different samples: a warning says so, and `ratio` is the column to read. Without a benchmark (none given, no `DMEvaluator`) it has only `model`, `n_forecasts`, `MAE` and `n_days`.

## Slices and daily values

Does the ranking hold in winter, on spike days, or for the daily maximum? The same machinery answers on a slice of the data:

```python
by_quarter = report.by_quarter()            # model, year, quarter, forecasts, then every evaluator's columns
by_price_level = report.by_price_level()    # negative, normal and spike prices
daily_max = report.aggregate("1D", agg="max")
daily_tests = daily_max.tests(benchmark="OLS")
daily_ranks = daily_max.ranks()
```

- The breakdown tables (`by_quarter()`, `by_day()`, `by_price_level()`) run every evaluator inside each group, on the keys the models share there. With a `DMEvaluator` or an `MCSEvaluator` in the pipeline they print `DM n_days`, `DM n_forecasts` and the rest like `by_year()` does. A group is short, so `verdict` and `in MCS` stay empty below 30 days. See [Working with Results](/epftoolbox2/model-pipeline/results/#breakdowns-by-quarter-day-and-price-level).
- `aggregate()` gives a report on which the five methods above work as they do on hours: the loss is the error of the daily value, and `n_days` counts run dates (a day has one period, which is a whole day, so nothing is flagged as partial). Only whole days count, each model on its own, and the days a model loses are in `forecast_counts()` of the new report. `tests(by="hour")` raises, since a day has no hours. See [Daily aggregates](/epftoolbox2/model-pipeline/results/#daily-aggregates).
- `report.join(other)` puts the models of two runs in one report, so that these methods can compare them. Results at different frequencies cannot be joined, for the reason given under One frequency.

## Which one to report

1. `report.forecast_counts()`: did every model produce what it should?
2. `report.leaderboard(benchmark=...)` for the overview, with one reference that means something (a weekly naive, LEAR).
3. `report.tests(benchmark=...)` for the claims, with their intervals and `m`.
4. `report.mcs()` and `report.ranks()` when several models are close.
5. `report.tests(by="hour")` and `report.by_hour()` to understand them, not to prove anything.
