---
title: Working with Results
description: Using EvaluationReport to analyze model performance
---

The `ModelPipeline.run()` method returns an `EvaluationReport` object with various analysis methods.

## EvaluationReport Methods

```python
report = pipeline.run(...)

# Overall summary per model (with the number of forecasts each metric is based on)
summary = report.summary()

# Planned vs produced forecasts per model, and why tasks gave no forecast
counts = report.forecast_counts()

# What each ensemble chose on validation, per test period served (empty without any that chooses)
choices = report.choices()

# Breakdown by hour of day
by_hour = report.by_hour()

# Breakdown by forecast horizon
by_horizon = report.by_horizon()

# Combined hour × horizon
by_hour_horizon = report.by_hour_horizon()

# Breakdown by year
by_year = report.by_year()

# Combined year × horizon
by_year_horizon = report.by_year_horizon()

# Combined issue-day weekday × horizon, and target-day weekday × horizon
by_run_weekday_horizon = report.by_run_weekday_horizon()
by_target_weekday_horizon = report.by_target_weekday_horizon()

# Calendar quarter of the target date (with the year), target date, and price level of the actual price
by_quarter = report.by_quarter()
by_day = report.by_day()
by_price_level = report.by_price_level()

# Daily maximum, minimum, mean or spread of the forecasts, as a report of its own
daily_max = report.aggregate("1D", agg="max")

# The models of two reports (say, of two runs) in one report
joined = report.join(other_report)

# Iterate (model_name, DataFrame of per-forecast run_date/target_date/hour/horizon/day_in_test/actual/prediction)
for model_name, details in report.iter_details():
    ...

# summary() plus the by_*() breakdowns up to the weekday ones, computed in one pass over the results (what the
# exporters use; the quarter, day and price-level tables are not among them)
sheets = report.compute_all()  # {"summary": ..., "hour": ..., ..., "target_weekday_horizon": ...}

# Is a difference real? Each model against a benchmark, the confidence set, rank uncertainty, a pair, an overview
tests = report.tests(benchmark="OLS")
confidence_set = report.mcs()
ranks = report.ranks()
pair = report.compare("Lasso", "OLS")
board = report.leaderboard(benchmark="OLS")
```

The last five are explained on [Comparing Models](/epftoolbox2/model-pipeline/comparing-models/), the quarter, day and price-level tables, `aggregate()` and `join()` below.

An evaluator may write several columns (`DM ratio`, `DM p`, ...). They appear in `summary()` and every `by_*()` table like any other column, and the exporters write them.

## Example Output

```python
print(report.summary())
#    model  forecasts      MAE
# 0    OLS      5038  26.0199
# 1  Lasso      5038  28.1098

print(report.forecast_counts())
#    model  planned  produced  missing  missing_test_predictors
# 0    OLS     5040      5038        2                        2
# 1  Lasso     5040      5038        2                        2

print(report.by_horizon())
#    model  horizon  forecasts      MAE
# 0    OLS        1        720  18.5432
# 1    OLS        2        720  22.1234
# 2    OLS        7        718  35.4567
```

Every `by_*()` table has the `forecasts` column of `summary()`, after the group keys: [how many forecasts each model has in each group](#forecasts-per-group).

## Forecast counts

A task (period × horizon × run day) that cannot give a forecast is skipped and counted, never dropped silently. `report.forecast_counts()` has one row per model with `planned`, `produced`, `missing` and one column per skip reason. A slot the clock doesn't have, on the issue day or the target day, is [not planned](/epftoolbox2/model-pipeline/time-and-calendars/#what-is-planned), so it is none of these:

| Reason | Meaning |
|---|---|
| `missing_test_predictors` | A predictor is NaN on the issue day's row |
| `missing_test_row` | The issue day has no row for that period (a gap in the data) |
| `member_missing` | An [ensemble](/epftoolbox2/model-pipeline/ensembles/) only: a member it averages has no finite prediction for that key |
| `too_few_rows` | The training window has [no row dated inside it](/epftoolbox2/model-pipeline/time-and-calendars/#which-rows-a-forecast-reads) |
| `no_matching_days` | A [`train_on="matching"` list](/epftoolbox2/model-pipeline/predictor-functions/#training-only-on-the-days-with-the-same-list): no past day in the window got this list |
| `no_finite_training_rows` | Every training row has a NaN predictor or target |
| `fit_error` | The model raised `ValueError` (scikit-learn does this on degenerate input, and a neural or foundation model whose own output isn't finite) |
| `non_finite_forecast` | The forecast is NaN or infinite: a diverged fit, an overflow mapping it back to the target's units, a mean of members +inf and -inf, an ensemble's mean that overflows. `bounds` doesn't make it a forecast. `detail` holds the value |
| `check_failed` | With [checks before export](/epftoolbox2/model-pipeline/checks/): a forecast of a target day that failed one; `detail` says which |

A shortfall is logged as a warning when the model runs, and a model that produces nothing raises. Any other exception inside a task stops the run (results already written to `save_dir` are kept, so a rerun resumes).

Models are only comparable on the forecasts they all produced: check that `produced` agrees before comparing metrics.

## Forecasts per group

`summary()` and every `by_*()` table (`by_hour`, `by_horizon`, `by_hour_horizon`, `by_year`, `by_year_horizon`, `by_run_weekday_horizon`,
`by_target_weekday_horizon`, `by_quarter`, `by_day`, `by_price_level`) have a `forecasts` column: the model's own number of forecasts
in that group, `model, <group columns>, forecasts, <metrics>`. A model with no forecast in a group has no row there, and the counts of a
model add up to its `summary()` count (`by_price_level` leaves out the forecasts without a finite actual price, which `df.attrs["no_level"]`
counts). A NaN or infinite prediction is no forecast, so it is in no count here: it is `missing` in `forecast_counts()`, as
`non_finite_forecast`, also in results written before runs skipped it and in records you pass in yourself. A forecast whose actual is NaN
(a target not published yet) is counted, as in `summary()`, and MAE and RMSE skip it. A relative metric (`rMAE`) or a test rests on the keys the model shares with its benchmark inside the group, with a finite
prediction and actual on both sides.

Models do not always have the same forecasts. A model that skips keys, or a `NaiveModel(known_only=True)` whose source is not published yet on
some issue days, has fewer in some groups than a model with every key, and its MAE there is on another sample:

```python
print(report.by_horizon())  # a TSO benchmark and an OLS model over 56 issue days; horizons 1 to 6 left out here
#    model  horizon  forecasts     MAE
# ...
# 12   TSO        7         24  1472.9
# 13   OLS        7         56  1180.4
# UserWarning: The models have different numbers of forecasts in 4 of 7 groups by horizon, so their metrics there
# are on different samples (widest gap at horizon=7: TSO: 24, OLS: 56). ...
```

When the models of a group have different counts, the table warns once, naming how many groups differ and the one with the widest gap
(`horizon=7: TSO: 24, OLS: 56`), and `df.attrs["unequal_counts"]` lists those groups as tuples of their key values (`[(4,), (5,), (6,), (7,)]` here). A model
with no row in a group counts 0, so a model that lacks a whole horizon is a difference too. Tables whose models have the same counts
everywhere don't warn and get no attribute. Equal counts do not prove equal keys, or the same number of finite values: for those, read `forecast_counts()` and the
`n_forecasts` columns of [the comparison tables](/epftoolbox2/model-pipeline/comparing-models/). `summary()` warns too: when the models don't hold the same forecast keys (equal counts of different keys count as different, and so does a forecast with no finite prediction) it names each model's count (of many models, the ten with the fewest), since its `MAE` and `RMSE` columns then compare different samples. Its numbers stay each model's own; compare on common keys with `leaderboard()` or `compare()`.

## Inputs not known at the issue time

`report.availability()` lists what a run with an issue time could not vouch for: every predictor whose rule puts it after the
issue time and every column without a rule, per model, with its periods and horizons. It is empty, with the same columns, when
there is nothing to list. See [Information Set](/epftoolbox2/model-pipeline/information-set/#what-warn-lists).

```python
report.availability()  # model, predictor, role, status, list, periods, horizons, rule, known, issued, note
```

## Vintage classes of the inputs

`report.vintages()` lists the [class](/epftoolbox2/model-pipeline/information-set/#vintage-classes) of every input of every model:
what the archive it was read from holds, by its rule. `series` is the column the rule is for (`price` for `price_d-1`), `class` is
`snapshot`, `row_stamp`, `last_write_stamp`, `latest_revision` or `unknown` (a rule without one; a column's rules over time give theirs, each once, joined by commas), and `ctx` says whether a predictor
function read the column through `ctx`. An ensemble's rows are its models'. It is empty, with the same columns, when no input has a
class or the run had no information set. A report built from `save_dir` reads them from the manifests.

```python
report.vintages()  # model, predictor, series, class, ctx
```

## Breakdowns by quarter, day and price level

```python
by_quarter = report.by_quarter()
by_day = report.by_day()
by_price_level = report.by_price_level()
by_price_level = report.by_price_level(spike=250)  # your own spike threshold, in EUR/MWh

print(report.by_quarter())
#    model  year  quarter  forecasts       MAE      rMAE
# 0    OLS  2023        1       2136  6.3279  1.0000
# 1  Lasso  2023        1       2126  4.7142  0.7458
# 2    OLS  2023        2       2184  6.2534  1.0000

print(report.by_price_level())
#    model price_level  forecasts      MAE      rMAE
# 0    OLS    negative         25   5.3657  1.0000
# 1  Lasso    negative         25   4.8619  0.9061
# 2    OLS      normal       8647   6.2718  1.0000
# 3  Lasso      normal       8606   4.8062  0.7671
# 4    OLS       spike         88   6.0166  1.0000
# 5  Lasso       spike         88   4.8244  0.8018
```

They are cut like `by_year()`: each model's forecasts are split into groups, and every evaluator runs on a group alone. A relative metric (`rMAE`) or a test (`DM ...`, `MCS ...`) therefore compares the models on the forecasts they share inside the group, and prints its own `n_days` and `n_forecasts`. Like every `by_*()` table they have a [`forecasts` column](#forecasts-per-group), the model's own number of forecasts in the group: in the example Lasso lacks 10 forecasts in the first quarter and `rMAE` is taken without them. A group is short by nature, so the tests say nothing below 30 days (`DM verdict` and `in MCS` stay empty). They are not in `compute_all()`, so the exporters do not write them.

| Method | Groups | Columns |
|---|---|---|
| `by_quarter()` | The calendar quarter of the **target date**, with its year | `year`, `quarter` |
| `by_day()` | The target date. All horizons that forecast it are in its group, so a group holds one run date per horizon and the tests have little to run on | `target_date` |
| `by_price_level(spike=None)` | `negative` (actual price below 0), `spike` (at or above the threshold), `normal` (the rest) | `price_level` |
| `by_column(column, bins=None)` | The value of a column of the source data at the forecast's target row (a 0/1 flag), or the interval of `bins` it falls in | the column's name |

**Price levels come from the actual price alone.** A prediction never decides which group a forecast is in, so a model that misses a spike is scored on it, not excused. A forecast is in exactly one group; one without a finite actual price is in none. The spike threshold is `min(300, 99th percentile)` of the actual prices (the definition of the evaluation-protocol study, which gives about 88 spike hours a year), taken once from the actuals of all the models together, with each period (target date and hour) counted once however many horizons forecast it. It is the same number for every model, so the groups are the same periods for all of them. `df.attrs` holds `spike_threshold`, `spike_rule` and `spike_quantile` (the 99th percentile, NaN when `spike` is given), and `no_level`: the forecasts per model that are in no group for lack of a finite actual, which are the difference between the groups and `summary()`. `spike` replaces the rule with a price you choose; it must be positive, and a negative price is never a spike.

### By a column of the source data

```python
daylight = report.by_column("is_night")                           # 0/1 flag: the row of 0 is the daylight MAE
by_price = report.by_column("price", bins=[-float("inf"), 0, 50, float("inf")])  # [-inf, 0), [0, 50), [50, inf)
```

`by_column()` groups each forecast by the value of a column of the report's `source_data` (the frame the run read) at its target
row. The row is found by the forecast's target date and period, the way [`CsvExporter(extra_columns=)`](/epftoolbox2/exporters/csv/)
joins, so the source must be at the results' frequency, and on the day clocks fall back the repeated hour takes its second row, the
one a run forecasts from. The value is read from the data, never from a forecast, so the groups are the same rows for every model.
With `bins` (a list of increasing edges, each interval closed on the left) a numeric column is cut into intervals. A forecast with no
value there (NaN, no source row, outside the bins) is in no group; `df.attrs["no_value"]` counts them per model, so the groups add up
to `summary()`. A report from `aggregate()` has no source data, so call it on the report you aggregated. When the results know their time zone (a run's do), the source's index must be in it, the zone of the frame the run read even when it has no name (a fixed offset): a source in UTC would put each forecast on another hour's row, so it raises, as `CsvExporter(extra_columns=)` does.

## Daily aggregates

```python
daily_max = report.aggregate("1D", agg="max")  # "max", "min", "mean" or "spread" (maximum minus minimum)
peak = report.aggregate("1D", agg="peak")      # mean over 08:00-19:59; "offpeak" over the rest of the day
peak_7_19 = report.aggregate("1D", agg="peak", peak_hours=(7, 19))

print(daily_max.summary())
#    model  forecasts      MAE    rMAE
# 0    OLS        365  8.1879  1.0000
# 1  Lasso        324  6.0205  0.7390

print(daily_max.forecast_counts())
#    model  planned  produced  missing  incomplete_day
# 0    OLS      365       365        0               0
# 1  Lasso      365       324       41              41
```

`aggregate()` turns hourly or 15-minute forecasts into forecasts of a daily quantity: for each (run date, target date, horizon) the prediction and the actual are each reduced by `agg` over the periods of the day. The result is a new `EvaluationReport` with `hour` 0 and frequency `"1D"` and the evaluators of the first report, so `summary()`, `by_*()`, `tests()`, `mcs()`, `ranks()`, `compare()` and `leaderboard()` score the daily maximum (or minimum, mean, spread) the same way as they score hours.

- **Only whole days count.** A day is whole when it has all its periods with a finite prediction and actual. With the data's time zone, which a report of a run or of its files has, all its periods are those its clock has ([the table of switch days](/epftoolbox2/model-pipeline/time-and-calendars/#daily-aggregates-on-a-switch-day)), wherever the clock skips. Without one it is judged by the period ids and not by how many there are, with the rule `EconomicEvaluator` uses for a battery's day: 23, 24 or 25 hours (92, 96 or 100 quarter-hours), a 23-hour day lacking the hour it skips (between 01:00 and 04:00) and a 25-hour day having ids 0-24. A day of 24 forecasts that are not the hours 0-23 is not a day, and ids 0-22 count as a 23-hour day only on a Sunday, when clocks change.
- **Against the clock.** A report of a run, or from its files, knows the data's time zone, and a day with fewer finite periods than its clock has is dropped: [the table of switch days](/epftoolbox2/model-pipeline/time-and-calendars/#daily-aggregates-on-a-switch-day) says what that does. So a model that lacks 02:00 on an ordinary Tuesday is not aggregated over 23 hours while another is aggregated over 24, which would score them against different actuals on one key. The forecasts issued on the spring switch day lack the hour it skipped, whatever day they are for, so each of their days is dropped. The ambiguous 02:00 of the autumn switch day has a record but no actual price, and takes the day out for every model.
- **Without a zone**, for records passed as plain lists, the periods of a target date are every period that any model has a record for, at any horizon. A period that no model has at any horizon is taken at its word, because that is how a clock change looks in the ids: the day after the spring switch, from the switch day alone, is then aggregated over its 23 forecast hours.
- **Each model on its own days.** A model that lacks a period loses that day for itself and for nobody else. The comparison tables then use the days the models share and print how many.
- **Dropped days are counted.** They are in `forecast_counts()` of the new report as `missing` and under `incomplete_day`, and a warning names the models. `planned` there is the number of days with any forecast of the model; days without a single forecast are in the `forecast_counts()` of the report you aggregated. As in the example, models can then have different numbers of forecasts, so compare them with `rMAE` or `tests()`, which use the common days, and not with the raw `MAE` column.
- **Peak and offpeak blocks.** `agg="peak"` is the mean over the periods of `peak_hours` (local hours, the end left out: `(8, 20)`, the default, is 08:00 to 19:59, the window of the resolution and renewables studies), and `"offpeak"` over the rest of the day. A block counts when every period of it the day has (by its clock, or without a zone the periods any model has on that date) is there with a finite prediction and actual. So the peak of both switch days counts, the offpeak of the spring day counts over the hours its clock has, and the offpeak of the autumn day is dropped for its repeated hour; a model that lacks 09:00 loses its peak of that day, not its offpeak. Dropped days are counted as for the other aggregates. A block is read by the local hour of each period id, so a day whose ids aren't the clock's is dropped too: without a zone, a 25-hour day numbered through (0-24) and a Sunday numbered 0-22, where the ids after the switch are an hour off. With a zone, records of slots the clock doesn't have (a 23-hour day numbered 0-22, whose id 2 the reader leaves out) make `agg="peak"`, `"offpeak"` and `aggregate("1h")` raise, as `report.refs[name].off_the_clock()` counts them. Period ids beyond the results' frequency (quarter-hours 0-95 in records without `freq`, read as hours) raise `ValueError`.
- **What differs from an hourly report.** `tests(by="hour")` raises (a day has no hours), and the `hours_*` columns of `compare()` are NaN. `EconomicEvaluator` is left out with a warning, since a schedule needs the periods of a day, and so is [`ScaledMAEEvaluator`](/epftoolbox2/evaluators/scaled-mae/), which reads the source data. The new report has no `source_data`, and `day_in_test` counts days from the first issue day, as in the report you aggregated (the window's in a run with validation), and from the earliest run date for result lists. It is a daily report, so it cannot be joined to an hourly one.

## Hourly aggregates, shape and the error split

For 15-minute results, three views say where the error is: in the level of the hours, or in the shape within them.

```python
hourly = report.aggregate("1h", agg="mean")  # MAE of the hourly means
print(hourly.summary())
print(hourly.forecast_counts())              # model, planned, produced, missing, incomplete_hour

print(report.error_split())  # two models of the resolution study, DE_LU, April to October 2026
#       model  days  forecasts        mse   level    hour  quarter
# 0   B24_dyn   191      18336  2004.5267  0.3747  0.5582   0.0670
# 1  B24_flat   191      18336  2130.2448  0.3523  0.5252   0.1225
```

- **`aggregate("1h", agg=...)`** takes 15-minute results only and reduces the four quarter-hours of each hour by `agg` (`"mean"`, or
  `"max"`, `"min"`, `"spread"`). An hour counts when all four quarter-hours are there with a finite prediction and actual: the
  repeated autumn hour, which has no actual, is dropped, and the hour the spring switch skips is no hour of that day. Each model
  loses only its own hours; dropped hours are in the new report's `forecast_counts()` under `incomplete_hour`, with a warning. The new
  report has frequency `"1h"`, `hour` the local hour and the time zone of the first, so `aggregate("1D")` of it judges days by the
  clock again; the evaluators carry over (`EconomicEvaluator` then schedules hours) except `ScaledMAEEvaluator`. Without a zone (plain lists), `aggregate("1D")` of an hourly report that dropped hours raises: an autumn day without its 02:00 would look like a 23-hour spring day. Aggregate the quarter-hours to `"1D"` directly instead.
- **[`ShapeMAEEvaluator`](/epftoolbox2/evaluators/shape-mae/)** is the error of the shape within the hour: the mean of
  |(ŷ − ŷ̄) − (y − ȳ)| over the quarter-hours of whole hours, with ŷ̄ and ȳ the hour's means.
- **`error_split(period="1h")`** divides each model's mean squared error, on its whole non-switch days (finite quarter-hours exactly 0-95,
  on a date whose clock doesn't change), into three shares that add up to 1: `level`, the day's mean error squared; `hour`, each
  hour's mean error minus the day's; `quarter`, each quarter-hour's error minus its hour's. `days` and `forecasts` say what each row
  is on; models with different numbers of whole days warn (`df.attrs["unequal_days"]`).

These are the resolution study's MAEh, shape MAE and squared-error split; its R1 table is recomputed with them from the stored
forecasts on the [Resolution Study](/epftoolbox2/reproductions/resolution/#tier-s-the-published-tables-from-the-stored-forecasts) page.

## Joining reports

```python
joined = report.join(other_report)
```

`join()` returns a report with the models of both, for results of separate runs that are to be compared (a SLURM array, a model added later). The references to the results are kept as they are, and the evaluators are the ones of the report you call it on: if the other report has different ones, a warning says so, since the columns of its evaluators are lost and its models are scored by yours (an `rMAEEvaluator` with a base model is computed against the left report's base). It raises `ValueError` when a model name is in both reports, or when the results have different frequencies. Every table is computed on forecast keys, so a joined report gives the tables one report over all the models would, bit for bit.

## Daily runs

`pipeline.run(df_daily, ..., freq="1D")` fits one model per day on a frame with one row per local date at one time of day (see [Daily frames](/epftoolbox2/model-pipeline/time-and-calendars/#daily-frames)). Its records have `hour` 0 and `freq` `"1D"`, the shape `aggregate()` gives, so the report behaves like an aggregated one:

- `tests(by="hour")` raises (a day has no hours), and the `hours_*` columns of `compare()` are NaN.
- `aggregate()` raises, because the results are daily already.
- `join()` takes a report from `aggregate()`, so a daily model of a daily quantity and an hourly model's forecast of the same quantity are scored on the same keys and actuals, and `tests(benchmark=...)` compares them on their common days.
- `EconomicEvaluator` can't score a daily run: the pipeline raises before any model is run (see [Daily frames](/epftoolbox2/model-pipeline/time-and-calendars/#what-a-daily-run-cannot-do)).

```python
from epftoolbox2.models import OLSModel
from epftoolbox2.pipelines import ModelPipeline

predictors = ["load_d+{horizon}", "is_weekend_d+{horizon}"]
test = ("2024-03-01", "2024-03-31")
hourly = ModelPipeline().add_model(OLSModel(predictors, name="Hourly"))
daily = ModelPipeline().add_model(OLSModel(predictors, name="Daily"))

hourly_report = hourly.run(df, test=test, horizon=2)
# price_day_max is the daily maximum of the price, e.g. from DailyStatsTransformer
daily_report = daily.run(df.at_time("12:00"), test=test, target="price_day_max", horizon=2, freq="1D")
joined = hourly_report.aggregate(agg="max").join(daily_report)
print(joined.tests(benchmark="Hourly"))
```

## Accessing Raw Predictions

```python
# All predictions as a tidy DataFrame (no actuals needed, e.g. in forecast-only mode)
predictions = report.predictions()

print(predictions.head())
#      run_date target_date  hour  horizon  prediction model
# 0  2024-02-01  2024-02-02     0        1       45.23   OLS
```

## Order of results

A [predictor function of `ctx`](/epftoolbox2/model-pipeline/predictor-functions/#results) adds `predictor_list` to each record and `predictor_lists` to the model's ref, which says which list its forecasts used. A [`train_on="matching"` list](/epftoolbox2/model-pipeline/predictor-functions/#training-only-on-the-days-with-the-same-list) adds `training_days` and `matching_days` to its records, and `report.training_days()` sums them up per list. It is empty, with the same columns, without such a list. A model with [`refit`](/epftoolbox2/model-pipeline/time-and-calendars/#refitting-on-a-calendar) adds `refit_anchor` to its records, the ISO date of the fit each forecast used; models without it have no such key.

Workers write records as their tasks finish, so the order of the lines in a results file varies with the number of processes, scheduling and resuming. The report does not depend on it: each model's forecasts are evaluated in the order of their forecast key (`run_date`, `target_date`, `horizon`, `hour`), so the same results give the same metrics bit for bit (floating-point sums depend on the order of their terms). `iter_details()` lists a model's rows in that order, and `predictions()` is sorted by model, horizon, hour, then run date.

## Exporters that failed

`report.export_errors` lists the exporters of the pipeline that failed on this report, as (exporter, exception), such as
`("ExcelExporter('results.xlsx')", PermissionError(...))` for a workbook that is open in Excel. `run()` and `report()` run the others,
warn once and return the report, so no forecast is lost: close the file and export again. Until then, a file already at that path is an
earlier run's. The evaluators run as an exporter asks for its tables, so an evaluator that refuses them (a source column that doesn't fit
the results, say) fails the export too, and raises again from `report.summary()`.

A script that must stop when a table wasn't written checks the list itself: `run()` returns normally, and only the `epf` commands
exit with code 1.

```python
report = pipeline.run(data, test_start="2024-02-01", test_end="2024-03-01")
if report.export_errors:
    for exporter in pipeline.exporters:
        exporter.export(report)
```

## Reports from saved results

`ModelPipeline.report(save_dir, test_start=..., test_end=..., horizon=..., freq=...)` builds a report from the per-model JSONL files a previous run wrote to `save_dir` and runs the evaluators and exporters. Given neither `horizon` nor `horizons`, it plans what the manifests record (7 when there is no manifest), and raises if the models were run with different horizons. It reads only the records of the horizons it plans, so `horizon=3` of a horizon-7 run is horizons 1 to 3 alone, and `horizons=[3]` of a `[1, 3, 7]` run is horizon 3 (see [Some horizons only](/epftoolbox2/model-pipeline/time-and-calendars/#some-horizons-only)). Given no `issue_days`, it plans the weekdays the manifests record, and raises if the models were run on different ones; told `issue_days=[...]`, it reads only the records issued on those weekdays, so `report(issue_days=["friday"])` of a run of every day is its Fridays (see [Some weekdays only](/epftoolbox2/model-pipeline/time-and-calendars/#some-weekdays-only)). Given no `freq`, it reads the one the manifests record (without a manifest, the one the records carry, and records of several raise; `"1h"` if they carry none); models run at different frequencies raise `ValueError`, and so does a `freq` the manifests contradict, which would plan another number of periods a day than the runs did. `Workflow.report()` / `epf report` use it to merge the results of a SLURM array (see [Workflow](/epftoolbox2/workflow/overview/#slurm-arrays-one-model-or-a-block-per-task)).

If any model's file has fewer forecasts inside `test_start`..`test_end` than the [planned count](/epftoolbox2/model-pipeline/time-and-calendars/#what-is-planned) for that period, `horizon` (or `horizons`), `issue_days` and `freq`, in the zone its manifest records (an array task that failed or never ran, or forecasts skipped), `report()` warns, naming the models and their produced/planned/missing counts, and notes that metrics are then computed on different forecast sets for those models.

Results that may hold records [made with counted rows](/epftoolbox2/model-pipeline/time-and-calendars/#results-made-with-counted-rows) (no manifest, one without `training_cut`, or one that accepted such results) make `report()` warn every time, naming the models. A record of a slot the clock doesn't have is left out of every table and count, with a warning.

What the runs listed in `report.availability()` comes back from their manifests, whichever pipeline builds the report. So do the skip reasons in `forecast_counts()`, per window: a run that skipped forecasts records how many in its manifest when it finishes, and a resume, or a run naming one window, replaces that window's counts only. So what `missing` holds beyond the reasons is a task that crashed or never ran. The counts can't be split by day, so a report on part of a plain run's days has `missing` and no reasons.

After runs with validation, `report(save_dir, validation=..., test=..., horizon=..., freq=...)` takes what `run` was told and returns what `run` returns, with `report.validation`. Each window must be what the manifests record, and with no window at all the report is on every window they record. Results whose manifests record different windows raise `ValueError`. See [Validation and Test](/epftoolbox2/model-pipeline/validation-and-test/).

## Windows

The report of a run with validation is on the test window, and `report.validation` on the validation window. `report.window` says which one you hold, and every method keeps to it, so nothing of one window is reachable from the other. `forecast_counts()` of a validation report counts as `target_in_test` the forecasts left out because their target day is not before the first test issue day. `report.windows` holds the windows and segments of the run. A plain run's `report.window` is `"test"`, its `report.windows` is `None`, and its `report.validation` raises `ValueError`.
