---
title: Release Notes
description: What changed between releases, breaking changes first
---

Notes for changes that need something from you. The full list of changes of a release is in the commit log.

## Unreleased

### In short

#### Highlights

- **Live operation.** `ModelPipeline.forecast()` and `epf forecast`, `refit`, `mark-delivered`, `status`, `monitor` and `snapshot` issue one day into a live directory with revisions, stored fits (`ModelPipeline.refit()`), waits for late inputs, deadlines and exit codes a scheduler can act on, from a Workflow YAML with a `live:` section. `refit_from=` and `refit="once"` train once and keep the fit for a period.
- **Bounded refreshes and archives.** `DataPipeline.run(budget=, deadline=, timeout=, retries=, on_failure=)` with `last_refresh`; snapshot archives and `ArchiveSource` replay what the sources returned, when.
- **Leak checks.** The information set has three levels (`availability="none"`, `"warn"`, `"raise"`), vintage classes and rules over time, `verify` checks determinism, and `checks=ForecastChecks(...)` tests each day's forecasts before export.
- **More models.** `LEARModel` (and `LEARModel.lago()`), `RidgeModel`, `NaiveModel`, gradient-boosted trees (`LightGBMModel`, `XGBoostModel`, `CatBoostModel`), `ResidualModel`, `ShapeModel`, neural networks (`TorchModel`, `MLPHourlyModel`, `MLPDailyModel`), foundation models and the in-context `TabPFNModel` and `TabICLModel`, each family with an extra, a model card and a pre-flight for its weights.
- **Ensembles and search.** `AverageEnsemble` (also `top=` chosen on validation), `FallbackEnsemble`, `tune.BayesSearch` and `validation_every`.
- **Studies of many models.** The engine fits OLS, Ridge, LassoCV and LEAR from shared sums; Parquet results (`save_format="parquet"`, `epf results`); SLURM arrays with a block of models per task (`epf array`, `epf report`).
- **Windows and resolutions.** `validation=` with `test=` in one run, `horizons=`, `issue_days=`, `freq="1D"` and 15-minute runs; several zones in one run and `PooledModel`; `report.aggregate()`, `by_quarter()`, `by_day()`, `by_price_level()`, `by_column()` and `error_split()`.
- **New data.** `EcmwfForecastSource` (ECMWF forecasts as issued, to about 6 weeks ahead), `FuelSource` and `FuelCostTransformer` (gas, carbon, coal, oil and FX prices as known at the issue time), `PseSource`, `EnergyChartsSource`, `ForecastSource`, EXAA prices (`price_exaa`), `SolarGeometryTransformer`, `RollingStatsTransformer` and `PeriodStatsTransformer`; generation targets (`normalise_by`, `bounds`, `zero_when`).
- **Install.** `pip install 'epftoolbox2[all]'` and one extra per model family.

#### Breaking changes

- A target filled in place by an `ImputeTransformer` is never trained on or scored against, inside a gap too, and trailing gaps are filled: runs whose target or inputs have such gaps move.
- An unknown key in a Workflow or model pipeline YAML raises: correct the key the message names.
- Relative exporter and cache paths in a YAML follow the YAML's directory: write an absolute path to keep the old place.
- A Workflow YAML's inline `timezone`, `on_invalid` and `source_validators` are applied, where they were ignored.
- A one-off holiday is known only from its announcement, not before.
- Data that starts too late for a training window raises: start the data earlier or shorten the window.
- `EntsoeSource(price_exaa=True)` raises for `DE_AT_LU`: drop `price_exaa` for Germany before 2018-10-01.
- `run(forecast_only=True, save_dir=...)` raises (also in a Workflow YAML and `epf model`): drop `save_dir`, or use `ModelPipeline.forecast()`.
- `forecast_only`'s "today" is the issue zone's date when there is an information set: pass `test_start` and `test_end` to pin it.
- Results files hold skip records and every record ends with `status`, `list_hash`, `refit_anchor` and `revision`: a script reading the JSONL itself keeps the records with `status` `"ok"` or none.
- The built-in rules of `load_forecast_daily_min`/`_max`, `load_forecast` and `generation_*_forecast` follow each area's own week or day: nothing moves for CET zones; eastern zones get later availability.
- `training_window` must be an int of at least 1 or `"expanding"`: write the int.
- `ModelPipeline.report()` reads `freq` from the manifests and refuses one they contradict, and reads only the horizons it plans: pass what the runs had, or leave them out.
- Training rows are chosen by date, so results made before are refused on resume: use a new `save_dir`.
- A `weather_cutoff` rule is in UTC, even one built without a zone, and another zone raises: express the run's hour in UTC.
- A reversed test period raises `ValueError`.
- An issue time warns instead of raising (see Changed defaults): add `availability="raise"` to keep refusing.
- `report.mcs()` and `ranks()` treat exact clones as one model instead of raising or splitting.

#### Changed defaults

- `availability` is `"warn"` with an issue time or an information set (also in YAML and `epf model --issue-time`): set `"raise"` for the old refusal.
- `binary_mask=None` reads each fit's binary columns from its own rows, so no forecast depends on `test_start`: `binary_mask="first_day"` gives the rule up to 2.3.
- The engine is on by default for OLS, Ridge, LassoCV and LEAR, within 1e-8 EUR/MWh of before: `engine="off"` runs every model on its own.
- `MLPDailyModel`'s inputs go through Lago's Invariant (`scaler`), where they were standardised: pass `scaler="standard"` for the old inputs.
- `epf model` no longer needs `--test-start` and `--test-end` when `--validation` gives the window.

Full details follow.

### Breaking changes

- **Exporter files and cache paths of a YAML go to the YAML's directory.** The docs said that every path in a Workflow YAML is relative
  to the YAML, but an exporter's `path` and `summary_path`, `cache: <path>` and `environment.cache_path` were read from the working
  directory. They now follow the YAML, as `save_dir` and the sources' files do; an exporter in a model pipeline file follows that file,
  also through `ModelPipeline.load()` and `epf model`. `$VAR` and `~` in an exporter's path are expanded.
  - **What moves.** Only files of a run started from another directory than the YAML's: `path: results.xlsx` is written next to
    the YAML, and a relative cache is built anew there, so move the old file (with its `.meta.json`) or delete it. Write an absolute path
    to keep the old place. `cache: true` keeps `.cache/sources` in the working directory, and exporters and caches given in Python don't move.
  - `ModelPipeline.save()` writes an exporter's relative path relative to the YAML it saves, so the loaded pipeline writes to the same
    file. A YAML saved before into another directory than the working one now names a file next to itself.

- **An unknown key in a YAML raises.** `evaluator:`, `savedir:`, `max_process:` or `enviroment:` in a Workflow YAML, and an unknown
  top-level key of a model pipeline file, were ignored without a word, and `epf validate` called the file valid: the run had no such
  evaluator, or saved nothing. Loading now raises `ValueError` with the section, the key and the closest known one, as `live:` and data
  pipeline files did for theirs. Every key a release has written still loads. A top-level key of your own that only holds a YAML anchor
  is unknown too: define the anchor where it is first used.

- **A Workflow YAML's inline `timezone`, `on_invalid` and `source_validators` are applied.** `data_pipeline:` took `sources`,
  `transformers` and `validators` inline and dropped the other three keys of a data pipeline file without a word: without its
  `timezone` the pipeline read `start` and `end` as days in UTC, so the frame began and ended an hour or two off, source validators
  didn't run, and `on_invalid: raise` only warned. They now act as in a file, override the file's when `path` is given too, and are saved.
  - **What moves.** The data of a workflow with one of these keys inline: its first and last hours, whatever a component took from the
    zone, and the forecasts that read them. A failed validator now stops a run at `on_invalid: raise`. Results saved before may
    refuse to resume; use a new `save_dir`. A workflow with none of the three keys inline doesn't move.
- **`ImputeTransformer` fills trailing gaps.** A gap was filled only if a real value followed it somewhere in the frame, so
  whether a cell was filled depended on data after it: with an outage from D-1 22:00 to D 13:00 a backtest frame had
  `load_actual_d-1` filled at D 22:00 and 23:00 and the same pipeline cut at the 11:45 issue time left NaN, so the backtest made
  forecasts a live run skipped. A gap is now filled from the last real value before it (within `limit`) whether or not a value
  follows, for `ffill`, `previous_day` and `previous_week` alike, and a frame cut at any row agrees with the whole frame on every
  row up to it. The only cells that change are those after a column's last real value: with the default `limit=None` they are now
  filled to the end of the frame (flagged in `{column}_imputed`), with a `limit` up to it. Give a `limit` where a live frame has
  rows that have not happened yet.
  - **What moves:** a model with an input made from an imputed column forecasts on rows after that column's last real value, where it
    was skipped (`missing_test_predictors`), so its `planned` stays and its `missing` falls. Where those forecasts have an actual (a
    load that ended before the price did) they are scored, and the MAE is over more keys.
  - **What doesn't:** a price imputed past its end leaves the forecasts' values, the keys scored and the MAE as they were, in
    backtests, zones, live forecasts, stored fits, `verify` and `monitor` (see the next entry).
  - **Live:** `wait_for` and `ctx.published()` don't take such a filled value for one that is in. In `quality.json` a filled cell
    counts in `missing` as well as in `imputed`, and `last_valid` is the last value that wasn't filled.
  - `previous_day` and `previous_week` on a frame without some days' rows looked back as many steps as the frame has days, so rows
    after a cell could decide whether it was filled. They look back to the frame's first day.

  See [ImputeTransformer](/epftoolbox2/transformers/impute/).
- **A filled target is never trained on or scored against.** A target cell an `ImputeTransformer` filled counted as a real price once
  a real one followed it in the frame. So forecasts were scored against invented values, and a run on a day inside a gap, which
  has nothing real after it yet, trained on other rows than a later backtest of the same day (on synthetic data all 24 forecasts
  of such a day differed, by up to 6.2 EUR/MWh). A run now reads every filled target cell as missing: no actual, no training
  target, no value under the target's own name. `ctx.published()` answers False for every filled input for the same reason.
  - **What moves:** runs whose target was filled in place inside a gap: they train on fewer rows and score fewer forecasts, and the
    foundation models have the gap in their context as missing values. Also runs whose predictor function asks `ctx.published()`
    about an input filled inside a gap. Columns made from the filled target, such as `price_d-1`, keep the filled values.
  - **Resuming.** Results that trained on such cells or were scored against them raise `ManifestMismatchError`. Use a new
    `save_dir`. One case isn't noticed: a gap right after the last issue day that a `newest_target="published"` model trained on,
    in a run without a forecast for that day (`horizons=[3]`, say).
  - The flag column `{target}_imputed` marks the cells. With `flag=False` a run can't tell them and uses them as before, and the
    transformer now warns about every column it fills, where it warned only about one filled after its last real value.
- **A one-off holiday is known only from its announcement.** With a `CalendarSource` among the sources of the information set
  (`with_source_rules`, which `Workflow` applies), the holiday columns (`is_holiday`, `holiday_name`, `holiday_*`) were `static`, so
  `is_holiday_d+7` issued on 2018-11-05 read Poland's 2018-11-12 (act of 2018-11-07) and `is_holiday_d+10` issued on 2022-09-09 the
  UK's 2022-09-19 (announced 2022-09-10) as known. They are now a rule over time: each one-off day of the `holidays` package from
  2015 is known from the end of its announcement date (the table, with its sources, is in
  `epftoolbox2/data/sources/_one_off_holidays.py`; one a newer `holidays` release adds counts as known on the day itself). Regular
  holidays and every value of the data are unchanged. A model that reads such a day too far
  ahead is now reported late; the check also warns that, under a rule over time, only the issue day's row is judged unless
  `training_rows` is passed (a model run passes it). See [CalendarSource](/epftoolbox2/data-sources/calendar/#one-off-holidays).
  - **What moves.** The calendars with one-off days: Poland, Germany (without the five states where 31 October is a yearly holiday,
    and with Berlin's own days), Galicia, the Basque Country, Slovakia, Hungary, Bulgaria, the UK and Ireland. The others keep the
    static rule. A model with a list of predictors gives the same numbers, bit for bit: a one-off day it reads too early is now
    refused at `"raise"` and listed at `"warn"`. A predictor function that asks `ctx` whether a holiday is known gets the new answer.
  - **Resuming.** Results of a sequence model with `is_holiday` (or another holiday column) among its series, for one of these
    calendars, refuse to resume with `ManifestMismatchError` on `training_cut`: the rule it records there for the column is now a
    list, where it was static. That is right: the rule says which values a forecast may read, and under the static one a forecast
    issued before an announcement read the one-off day with nothing refused or listed, so the old records can hold a look-ahead the
    file wouldn't show. The rules are compared, not their effect, so a period with no one-off day in reach is refused too, though its
    numbers are the same. Use a new `save_dir`. Other models' results resume, but for a
    predictor function whose list changed.

- **`verify` reads the whole test period for a list with a rule over time.** A fixed list was checked on the sampled issue days alone,
  which is enough when every day reads alike. Under a rule that changes over time (a one-off holiday, a list of rules of yours)
  an input can be late on other days only, and the model was `ok` though a run at `"raise"` refused it. It is now a `leak`, as for a
  predictor function.

- **`DataPipeline.add_source` gives the source the pipeline's `timezone` at once**, not at the first run, so rules taken from the
  source in between (`with_source_rules`) are in that zone. A source of another zone therefore raises when it is added.
- **A run on data that starts too late for a training window raises, without `refit` too.** `training_window=365` on 60 days of
  history trained the first forecasts on whatever was there, without a word, so a comparison of 365 with 728 days could be one of a
  model with itself; only a model with `refit` was refused. Now every run, `forecast_only=True` included, needs data from W + h days
  and the predictors' deepest lag before its first issue day (the validation window's, if there is one), and raises `ValueError`
  naming that day before it fits anything. Start the data there, issue the first forecast later, give a window that fits, or give
  `training_window="expanding"`, which trains on every row the data has. A run with enough data keeps its numbers. A results
  directory made on a shorter frame can't be resumed: run it again on enough data or with a window that fits. See
  [A frame that starts too late](/epftoolbox2/model-pipeline/training-windows/#a-frame-that-starts-too-late).
  - **LEAR's default windows need two years.** They hold one of 728 days. On less data give, say,
    `training_window=[56, 84, "expanding"]`.
  - **`refit` models count days as every model does now.** A lag the data holds from its first row, built before the frame was cut,
    no longer counts. A rolling statistic (`price_roll7mean_d-1`) counts its whole window, a lag counts inside or around another
    feature too (`price_d-7_day_mean`, `wind_d+1_h-1`), and a first date that starts after midnight isn't a day, so data that
    passed by a day or a few can now be refused.
  - **`ResidualModel(warmup=...)` and `ShapeModel(min_native_days=...)` warn instead.** They accept shorter fits, so data too short for
    the base's or the shape's window runs with a `UserWarning` naming the day, with `refit` too, where it raised. A `warmup` shorter
    than the learner's int window warns as well. In a `BayesSearch` a `ShapeModel` is refused as before, `min_native_days=` or not.
  - **`ResidualModel` without `warmup=`** and with the default expanding learner can start its base's forecasts on another day,
    and the learner trains on the base's forecasts from that day on, so nearly every forecast of the model then moves. The base
    starts **later** when it reads a rolling statistic, a lag inside or around another feature (`price_d-7_h05`, `wind_d+1_d-1`) or
    an hour lag across the spring clock change, or when the data's first date starts after midnight: its first fits were a few
    days short. It starts **earlier** when the data holds the base's lags from its first row (cut after they were built, after
    `dropna()`, or read from a file): it waited for lags that were already there. A learner with an int window keeps its numbers,
    and so does a model whose base starts on the same day. A `save_dir` made before raises `ManifestMismatchError` on resume where
    the day differs, rather than mix two learners in one file: run it into a new `save_dir`.

- **`EntsoeSource(price_exaa=True)` raises for `DE_AT_LU`.** It was accepted as unverified. A live check on 2026-11-18 asked ENTSO-E
  for the EXAA auction (A44, classificationSequence position 2) of `DE_AT_LU` on 2018-01-15 and 2018-07-15 and got "No matching data
  found", while `AT` and `DE_LU` return it. Drop `price_exaa` for Germany before 2018-10-01.

- **`run(forecast_only=True)` with a `save_dir` raises.** It resumed what the directory held, so a rerun into the same directory
  returned the earlier forecast as if it were today's, and its manifest refused the next day's data. Issue live forecasts with
  `ModelPipeline.forecast()` into a live directory (revisions, stored fits, deadlines; see
  [Live Forecasts](/epftoolbox2/operations/live/)), keep a `forecast_only=True` run in memory (no `save_dir`), or run a backtest of
  the dates you want into `save_dir`: its forecasts are the forecast-only run's. A `Workflow` YAML with `forecast_only: true` and
  a `save_dir` (an array task's too) is refused when it is loaded, with `ValueError` naming those three ways, and `epf run` says so
  and exits 1; so does `epf model --forecast-only --save-dir`. The wizard's forecast-only run keeps its forecasts in memory.

- **`forecast_only`'s "today" is the issue zone's date.** A `forecast_only=True` run without `test_start`/`test_end` issued on
  the host's date: on a host in UTC, a run at 00:30 Warsaw time (22:30 UTC in summer) forecast from the Warsaw day before. With an
  information set it now issues on today in its `issue_timezone` (with `"data"`, the frame's zone), in `BaseModel.run`,
  `ModelPipeline.run` and `report()`, also with `test=("today", "today")`; without one it is the host's date, as before. A run
  reads the day once and issues every model on it. A run over zones issues each zone on its own zone's today, as a run of its frame
  alone does and its report reads it; a `PooledModel` over zones whose dates differ raises, asking for `test_start` and `test_end`.
  A `forecast_only` period that is reversed in its issue zone (`test_start="today", test_end` a day before) raises `ValueError`, in
  every zone of a run over zones, where it planned no forecast and said nothing. Backtests, and runs with explicit dates, don't move.
- **A results file holds skip records, and every record ends with `status`, `list_hash`, `refit_anchor` and `revision`.** A key a
  run can't forecast is now a line too, with its reason as `status` (`"missing_test_predictors"`, `"not_published"`, ...), `prediction`
  null, the `actual` of its issue row and `detail` where the reason has one; a forecast has `status` `"ok"`, the hash of its predictor
  list (fixed lists too), the date of its fit (its run date without `refit`) and `revision` 1, after the keys it had, which keep their
  order and values. A script that reads the JSONL lines itself must keep the records with `status` `"ok"` or none.
  - **Nothing the library reads moves.** Tables, `forecast_counts()`, ensembles, exporters and resuming read the forecasts alone, so
    their numbers are bit for bit as before, and files written before resume and report as they did. A skipped key is tried again by
    every run, as before, and gets a new skip record only when its reason changed. Records held in memory are the forecasts alone.
    Manifests add `record_schema: 2`, provenance like `git_sha`, never compared. About 90 bytes more per record (60 with `refit`).
  - **One forecast per key.** A forecast repeated in a file with the same numbers is read once, with a warning, where a table used to
    count it twice; a key with two different forecasts raises `ValueError` naming the file and a key, in every table, ensemble and
    resume. The highest `revision` of a key wins, and a run writes at it.
  - **A half-written last line no longer stops a resume.** Reading skips it with a warning, and the next run cuts it off (a warning
    names its bytes) before appending; a damaged line before the last raises `ValueError` with its number.
  - **One writer per results file.** A run holds `<model>.lock` next to `<model>.jsonl` while it writes, and a second run into the
    same model's results raises `ResultsLockedError` naming it; where the file system refuses locks (an NFS mount without a lock
    daemon, say) the run warns and goes on, whatever the installed filelock.
  See [Incremental Training](/epftoolbox2/model-pipeline/caching/#results-file-format).
- **The week-ahead load forecast's rule follows each market's own week, never earlier than Brussels'.** The built-in rule of
  `load_forecast_daily_min`/`_max` (ENTSO-E A31) read the delivery week in Brussels dates, while A31 holds one value per local date of
  each market's Monday-to-Sunday week. It is now `Availability.weekly("friday", "10:00", week_zone="later_of_data_and_rule")`: the
  later of the data's week (read as `week_zone="data"` reads it) and Brussels', published on Friday at 10:00 Brussels as before. That
  is never earlier than the Brussels week, on any frame and any issue clock. `week_zone` is new on `Availability.weekly`: None, the
  default, keeps a rule's week in its own `timezone`, as every rule of yours had it; `"data"` reads the data's week (on a frame in
  another zone than the issue time's, the issue zone's too, the later counting); `"later_of_data_and_rule"` the later of that and
  `timezone`'s; a zone's name that zone's dates.
  - **What moves.** Nothing where the data's dates are Brussels's (Warsaw, Berlin, Vienna and every other CET zone: every
    availability instant over 2025 is the old one to the bit, on the market's frame and on one left in UTC issued on the market's or
    Brussels' clock), and nothing on a Lisbon or Dublin frame issued on its own or Brussels' clock, which keeps the Brussels week. On
    hourly and
    15-minute frames east of Brussels (Helsinki, Athens, Bucharest) the first hour of a Monday was taken as published a week early, a
    look-ahead: `NaiveModel(known_only=True)` loses those keys (12 of two January weeks in Helsinki at horizons 1 to 9), and a model
    that reads them is listed at `"warn"` and refused at `"raise"`. Daily frames there were read at a date's last slot and don't move.
    A frame on a clock ahead of its market's (a CET market at `Etc/GMT-2`, or issued in Helsinki on a frame left in UTC) takes the
    later week of that clock: stricter, never early.
  - **The source's rule publishes at 10:00 Brussels too.** `with_source_rules` (so every `Workflow`) gave an `EntsoeSource`'s A31
    columns Friday 10:00 on the bound market's clock: an hour early in an EET market, a look-ahead for an issue from 09:00 to 10:00
    Brussels on a Friday, and an hour late in Lisbon or Dublin. It is 10:00 Brussels now, for the week of that market's zone, the
    zone it stamps the values at: exact on a frame in any zone and on any issue clock.
  - **Where the built-in rule isn't exact.** West of Brussels it keeps the Brussels week where the last hour of a Sunday is Monday
    in Brussels: that hour, and a daily row of a Sunday (read at its last hour), is taken as published a week late, so on Fridays at
    noon D+9 is `not_published` in Lisbon or Dublin. East of Brussels on a frame in another zone than the market's, issued on such a
    clock (Helsinki's hours on a frame left in UTC and issued in UTC or on Brussels time), the first hour of a Monday can still be read a week early, as
    the Brussels week always read it. The exact week needs the source's rule (`with_source_rules`, which `Workflow` applies), or a
    rule of yours with `week_zone="data"` and the frame and the issue time in the market's zone: on Fridays at noon the TSO then has
    D+9 in Lisbon and Dublin too, all 728 forecasts of a statistic in the [week-ahead study](/epftoolbox2/model-pipeline/week-ahead/).
    A rule of yours with `week_zone="data"` reads the data's and the issue zone's weeks alone: on a market's frame left in UTC and
    issued in UTC both are UTC's, and a Warsaw Monday's first hour (23:00Z on Sunday) is read a week early (15 cells of three
    January weeks), which the built-in rule's Brussels week closes.
  - **Resuming.** A model that records these columns' rules refuses to resume results written before with `ManifestMismatchError` on
    `training_cut`: `NaiveModel(known_only=True)` (`training_cut["known_only"]`, with `week_zone`), a sequence model whose history
    reads them (`training_cut["history"]`), and a `newest_target="published"` model with one as its target. Use a new `save_dir`.
    The `explain()` rule column and the availability listings now say "for the following week of the data's local dates, never
    before Europe/Brussels dates", or the market's zone for a source's rule.
- **The day-ahead load and wind/solar forecasts' rules follow each area's own day.** The built-in rules of `load_forecast`
  (ENTSO-E A65/A01) and `generation_*_forecast` (A69) read the delivery day in Brussels dates, while every TSO submits them per its
  area's local day: each period starts at the area's own midnight (FI, GR, PT and IE, both documents, winter and summer, checked live).
  They are now `Availability.published("10:00", 1, day_zone="later_of_data_and_rule")` and `published("18:00", 1,
  day_zone="later_of_data_and_rule")`: the delivery day is the later of the data's local date (read as `day_zone="data"` reads it)
  and Brussels', published at 10:00 (18:00) Brussels on the date before it, as before. That is never earlier than the Brussels day,
  on any frame and any issue clock. So is the assumption `entsoe_a69_by_10`, which moves the time only. `day_zone` takes the new value
  `"later_of_data_and_rule"` for rules of yours too; `"data"` reads as it did.
  - **What moves.** Nothing on Brussels' clock (DE_LU, AT, PL and every other CET zone: every availability instant over 2025 is the
    old one to the bit, also on frames left in UTC, at UTC+1, in Lisbon or in London). East of Brussels (Helsinki, Athens, Bucharest,
    Sofia, the Baltics), on a frame in the market's zone, the first hour of a day was taken as published a day early, a look-ahead:
    at a noon issue `load_forecast_d+2` at 00:00, and A69's `_d+1` at 00:00, one hour a day (365 cells a year at 1h, 1460 at 15
    minutes, per column); `NaiveModel(known_only=True)` loses those keys (14 of two January weeks at horizon 2 in Helsinki at 1h, 56
    at 15 minutes), and a model that reads them is listed at `"warn"` and refused at `"raise"`. West of Brussels the built-in rules
    keep the Brussels day.
  - **An `EntsoeSource` names its area's day.** `with_source_rules` (so every `Workflow`) gives an unprefixed `EntsoeSource`'s
    `load_forecast` and `generation_*_forecast` the same rules with `day_zone=` its area's zone, exact on a frame in any zone, issued on
    any clock: these values keep their own instants, so Finnish values in a Warsaw pipeline read Helsinki's days. That is so where the
    area's zone is never behind Brussels, and for PT and IE, checked live: there `load_forecast_d+1` at 23:00 is known at a noon issue
    again (365 cells a year at 1h; 14 keys of two January weeks come back). Every other area west of Brussels (GB, GB_NIR, IE_SEM, IS)
    keeps the Brussels day, unchecked. A prefixed `fi_load_forecast` still has no rule; give it one with `day_zone="Europe/Helsinki"`.
  - **Where the built-in rules aren't exact.** They are never earlier than the Brussels day, not exact: east of Brussels on a frame in
    another zone than the area's (UTC, Brussels, a market west of it), or issued on such a clock, the first hour can still be a day
    early, as it always was with the Brussels day. This gap predates the change. The exact answer needs `with_source_rules` (`Workflow`
    applies it) or the frame and the issue time in the market's zone. A CET market on a frame east of Brussels (`Etc/GMT-2`) loses
    the last hour of each day to the frame's later date: stricter, never early.
  - **Resuming.** A model that records these columns' rules refuses to resume results written before with `ManifestMismatchError` on
    `training_cut`: `NaiveModel(known_only=True)` (`training_cut["known_only"]`), a sequence model whose history reads them
    (`training_cut["history"]`), and a `newest_target="published"` model with one as its target. Use a new `save_dir`. The `explain()`
    rule column and the availability listings now say "(delivery days of the data's local dates, never before Europe/Brussels
    dates)", or the area's zone for a source's rule.
- **`training_window` is checked where it is set.** A float, a string other than `"expanding"`, a bool, None, or a value below 1 now
  raises `ValueError`. An int window ran before with any of these (a float such as `45.0` trained as 45 days and checked the whole frame);
  write the int.
- **`ModelPipeline.report()` reads `freq` from the manifests and refuses one they contradict.** Its `freq` defaulted to `"1h"`
  and was taken at its word: daily results reported at the default planned 24 forecasts a day and called almost all of them missing,
  and hourly results reported with `freq="1D"`, or 15-minute ones with `"1h"`, showed no missing forecast at all, gaps included.
  `freq` now defaults to `None`, the one the manifests record (without one, the one the records carry; `"1h"` if none); models run at different frequencies raise
  `ValueError`, and so does a `freq` the manifests contradict. A report told the freq its runs had doesn't change.
- **`ModelPipeline.report()` reads only the horizons it plans.** `report(save_dir, horizon=3)` of results run with `horizon=7` used to
  plan horizons 1 to 3 and read every record on file, so its tables held horizons 4 to 7 and `planned` equalled `produced` with no
  warning. It now reads horizons 1 to 3 alone, and so do the ensembles it computes, which planned what their members ran. A report told
  the horizon its runs had doesn't change. A report told other horizons than its runs had has no skip reasons in `forecast_counts()`,
  only `missing`: the runs counted them over all their horizons.
- **Training rows are chosen by date, and results made before that are refused.** A forecast's training rows were found by counting
  back from the issue day, which went wrong around a clock change: on the days after an autumn switch the forecast of the switch hour
  trained on a target dated on the issue day or later, a look-ahead, and on a spring switch day the key of the skipped hour was built
  from the day before's row and carried another day's `actual`. Now a forecast (period, h, D) trains on the rows dated from D-W-h to
  D-1-h, forecasts from the last row dated D, and exists only if the clock has its period on D and on D+h.
  - **What moves.** Per year, for a run of horizons 1 to H at 1 h: H(H+1)/2 forecasts after the autumn switch, H(H-1)/2 after the spring
    one, and the keys of the skipped hour go, with a slot the clock doesn't have no longer counted in `planned` or as missing. At
    `freq="15min"` that is 4 times as many. Every other forecast is the same, bit for bit, and so is every forecast of a frame without a
    switch or a gap. A row lost to a gap in the last days before the issue no longer costs a newer row, so such a key moves. `test_golden_metrics.py` went from 140
    forecasts to 139, with one mislabelled key gone.
  - **Old results are refused on resume.** A manifest without the new field `training_cut` raises `ManifestMismatchError`, because the
    stale records would stay in the file and be read. Use a new `save_dir`. Results accepted anyway, with `allow_manifest_mismatch=True`
    or from a folder with no manifest, are marked `{"rows": "dates", "stored": "unverified"}` for good, and every `report()` of them warns;
    a record of a slot the clock doesn't have is left out of every table and count, with a warning.
  - **`aggregate()` reads a whole day from the clock.** Every target day of a forecast issued on a spring switch day is now dropped, also
    the day after it in a run of horizon 1 alone, where it was aggregated over 23 of its 24 hours. The short day of a zone whose clock
    skips midnight, 22:00 or half an hour is now whole. Reports of plain lists keep the old rule.
  - **A manifest names its zone.** `data_timezone` of a dateutil zone is its name (`Europe/Warsaw`), not `tzfile(...)`, so `report()`
    knows its clock. A zone with no such name warns when a run writes its files.
  - **`verify` no longer calls those days a leak**, and a verify over a spring switch day counts 23 forecasts per horizon.
  See [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/).
- **A `weather_cutoff` rule is in UTC.** A model run's time is a UTC hour, but a rule built with `timezone=None`, or from a dict or
  YAML entry without a zone, read it in the data's zone or in `Europe/Brussels`: run `"06"` plus `"5h"` was known at 11:00 Warsaw
  time in summer, two hours before the 13:00 that `describe()` says, a look-ahead. Both now mean UTC, and any other zone raises.
  Rules made by `Availability.weather_cutoff(run, delay)` and by the data sources were already in UTC and don't change.
- **A reversed test period now raises.** `ModelPipeline.run(df, test_start=later, test_end=earlier)` used to run nothing and
  return an empty report, and now raises `ValueError`, as a reversed `test=` does. So does `ModelPipeline.report()`.
- **An issue time now warns instead of raising.** `ModelPipeline(issue_time=...)` and `ModelPipeline(information_set=...)` used
  to refuse a predictor known after the issue time with `InformationSetError` before any fit. They now default to
  `availability="warn"`: the run goes on, and the predictor is listed in `report.availability()`, a warning, the terminal exporter and
  the manifest. A column without a rule is listed as `no rule`, whatever `unknown` says. **The forecasts of a pipeline that passed
  before don't change.** To keep refusing, pass `availability="raise"`, which is the old behaviour with the same messages.
  See [Information Set](/epftoolbox2/model-pipeline/information-set/#three-levels).
- **So do YAML files.** A `ModelPipeline` or `Workflow` file with an `information_set` and no `availability` key loads with the new
  default, so it warns where it used to refuse. Add `availability: raise` to keep refusing. `epf model --issue-time` warns too; add
  `--availability raise`.
- **Exact clones no longer stop a comparison.** `report.mcs()` used to raise and `MCSEvaluator` to give NaN for every model when two
  models had the same predictions, and `report.ranks()` to split their chance of being best by their order. They now treat them as one
  model and give each its result, and in `tests()`, `leaderboard()` and `DMEvaluator` they count once in `m`. `df.attrs["clones"]` names
  them. Tables without clones don't change. See [Comparing Models](/epftoolbox2/model-pipeline/comparing-models/#exact-clones).
- **A predictor function behaves accordingly.** At the new default `ctx.value()` of a late column returns the value and the column is
  listed, where it used to raise, and a column without a rule no longer raises in `ctx.published()` or `ctx.value()`.
  `ctx.published()` answers as before for every column with a rule.

Unchanged: `BaseModel.run(information_set=...)`, without a pipeline, and `leakage_probe` still default to refusing, and
`pipeline.verify()` still reports a late predictor as a `leak` at every level, and now also what a predictor function uses late on
an issue day it didn't sample.

### First run

- **The `epf init` templates run.** The model template reads `price_d-1`, which the data template didn't build: it now has the
  `LagTransformer` for it. `epf init` names the file to provide (`data/prices.csv`), and `epf validate` says so when it is missing.
- **A missing extra is reported first, in your process.** A model's `run()` without a pipeline raises `MissingExtraError` with the
  model's own extra before any work, instead of failing inside a worker, naming `[torch]`, or asking for weights. In a
  pipeline's pre-flight a missing extra now raises `MissingExtraError` also when weights are missing too (it was
  `MissingWeightsError`).
- **The command line.** `epf --version` exists. A missing or invalid YAML file, a missing extra or missing weights, and `epf`
  without a terminal print one message and exit non-zero, without a traceback.
- **`verify` shows one progress bar**, not one per probe run.
- **The source distribution** no longer holds the repository's `.claude/`, `CLAUDE.md` and `.github/`.

### Changed defaults

- **`binary_mask=None` reads each fit's binary columns from its own rows.** Which predictors are binary 0/1, and so left
  unscaled, was read without `refit` on the training rows of the test's first day (of each window with validation) and kept for
  the whole test, so a forecast depended on the day its test started: night-time solar that is all 0 in a winter start's rows
  stayed unscaled all spring. The default now reads each fit's mask from the rows of its own span, as `binary_mask="fit"` did
  (and a refit unit always did), so no forecast depends on `test_start`, a resume over another start gives the fresh run, and
  validation days move no test forecast. See
  [Binary columns and `test_start`](/epftoolbox2/model-pipeline/time-and-calendars/#binary-columns-and-test_start).
  - **What moves.** Only forecasts of a model without `refit` whose own rows say otherwise about a column than the first day's:
    a column that turns from 0/1 to other values inside the test, or back (night-time solar, cooling degree days, a regime flag).
    On Lago's DE data OLS, LassoCV and LEAR move none of 2,928 forecasts; the week-ahead Lasso at W = 91 moved 78 and 101 of 301
    (min and max load, up to 297 MW); the resolution study's post-gate REN+ runs, up to 16 % MAE15 above the study's under the old
    default, come within 5 % of it. Refit models, day and
    pooled units, `NaiveModel` and the networks (all refit) don't move. The golden metrics don't move.
  - **Resuming.** A manifest of the default now holds `"binary_mask": "fit"` in `training_cut` (without `refit`), and one written
    up to 2.3 holds nothing, so resuming old results of a model without `refit` raises `ManifestMismatchError` on `training_cut`,
    with a note that says how: nothing is mixed. Refit results resume as before. A `BayesSearch` journal whose trials were
    scored with such a model refuses too (a default model's fingerprint now names the rule), saying to build the models
    with `binary_mask="first_day"` in `make` to resume it.
  - **The old behaviour.** `binary_mask="first_day"` is the old default's rule, record for record and manifest for manifest: pass
    it (in Python, or `binary_mask: first_day` in YAML) to resume results written before or to reproduce their numbers. A YAML
    file without `binary_mask` runs the new default. A `ResidualModel` warns about a base with `"first_day"` instead of one with
    None.
- **The engine is on by default.** `ModelPipeline(engine=None)`, the default, runs OLS, Ridge, LassoCV and LEAR (`"lars"`) in
  engine groups, fitted from shared exact sums, where every model ran on its own before. See
  [The Engine](/epftoolbox2/model-pipeline/engine/).
  - **What moves.** Those four classes' forecasts, within 1e-8 EUR/MWh (Ridge 1e-9) of the model path, with the same penalty and
    kink: in the last bits, not to the bit. Every other model (NaiveModel, trees, networks, foundation models, a model with a
    per-row target, a `train_on="matching"` list, a `ResidualModel` and its base, LEAR `"cd"`) and every `forecast_only` run is
    as before. The golden metrics move within their pinned 1e-9 relative tolerance and are not rewritten. A `ResidualModel`'s
    base, which runs on the model path, now agrees with the pipeline's own model of the same settings within those tolerances,
    not to the bit. Stored fits (`refit`) record the fit path in their configuration digest, so a live directory's fits are
    made again once, by `refit(if_due=True)`, under the new default.
  - **Resuming.** With `engine` left out, each model follows its own folder: one written on the model path (no `fit_path` in its
    manifest, as every folder up to 2.3) resumes on the model path, with a log line, so old results keep resuming as they were
    written; a new folder, or one with `fit_path: "engine-2"`, runs in the engine. An explicit `engine` applies to every model,
    and a folder written the other way refuses with `ManifestMismatchError` on `fit_path`. Nothing is mixed.
  - **The old behaviour.** `ModelPipeline(engine="off")`, or `engine: off` in the pipeline's YAML or `model_pipeline.engine: off`
    in a workflow. YAML writes `engine` only when it was given, so a file saved up to 2.3 (without it) runs the new default.
    `BayesSearch.run` follows the pipeline: `engine` left out is "on" for a new search, and a journal resumes on the engine it
    recorded, so one written before (`"off"`) keeps resuming on the model path; an explicit other engine refuses.
- **`MLPDailyModel`'s inputs go through Lago's Invariant by default.** `scaler` defaults to
  `{"name": "asinh", "params": {"standardise": False}}` (`epftoolbox2.models.mlp.INVARIANT_INPUTS`), asinh of each input's median
  and MAD on each fit's rows, binary columns kept, as the research and Lago's DNN scaled them, where it was `"standard"`. On the
  research's test year (top 4 configurations x 4 seeds, 8,760 identical keys per market) that is DE_LU 20.54 / AT 17.64 MAE against
  22.18 / 19.03 standardised. See [Neural Networks](/epftoolbox2/models/neural-networks/#the-researchs-recipe-reproduced).
  - **What moves.** Every `MLPDailyModel` forecast with the default scaler. `MLPHourlyModel`, `TorchModel` (both `output`s) and an
    `MLPDailyModel` with an explicit scaler don't. The torch golden metrics (`MLPDaily`) are rewritten.
  - **Resuming and YAML.** The scaler is in the manifest's `model_params` and YAML always writes it: a pipeline file saved before
    keeps `scaler: standard`, and results written with standardised inputs refuse the default with `ManifestMismatchError` on
    `model_params`, whose message says to pass `scaler="standard"`; a `BayesSearch` journal of such trials refuses with the
    same reason and way back. Nothing is mixed.
  - **The old behaviour.** `MLPDailyModel(..., scaler="standard")`.

- **Comparisons of pooled horizons are tested by run date and by target day.** `horizon="all"`, the `DMEvaluator` and
  `MCSEvaluator` columns of `summary()` and of any table that pools horizons, and `mcs()`, `ranks()`, `compare()` and `leaderboard()` by
  default took the losses by run date alone, with the Newey-West lag and the 7-day blocks of one horizon. Issued every day at
  horizons 1 to 7, neighbouring run dates forecast six of their seven target days in common, so in simulated years the DM test called
  two equally accurate models different 13 % of the time at 5 %, and the 90 % confidence set dropped one of three 22 % of the time, against 11 % at one
  horizon. By default the test and the bootstraps now also run on the same errors grouped by target day, and the more cautious answer
  counts: 5 % and 12 %. See [Pooled horizons](/epftoolbox2/model-pipeline/comparing-models/#pooled-horizons).
  - **What moves.** In comparisons that pool horizons sharing target days: `statistic`, `p_value` (`DM p`, `p_hac`), `p_holm`, `verdict`,
    `mde`, the interval of the ratio, MCS p-values and sets, `p_best` and the rank interval: p-values rise and intervals and sets widen.
    Models that share one target day only have no p-value any more, whatever their number of run dates, so `by_day()` has no tests, and
    such a pair no longer counts in Holm's `m`. MAEs, ratios, ranks, `n_days` and `n_forecasts` don't move, nor does anything of one
    horizon (`by_horizon()`, `tests()` by default, a day-ahead run) or of weekly issues that share no target day. The golden metrics
    don't move.
  - **Settings.** `block` of `tests()`, `mcs()`, `ranks()`, `DMEvaluator` and `MCSEvaluator` is now None by default (7, on both groupings). A `lag` or a
    `block` given is used as before, on the losses by run date alone. A YAML file saved before has `block: 7` and `lag: null`, so on pooled
    horizons it gives the new `DM p` next to the old interval and sets, which can disagree: remove the `block` line for the new default.
  - **The old behaviour.** `lag=stats.default_lag(n_days)` (5 at 365 days) and `block=7` in `tests(horizon="all")` and the
    evaluators, `block=7` in `mcs()` and `ranks()`. `compare()` and `leaderboard()` take neither: use `tests()`.

### Fixed

- **A network whose tensors share memory trained as another model on a GPU.** Moving a module to the GPU gave each of its tensors
  a copy: weights tied through `.data` or a view trained apart, and a buffer that `forward` reads through a list stayed as it was
  built, up to 13 standardised units from the CPU's forecasts, without a word. The same happened on a CPU to a module built with
  double-precision tensors (`torch.from_numpy(np.zeros(k))`), which a fit turns into single precision. They now move together.
  `MLPDailyModel`, `MLPHourlyModel` and modules without shared tensors give the same numbers as before; delete the results of a
  `TorchModel` with such a module and run it again, since a resume can't tell them.
- **A run on a GPU works after `torch.cuda.is_available()` or a backward pass in the same process.** On Linux both left the pool's
  forked workers unable to use the GPU, or to train at all, and every fit failed. Such a pool now spawns its workers, warns once
  and records it in the manifest (`pool_start`). A spawned worker of a torch model, on Windows too, has the default dtype and the
  other process-wide torch settings of the process that runs the pipeline, as a forked one has: on Windows, after
  `torch.set_default_dtype(torch.float64)`, a `TorchModel` whose module has layers of torch's own gives other numbers than before,
  so delete those results and run them again. See
  [Before a run on a GPU](/models/neural-networks/#before-a-run-on-a-gpu).
- **A run whose spawned workers can't start stops, with the reason.** With a class defined in a notebook, after CUDA was used there,
  the workers couldn't import it, and on Linux and macOS with Python 3.11, 3.12 or 3.14.0 the run waited forever. It now raises a
  `TypeError` that names the class before a worker starts, on Windows too, and `BrokenProcessPool` when one dies as it starts.
- **`verify(through="serve")` makes the same checks as `verify`.** It raised for most foundation models, and one with
  `newest_target="published"` and no `known_ahead` ran without the control of its target. For a model that predicts its refit
  blocks in one call per period (`TabPFNModel`, `TabICLModel`, the tree models with `periods="each"`, a `ResidualModel` or
  `ShapeModel` with such a learner, your own class with `_predict_block`) it left out one check without saying so: that a day's
  forecasts stay the same when the frame ends on that day. Run it again if you relied on it for any of these; `verify` without
  `through` was right.
- **A foundation model whose series can't be read is refused before the run**, also with `availability="none"`: a `known_ahead` or
  `past` column that isn't in the data, one without an availability rule, or a pipeline without an issue time raised only on the
  model's first call, after the models before it had trained.
- **`device="auto"` warns when it can't use the GPU that is there**, for example one that another job has filled: the networks ran
  on the CPU without a word. It warns too when its check gave no answer (killed by a job's memory limit, say). And every worker of a run has the device its parent found: a spawned worker, as on Windows, looked for
  itself, and trained on the CPU among others on the GPU if its own check failed.
- **pandas 3.** Its time stamps count in microseconds by default, and three places read them as nanoseconds. `ForecastSource`
  returned every value at an instant in 1970, so a chained column was empty; `FuelSource` gave an age of 0 days for every value, so
  none was ever stale; `ShapeModel` with `native="distinct"` (the default) took every date as native, so it made forecasts from
  fits with too few native days instead of skipping them, without its warning. The `ShapeModel` error follows the frame's unit, not
  the pandas version: a Parquet file with microsecond stamps gives it under pandas 2 too (`frame.index.unit` tells), so run such
  results again if their windows reach before the first native day.
- **The data hashes of a manifest don't depend on the time stamps' unit.** pandas 3 reads a cached CSV in microseconds and a
  fresh download in nanoseconds, so resuming on the same data raised `ManifestMismatchError`. Hashes of nanosecond frames are
  as before; an unfinished run started on a microsecond frame refuses to resume, so start it again.
- **A component shared by two pipelines of different zones always raises.** The first pipeline was told from the second by its
  memory address, which Python can reuse once the first is freed, so now and then the second took the component over.
- **`day_in_test` of a plain run resumed over an earlier `test_start` was stale.** `iter_details()` and the CSV and Excel exporters gave the stored count of the old run for its days. It is now counted from the report's `test_start`, as for a run with validation. Predictions and results files are unchanged.
- **`summary()` warns when the models hold different forecast keys.** Its `MAE` column is each model's own, so it can compare different samples; the warning names each model's count and the comparisons on common keys. No number changes.
- **`Workflow.run()` works on a standard Python 3.13+ where workers are spawned.** It set `PYTHON_GIL=0` on every build, and a standard
  CPython from 3.13 on refuses to start with it: on Windows the worker pool died with `BrokenPipeError`, and on Linux any Python
  the process started later. It is now set on a free-threaded build alone, and `epftoolbox2.verify()` advises it only there.
- **`~` in a `save_dir` is the home directory.** `run(save_dir="~/runs")`, `report()`, `frozen()`, a workflow's `save_dir` and its
  pipeline paths made or looked for a folder named `~`; the live calls already read it so. `parquet_store`'s `convert`, `compact` and
  `verify`, and `prune_fine_tunes`, follow. Results in a folder named `~` are not found any more: move them, or give their absolute path.
- **A null section of a YAML is an empty one, and an empty file says so.** `environment:`, `models:` or `evaluators:` with nothing under
  it, and an empty workflow or model pipeline file, raised `'NoneType' object ...`. An empty data pipeline file, which gave a
  pipeline with no source, raises too.
- **`CsvExporter` writes every row's `actual`.** `actual` and `day_in_test` came from the first model listed alone, so a row it
  had no forecast for (a `NaiveModel(known_only=True)` benchmark listed first that skips unpublished days, say) had an empty
  `actual`, and an MAE recomputed from the file's columns covered fewer rows than the report's. They now come from any model
  holding the key, as in the Excel exporter's Details sheet, and `day_in_test` stays whole numbers. The models' `_error`
  columns were right. Models with different actuals for one key (beyond round-off) now raise `ValueError`, where the file
  showed the first model's beside errors made with another. A missing actual is no difference: it is taken from a model that has it.
- **A NaN or infinite forecast is no forecast.** A fit whose prediction was NaN or infinite (a diverged fit, an overflow mapping a
  forecast back, a mean of members +inf and -inf) was written as an ordinary record: `summary()`'s `forecasts` and
  `forecast_counts()`'s `produced` counted it, while MAE and RMSE skipped a NaN (an infinity made them infinite) and rMAE
  dropped its key, so a model was scored on fewer forecasts than its counts said. It is now a skip record with the new reason
  `non_finite_forecast` (`detail` holds the value), counted in `missing`, left out of `produced` and of every comparison on common keys, and retried by a resume (which
  writes the same skip again only if it changed). This holds for every model, for live forecasts and for an ensemble's mean that
  overflows. With checks before export, a day with such a forecast still fails `finite`, live as in a backtest. `verify`
  compares the forecasts as they come out, as before.
  - **A list of training windows no longer stops the run** when its members' forecasts are +inf and -inf, or sum past the largest
    float: the key is skipped like any other. Before, that one key raised in every resume.
  - **`bounds` doesn't clip an infinite forecast.** It became a forecast at the bound; it is a skip, as without `bounds`.
  - **Results written before** load as they are, and their NaN and infinite forecasts are read as those skips: `produced` and
    `forecasts` can be lower than the same files showed before, `missing` higher (the reason's column is filled once a run
    resumes them), and MAE and RMSE only move where an infinite forecast made them infinite. Records passed to
    `EvaluationReport` as plain lists are read the same way.
  - **Your own reader of a results file** should drop an `"ok"` record whose `prediction` is NaN or infinite in files written
    before this version. Files written now hold none.
- **A searched model inside another is refused on its validation days too.** A run refused a model from
  `SearchResult.best()` whose test started on or before the search's `data_through` only at the top of the pipeline or as a
  `PooledModel`'s model. As a `ResidualModel`'s base or learner (or a `ShapeModel`'s learner) it ran, and its test forecasts
  were scored on days its settings were chosen on. Every nested model now counts, at any depth. Its holder's manifest records
  `nested_search`, and `report.choices()` has a row for it (`residual.base`, scored on the base's own forecasts;
  `residual.learner`, without a test MAE). The same goes for a searched model whose stored validation forecasts a run reads
  through a `ForecastSource`, directly or through an ensemble or a longer chain (`chained.{column}`). A run this now refuses was
  scored in sample. Start the test after the search's validation end.
- **Results resumed under another epftoolbox2 release say so.** A resume wrote its own `package_version` and `git_sha` over the
  manifest's, so a file half made with an older release named only the newer one, with no warning, though a release can change
  numbers. The manifest now lists every release and commit the file's forecasts were made with in `version_history`, once there are
  two (no key before), every run into such a file warns, and `report.provenance()` and the exporters show them, for a model without a
  card too, which then has a row with its `runtime` alone. The resume isn't refused. Manifests written before load as they are, and
  count their own `package_version` and `git_sha` as the first entry; what an earlier resume wrote over is lost.
  - **`package_version` and `git_sha` are the last run's that added a forecast.** Reading finished results back under a newer
    release no longer puts that release's name on them.
  - **`git_sha` is `None` for an installed package.** One in a project's `.venv` recorded the commit of the project around it.
- **An hourly realised value spread over quarter-hours is known when its hour is over.** After `ResampleTransformer(freq="15min")`
  the 10:15 slot of an hourly `load_actual` holds the 10:00-11:00 value, known at 12:00, but the information set read it as a
  quarter-hour, known at 11:30. At an 11:45 issue the check accepted `load_actual_h-2` at 12:00, 12:15 and 12:30, and
  `newest_target="published"` trained the quarter-hours 10:00, 10:15 and 10:30 on that day's own values: three periods of
  96 a day. `ResampleTransformer` now records in `df.attrs` the periods each column's values came from, the other
  transformers and `DataPipeline` keep the record, and the information set reads it from the frame a model is given (new:
  `InformationSet.for_frame(df)`), or from the transformer given to `with_source_rules` for a frame that lost it. See
  [Values spread over finer slots](/epftoolbox2/model-pipeline/information-set/#values-spread-over-finer-slots).
  - **What moves.** Only columns under a `realised` rule that were spread: verdicts turn later, never earlier. An
    `availability="raise"` run that passed can raise, `ctx.published()` can answer no, and a `newest_target="published"` model of
    such a target trains some periods one day further back. The hour the spring switch skips, which `DSTNormalizeTransformer` fills
    from its neighbours, is known with the later of the two, whichever transformer runs first. Hourly frames, natively 15-minute columns and downsampled ones
    are judged as before, to the bit.
  - **Resuming.** `training_cut` gains `native_periods`, the lengths by column, only where values were spread over the run's slots and
    decide its forecasts: a published target, a series of a foundation model, an input of a `known_only` model that a longer
    period can make unknown. Such results made before don't resume, as they can rest on values not known yet. A live directory
    doesn't compare it.
  - **A frame without the record warns** when a realised column a model reads repeats one value over every whole hour for a week.
- **An exporter that fails no longer costs the others or the forecasts.** An `ExcelExporter` whose workbook was open in Excel made
  `run()` and `report()` raise `PermissionError`: the exporters after it never ran, and a run without `save_dir` lost every forecast.
  Every exporter now runs, one warning names each that failed and why, and the report is returned, with the exceptions in the new
  `report.export_errors`. **`epf run`, `epf report` and `epf model` still exit with code 1**, after everything else is done. **A Python script
  that relied on the exception must read `report.export_errors`:** one that calls `run()`, `report()` or `Workflow.run()` and catches
  nothing ended with an error, and now ends normally, with an earlier run's file still at the path that couldn't be written. See
  [Exporters that failed](/epftoolbox2/model-pipeline/results/#exporters-that-failed).
- **A run killed while it writes a manifest leaves no half manifest.** Manifests and the zone index of a run over zones are written to a
  temporary file and renamed. A manifest that can't be read (from an earlier version, a full disk) raises `ValueError` naming the file
  and what to do, where it was a bare `JSONDecodeError`. See [The Manifest](/epftoolbox2/model-pipeline/caching/#the-manifest).
- **Worker processes end with a run that is killed alone.** After `kill -9`, or the kernel's out-of-memory killer, of the process that
  started them, the workers of every pool stayed for good, at about 200 MB each. The kernel now ends them on Linux; on macOS and Windows
  each worker looks once a second whether its parent is there.
- **A model or ensemble name can't write outside `save_dir`.** `name="../x"` wrote its results beside the directory, and `name="a/b"` in a
  folder of its own. With a `save_dir`, a name that holds `/` or `\`, or is `.`, `..` or empty, raises `ValueError` before
  anything is fitted. A run, `verify()` or `forecast()` kept in memory takes any name, as before.
- **Clear messages for an empty frame and for `MAX_PROCESSES` and `THREADS_PER_PROCESS`.** A frame without rows raised `IndexError: single
  positional indexer is out-of-bounds`, and `MAX_PROCESSES=0` or `abc` a `ValueError` that didn't name the variable. Both variables are
  whole numbers of at least 1, and an empty one counts as unset. `MAX_PROCESSES=0`, which `refit()` and a `PooledModel` over zones
  read as 1, raises there too, and so does `THREADS_PER_PROCESS=0` with a foundation model.
- **`LambdaTransformer` warns when it overwrites a column from another column.** `{"load_forecast": "load_forecast -
  generation_solar_forecast"}` kept `load_forecast`'s availability rule (A65, 10:00 on D-1) for a value that holds the solar
  forecast (18:00 on D-1), so `load_forecast_d+1` passed the issue-time check at 11:45 on D. The data are unchanged and so is
  what the check says: it cannot see through a lambda, so the transformer warns instead (a new column name, which has no rule
  until you give it one, is the safe form). The warning goes by the names in the expression, so a column read by a helper function,
  a variable's name or a position isn't seen; the docs list what isn't. They no longer call same-row arithmetic "safe" without
  that condition. See [LambdaTransformer](/epftoolbox2/transformers/lambda-transformer/).

- **`LambdaTransformer(func=)` gets a copy of the frame.** A `func` that edited its argument in place also changed the frame
  passed to `transform`. Its result is the same.

- **A test or validation day before the data says so.** The error for a `test_start` before the first row said where the data ends
  and to fetch data through that day. It now names the first date and asks for data from before the day.
- **A 30-minute profile's slots are judged at their own time.** `DailyProfileTransformer` names every slot but an hour's `_sNN`, and
  the information set read each as a quarter-hour, so with `freq="30min"` on hourly data `load_actual_s30` (15:00) was read as
  07:30 and passed an 11:45 issue. The information set is now told the slot length: `InformationSet.with_source_rules` takes the
  transformer (a `Workflow` passes its transformers), and `_s05` of a 30-minute profile is 02:30. A slot shorter than the data's
  period holds a whole row, so it is known by the row's own end. The names are unchanged. An `_sNN` the information set wasn't
  told (`ModelPipeline.load`, the CLI, `with_source_rules(data_pipeline.sources)` without the transformers) is still read as a
  quarter-hour, which for a 30-minute profile is a look-ahead the check can't see: it now warns once per column when such a column
  takes a rule of your own on an hourly model, and the recipes pass `[*data_pipeline.sources, *data_pipeline.transformers]`.
  - **Verdicts can flip for 15-minute profiles of hourly frames, too.** A slot shorter than the frame's period is known by its
    row's end, so `_s60` of a 15-minute profile on an hourly frame with a rule of its own is known at 17:00, not 16:15. Every
    verdict that flips was a look-ahead accepted before. An `availability="raise"` run that passed can now raise, a listing can
    show more, and a predictor function that asks `ctx.known` can pick other lists. Hourly profiles (`_hNN`) and 15-minute
    profiles on 15-minute frames don't move.
- **A frame normalised on another clock than the issue zone's is refused.** `DSTNormalizeTransformer` leaves a naive index, which the
  information set reads on the clock of `issue_timezone` (`"Europe/Brussels"` by default). A frame normalised in Lisbon's time was
  read an hour early: `load_forecast_d+2` of 00:00 passed an 11:45 Brussels issue and `price_d+1` of 23:00 a 13:30 one, on every day of
  the year. It now raises `InformationSetError`, whose message has the two ways out: normalise in the issue zone, or issue on the
  data's clock. The zone comes from the frame (`df.attrs`), the transformers or the sources told to `with_source_rules`. See
  [Normalise on the issue zone's clock](/epftoolbox2/transformers/dst-normalize/#normalise-on-the-issue-zones-clock).
  - **What moves.** No number: markets on Brussels' clock, the benchmark files and every index with a zone are judged as before. A run
    whose frame is on another clock (London, Lisbon, Helsinki, Athens, New York) and whose issue zone was left at Brussels raises;
    east of Brussels its verdicts were too strict rather than too lenient. An information set told the sources alone, one of
    them for a market on another clock, raises for a naive frame that lost its zone too: tell it the transformers as well.
- **A report reads each member's records once.** An ensemble read the records of each of its members from the file, so a member
  that many ensembles average (the zoo leaderboard's 12 best are in every top-k) was read once per ensemble. A report now reads each
  once and hands it to every ensemble that has it. The ensembles' files, manifests and every table are bit for bit as before
  (the leaderboard fixture reads 24 members instead of 54 in DE-LU and 46 in AT, and the report takes about 28 % less CPU time).

- **A refit unit's forecasts no longer depend on how many days its block call holds.** The issue rows of a
  refit unit were taken as a Fortran-ordered block, and a variance-stabilising scaler (`asinh`, `mlog`, `poly`, `npit`) kept that
  order, so with several days in one call the model multiplied a strided row; numpy takes another kernel for it than for a
  contiguous row, and the two can differ in the last bit: on an AVX-512 node (Intel Xeon Platinum 8268) and on an AVX2 desktop
  alike. A forecast then differed between a run of its whole block and a run of its day alone, or a resume. Every row now
  reaches the model contiguous. Forecasts of `refit` models with a VST can move in the last bit, to what a run of their day
  alone gives: in the library's equivalence grid one ridge model with an asinh scaler and `refit="7D"`, 7 of its 380
  forecasts with the engine off and 1 with it on, by one unit in the last place; every other record of the grid (168,513
  lines) is unchanged.
- **A chained column's hour lag is no coverage hole on the spring switch.** `x_d+1_h-1` (the hour before, as `LagTransformer`
  builds it, a ramp's regressor) on 03:00 of the day before a spring switch reads the forecast for 02:00 of the switch day, which
  doesn't exist; the coverage check let off such rows for day shifts alone, so a complete upstream warned at every level and was
  refused at `availability="raise"` every spring. Shifts by elapsed time are now followed as the transformer applies them, and such
  a row counts as `let_off`; so does a row of a name with elapsed shifts alone (`x_h-1` at 03:00 of the day after a switch reads
  the 02:00 forecast its issue day never planned). Nothing else moves: plain day shifts are read as before.
- **`DailyStatsTransformer(freq="1D")` on a daily frame keeps the day of the spring switch.** A frame of one row a day counted its
  slots in hours, so the 23-hour day had none, its one row read as an incomplete day and got NaN in every statistic (and
  `DailyProfileTransformer(freq="1D")` warned of it). A slot of a day or more is now one per date, whatever its length. Hourly and
  15-minute frames are bit for bit as before. A `freq` shorter than the rows' spacing (hourly rows with `freq="15min"`), which
  made every day incomplete and every statistic NaN without a word, now raises `ValueError`.
- **A `Workflow` file's inline sources read a relative path from the file's directory.** `data_pipeline: sources:` in a Workflow
  YAML resolved `file_path` (or `path`) against the working directory, while the same source in a data pipeline file, and the model
  pipeline's `save_dir`, were read from the YAML's directory. They are all the YAML's now: a workflow run from another directory
  reads the same files.
- **Pool workers no longer start idle BLAS threads.** Limiting a forked worker to one BLAS thread started OpenBLAS's thread pool
  again in it (OpenBLAS stops the pool before a fork and starts it when its thread count is set): one thread per CPU for numpy's
  OpenBLAS and as many for scipy's, each spinning for about a tenth of a second before it slept, in every worker of every pool. On
  32 CPUs that was 62 threads and 3 to 4 s of CPU per worker, and a fit at a worker's start cost 5 to 50 times its wall time in
  CPU. Now your own process's OpenBLAS runs on one thread while a run's pools exist (from the first model to the last of
  `ModelPipeline.run` or `verify`, and so of a `Workflow`; one pool in a model's own `run`), the workers inherit that count and
  start no thread, and your counts come back after the last model, before ensembles, evaluators and exporters; on Windows, where
  the workers are spawned, the thread variables are also set to 1 for that time. A 766-forecast OLS, Ridge or LEAR run at 32
  processes took 44 to 58 core-seconds, now 6 to 9, of which 4 to 5 are your process's OpenBLAS starting its threads again,
  once, when it gets its count back (LassoCV 63 to 79, now 30 to 32); the same on numpy 2.5. Only an OpenBLAS with its own thread
  pool (numpy's and scipy's wheels) is held; other BLAS and OpenMP libraries start no thread in a worker and keep your settings.
  Every forecast is bit for bit as before, and `OMP_NUM_THREADS=1` before Python starts is no longer needed to avoid the cost.

- **Every `by_*()` table counts the forecasts of each model, and warns when the models of a group differ.** `by_hour()`, `by_horizon()`,
  `by_hour_horizon()`, `by_year()`, `by_year_horizon()`, `by_run_weekday_horizon()` and `by_target_weekday_horizon()` printed a metric per
  (model, group) and not how many forecasts it rests on, so a `NaiveModel(known_only=True)` benchmark at horizon 7 could show a MAE on 24
  forecasts next to an OLS model's on 56 with nothing in the table to say so. They now have the `forecasts` column of `summary()`, `by_quarter()`,
  `by_day()` and `by_price_level()`, after the group keys, and a `UserWarning` when the models of a group have different counts (a model with no row
  in a group counts 0), with `df.attrs["unequal_counts"]` listing those groups. See [Forecasts per group](/epftoolbox2/model-pipeline/results/#forecasts-per-group).
  - **What moves.** Only the shape of these tables, `compute_all()` and what the exporters write: every metric value is bit for bit as before.
    The tables have one more column (`model, <group columns>, forecasts, <metrics>`; `metric_columns()` does not list it), so code that
    picks columns by position must change, not code that picks them by name. `TerminalExporter` prints the column, and `ExcelExporter` writes a
    sheet of counts after the metric sheets of each breakdown (`horizon_forecasts`, `HourHorizon_forecasts`, ...), with 0 where a model has no
    forecast and no colours, which shifts the sheets after it. The `Summary` sheet's colour scale no longer covers the `forecasts` column, which
    it coloured like an error. `CsvExporter` is unchanged. `summary()` warns on different keys (see Fixed).

- **`binary_mask="first_day"`: nothing after the issue day decides how a column is scaled.** (Only for `"first_day"`, the rule up to
  2.3, kept for old results; the default, `None`, reads each fit's own rows and has none of this, see Changed defaults.) A model leaves a 0/1 column unscaled and decides which columns
  those are once per list, period and horizon (and window), from the training rows of one day. A column with no value in those rows,
  such as one that starts inside the test, can't tell. It stayed unscaled for good in a fixed list and in a function's list used on
  every issue day, and was decided on a later issue day of the list otherwise; whether a list was used on every day depended on the
  last issue day and on what a predictor function returned for a slot the clock skips. So a later `test_end`, or a value a function
  read after D, moved earlier forecasts: in a run of every day the forecasts of 5 April moved when the test went on from 7 to 12
  April, 22 of 24 by up to 0.14 with `LassoCVModel` and 24 of 24 by up to 0.25 with `OLSModel` on two drivers. Now such a column is
  decided on the first calendar day after that day whose rows have a value of it, for every list, never after the window's last day,
  and a slot the clock skips has no say in which day a function's list starts from. See [Binary columns](/epftoolbox2/models/scalers/#binary-columns).
  - **What moves.** Only forecasts of a list holding a column with no value on the day its mask is read and values later in the
    window: from the day it has one, that column may now be standardised where it stayed raw, or decided on another day. Every other
    forecast is bit for bit as before: `test_golden_metrics.py` doesn't move, nor do the 2,928 forecasts of `LassoCVModel` on
    `lear_predictors` for Lago's DE data (W=364, 61 days, horizon 2). In a run of Fridays, a function's list first used on the second
    Friday, at a period and horizon whose key on the first Friday the clock skips, now reads its mask on the window's first day, so
    its records there differ from a run of every day's ([where a function's records differ](/epftoolbox2/model-pipeline/time-and-calendars/#some-weekdays-only)).
  - **Resuming.** Results whose stored forecasts now get another mask raise `ManifestMismatchError`: run them into a new `save_dir`.
    For a predictor function and for a run with validation windows that is the mask digest of each stored forecast. Plain results of
    fixed lists stored no digest, so a plain run of fixed lists now records its digests (`binary_masks`, under the test window's key)
    when a column was read on a later day and that changed a mask, and resuming results whose manifest has none then raises, saying the
    scaling rule changed; `allow_manifest_mismatch=True` resumes anyway. Where nothing was read again the manifest is as it was, byte
    for byte apart from provenance, and resumes.
- **Availability compares instants, not clock readings.** `InformationSet` worked in wall-clock minutes of the data's zone, so around
  a clock change a value known after the issue could read as known before it: `realised("1h")` at 01:00 on the Warsaw spring day read
  as known at 03:00, though 01:00 CET plus two hours is 04:00 CEST, and a value known in the second 01:00 read as before an issue in the
  first 01:30. Delays, period lengths and `_h` and `_min` shifts now are elapsed time, each `_d` shift keeps the wall clock and the
  occurrence, shifts apply from the end of the name, and a repeated autumn hour is checked at its second occurrence, also against a
  rule in another zone. **No forecast of a fixed list moves.** Next to a switch `availability="raise"` may now refuse what this error
  let through, `report.availability()`, `pipeline.verify()` and `explain()` may now call it late, and what it wrongly called late can
  pass. Listings show the real time, with its UTC offset inside the repeated hour, and the manifest's `minutes_late` counts elapsed
  minutes, so across a switch another day can be a column's worst. A predictor function that asks `ctx.published()` about such a cell
  gets the new answer and may take another list there, which moves that forecast, and resuming its stored forecast then raises
  `ManifestMismatchError`, as for any changed answer. A rule's clock time that the clocks repeat counts at its second occurrence,
  and a period they skip has no row, so nothing is late there. See
  [Clock Changes](/epftoolbox2/model-pipeline/information-set/#clock-changes).
- **Listings stored before this change are read with a warning.** They were made on the wall clock, so next to a clock change
  `report.availability()` of such results can list other periods than a fresh run. A run at `availability="warn"` lists them anew,
  in place where the results resume (results made before rows were chosen by date don't, see above), else into a new `save_dir`;
  until then `report()` says so.
- `ModelPipeline.report(test=narrower)` counted every line of a results file as produced, so a shorter period looked complete. It now
  counts the forecasts inside the period, and `forecast_counts()` and its warning say what is missing.
- A workflow file with `model_index: $SLURM_ARRAY_TASK_ID` couldn't be loaded where that variable isn't set, so `epf report` and
  `epf validate` failed on it outside the array with `invalid literal for int()`. They now work, and only `run()` raises, saying so.
- `CsvExporter` and `ExcelExporter` raised `KeyError` when a model had no forecasts in the report's window (an array task that stopped
  during validation, say), so one unfinished model cost the whole CSV or the `details` sheet. The model now keeps its columns, empty,
  where its place among the models puts them, and the other models' rows are as they were; a file of a report with no such model doesn't
  change by a byte. When no model has forecasts, the CSV is the header alone and the workbook holds the `Summary` and `Details` sheets only.
- **`CsvExporter(extra_columns=...)` wrote a forecast once per source row.** The columns are joined by target date and period, and
  only 15-minute and daily results checked the source. A quarter-hour source on hourly results wrote each forecast four times (96
  hourly forecasts became 388 rows), and even an hourly source repeated the hour that occurs twice on an autumn switch day, once per source row, so any
  count or Diebold-Mariano test run on the file was inflated. The source is now checked at every frequency, and one that is finer or
  coarser than the results raises `ValueError` (`extra_columns need source data at the resolution of the 1h results`), saying to
  resample or aggregate it first, where a coarser one used to leave most cells empty. The spacing is checked on the file's target dates
  only. The repeated hour takes the values of its second occurrence, the row a run forecasts from, at 1 h and at 15 min. A file whose
  results have no repeated hour and whose source has the results' resolution is the same, byte for byte, and so is every file written
  without `extra_columns`.

- **A column that is constant up to rounding noise is no longer divided by its standard deviation.** The scalers took a column
  for constant only when its standard deviation was exactly 0. A column of 0.3 with floating-point error, or 0.3 repeated 30
  times (numpy gives a standard deviation of 5.6e-17, not 0), was divided by about 1e-16 and became a regressor: on a narrow
  training window a test row of 0.31 gave a forecast of 3.5e13 with `StandardScaler`, and `AsinhScaler` and `NPITScaler` turned
  the noise into an input. A standard deviation at or below 1e-12 of the column's largest finite absolute value now counts as
  constant, for every scaler and for the target, and the scale is 1.0 as for 0 before. A constant predictor's training values are
  set to exactly 0, so the model gives it the coefficient 0 whichever solver it uses. **Forecasts change only for a model that had
  such a column in a training window**; all other columns scale bit for bit as before. On the 247 LEAR inputs of the five
  epftoolbox benchmark datasets (NP, PJM, FR, BE, DE) no column of any training window of 7 to 728 days was within a factor of
  about 1e9 of the threshold, so those results don't change. Results stored by an earlier version resume without a warning:
  re-run a model whose training windows could hold a constant column. See
  [Constant columns](/epftoolbox2/models/scalers/#constant-columns).

### New

- **`EcmwfForecastSource`: ECMWF forecasts as issued, from 1 day to about 6 weeks ahead.** `{variable}_d+1` to `d+14` are hourly values of the IFS control run of day D at `run`:00 UTC, from the TIGGE archive for backtests and ECMWF Open Data live; `d+15` to `d+43` are daily means of the newest S2S run at least two days older. The information set judges them as known 9 hours after the run. TIGGE and S2S need a free ECMWF account and `pip install 'epftoolbox2[ecmwf]'` (also part of `[all]`); downloaded runs and queued requests are kept in `store_dir`, so an interrupted download goes on where it stopped. See [EcmwfForecastSource](/epftoolbox2/data-sources/ecmwf/).
- **`FuelSource` and `FuelCostTransformer`: fuel, carbon and FX prices as known at the issue time, no key.** `FuelSource(series, issue_time="11:45", ...)` loads gas (THE, MIBGAS), carbon (EEX auctions via Instrat, an EUA ETC), coal, oil and FX series (see `series_catalogue()`) as `fuel_<id>` and `fuel_<id>_age`: on every row of local day D the newest observation released by `issue_time` on D, NaN after `max_age`. The columns are leak-free unshifted, with the rule `Availability.published(issue_time, 0)` in the market zone (a lead `_d+1` is refused); release models are conservative assumptions and can be overridden with `release=`. `FuelCostTransformer` adds the gas and coal marginal costs and the fuel-switch price; its outputs are judged by their inputs in the information set (`InformationSet.with_source_rules` now accepts transformers with `derived_columns()`, and `Workflow` passes its sources and transformers). Nothing existing moves. See [FuelSource](/epftoolbox2/data-sources/fuel/) and [FuelCostTransformer](/epftoolbox2/transformers/fuel-cost/).
- **`epf model` no longer needs `--test-start` and `--test-end`.** Both are optional now, as `--validation` takes a window of its
  own: `epf model model_pipeline.yaml --data data.csv --validation previous_year` forecasts only the validation days (a validation-only
  run, the test period untouched). A run with no window at all (none of `--test-start`/`--test-end`, `--validation`) exits 1 with
  "No window to forecast". `epf verify` still requires both dates. See [CLI Reference](/epftoolbox2/getting-started/cli/#epf-model-model-pipeline-only).
- **`pip install 'epftoolbox2[all]'`**: `[fast]`, `[torch]`, the tree extras, `[tune]`, `[t0]`, `[chronos]`, `[tabpfn]` and
  `[tabicl]` in one extra. `[timesfm]` and `[timestral]` (flagged licences) and `[patchtst-fm]` (resolved apart from every extra
  that holds torch) are installed by name. A build with the GIL only (TabPFN and CatBoost have no free-threaded wheels). See
  [Installation](/epftoolbox2/getting-started/installation/#every-family-at-once-all).
- **The live commands of `epf`.** `epf forecast experiment.yaml --issue today [--ensure] [--deadline 11:55] [--wait-for col=10:45]
  [--refresh never] [--dry-run] [--as-of ...]` issues one day into a live directory and exits with its status (0 ok, 10 fallback,
  20 skipped, 30 late, 75 busy, 1 error, 2 usage); `epf refit --if-due`, `epf mark-delivered --issue D --revision N --receipt r.json`,
  `epf status`, `epf monitor --windows 7,30,90 [--alert alerts.yaml]` (exit 3 when an alert fires) and
  `epf snapshot data.yaml --archive archive/ [--budget 10min] [--deadline 11:55] [--timeout 30s] [--retries 2]` (exit 0, 4 with a
  warning, 1 when a source failed or ran out of time) go with it. A workflow YAML takes a
  top-level `live:` section (`save_dir`, `deadline`, `wait_for`, `poll`, `budget`, `timeout`, `retries`, `on_failure`, `checks`,
  `grace`, `fit_missing`, `deliver`, `export`; the checks before export are the pipeline's, `live.checks` is refused) and may leave out `data_pipeline.start` and `end` (`Workflow(data_start=None, data_end=None, live=...)`:
  a live call computes the range from the models). `Workflow.forecast`, `export_result`, `refit`, `mark_delivered`, `status` and
  `monitor` are the same calls in Python. `--as-of 2026-10-21T08:45+02:00` runs a command on a fake clock from that instant, so
  sleeps pass at once, for replays over cached or offline data: `forecast` and `refit` need `--refresh never` with it and `snapshot` refuses it (exit 2); `epftoolbox2.cli.main(argv, clock=None)` runs a command in process and **returns its exit code** (the
  older commands return `None`). See [CLI Reference](/epftoolbox2/getting-started/cli/) and [Workflow](/epftoolbox2/workflow/overview/#the-live-section).

- **Live forecasts: `ModelPipeline.forecast(data, issue="today", save_dir=...)`.** One call issues one day into a live directory:
  it takes `live.lock` (status `busy`, exit 75, when held), refreshes a `DataPipeline` within a budget and the deadline, waits for
  late inputs (`wait_for={column: "HH:MM"}` or `"rules"`, polling on the clock), serves every model from its stored fits or fits it
  inline by the backtest's own lines (a forecast served over the backtest's frame is its record to the bit), applies the checks
  before export, computes the ensembles and fallbacks, and commits a revision with its input snapshot, quality, checks, refresh,
  waits and fits files; or reports `late` (30), `unchanged` (no revision when every record is identical in full, a skip's list
  and a failed check's detail included), `noop` (`ensure=True`). The issue
  status is `ok` (0), `fallback` (10) or `skipped` (20). `ForecastResult.export(path, format, grid="products")` writes one row per
  market product, the repeated autumn hour twice. `dry_run=True` writes nothing anywhere. `verify(through="serve")` probes the live
  path. Nothing about a backtest moves. See [Live Forecasts](/epftoolbox2/operations/live/).
- **A live call says what its status doesn't.** `ForecastResult.notes`, a warning each and `note: ...` lines of `epf forecast` name
  two gaps. The first call into a live directory `refit` never ran on has no fit of a `refit` model to serve, nor an older one:
  under the default `fit_missing="previous"` its forecasts are still `no_stored_fit` skips, now with the models and the way out
  named (`epf refit`, or `fit_missing="fit"`). A call issued on the spring switch day has no forecast of the skipped hour for any
  target day, at status `ok`: the note gives the delivery days and how many products of each are empty. Statuses, exit codes and
  the planned keys don't move.
- **`forecast(save_dir=None)` of a `refit` model forecasts.** Without a live directory no fit is ever stored, so
  `fit_missing="previous"` now fits inline as `"fit"` does, the backtest's record; it skipped every key. Like any fit made now it
  raises `FitTooEarlyError` while a training target isn't out.
  See [What the status leaves out](/epftoolbox2/operations/live/#what-the-status-leaves-out).
- **A row OLS, Ridge or LassoCV refuses to forecast no longer stops a live call.** A `ValueError` raised while one of them
  forecasts from its stored or inline fit (a value that is infinite once scaled, say) is that key's `fit_error` skip with the
  error's text as `detail`, as a backtest of a `refit=None` model records it, and a `FallbackEnsemble` moves on to its next rung.
- **A week of live calls, end to end.** The Live Forecasts page walks through seven issue days of one pipeline: a late source, a
  missing input, an ENTSO-E outage, a missed slot behind a hung call, a crash before the commit, a failed refit, a stale fit, a
  revised and an implausible input, a dry run, deliveries and a late call, each call's status, exit code and revision, which guard
  answers which failure, and what to schedule (refit at night, an 08:45 call with catch-ups, an 11:20 call, the monitor, the
  snapshots). The library's own test runs that week offline against a fake ENTSO-E server on a fake clock and checks that the last
  revision of each day equals a backtest over what the server held, record by record. `wait_for` names the issue rows' columns:
  `{"load_forecast_d+1": "10:45"}` waits for tomorrow's load forecast; a column no model reads there warns and names the one
  they read, and `presets.live_defaults` gives `load_forecast_d+1` and `price_exaa_d+1`.
- **A live poll refreshes faster.** The per-source cache estimated a still-published column's step from every diff of the column,
  where it uses the last one alone: about 0.07 s per cached write of a quarter-year of 15-minute ENTSO-E data, on every refresh of
  a poll. The same caps, faster.
- **`refit_from=` and `refit="once"`: train once and keep the fit for a whole period.** Every model that takes `refit` takes
  `refit_from`, a local date (`"2024-01-01"` or a `datetime.date`) that the refit calendar counts from instead of Monday
  1970-01-05: `"7D"` refits on its weekday, a `"kMS"` rule (from the first of a month) every k months from it. `refit="once"` needs
  it: each unit is fitted once on that date, on the rows of a forecast issued then (up to the day before it with
  `newest_target="d-1"`, the newest targets out by its issue time with `"published"`), and every forecast issued on it or later is
  predicted from that one fit, a network's weights included; its records are those of a `"kD"` block from the same date that covers
  the test, bit for bit. A forecast issued before it raises `ValueError` before anything is written. A model that predicts a block
  in one call predicts 7-day stretches from the date, each from the one fit. The manifest's `training_cut.refit_epoch` is the date,
  so a resume with another refuses; YAML writes it only when set; stored fits keep the one fit under the date. Nothing moves without
  it. See [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/#refit_from-and-refitonce).
- **A run warns of the predictors that have no availability rule.** Under `availability="warn"` a column with no rule counts as
  known at the issue time, and only a `no rule` row of `report.availability()` said so; a prefixed `de_price` or an
  Energy-Charts column outside a `Workflow` ran with none. The run now warns once at its start, before any fit, naming each such
  column with the models that read it and pointing to `InformationSet.with_source_rules(data_pipeline.sources)` and to
  `rules=`. It was part of the one `Availability:` warning, which now holds what is late alone. No name pattern is applied for a
  column, so a `*_price` pattern can't hand the day-ahead price's rule to a gas price. `availability="raise"` is unchanged.
  No forecast moves.
- **`ShapeModel(train_ramps="actual")` trains on the actual hourly ramps.** The default, `"forecast"`, is unchanged: a training row reads the
  base's forecast, as the issue row does. With `"actual"` a training row's regressors that read the base (the base itself, or lagged by
  hours or minutes, as the hourly ramp is) hold the target's actual hour mean at that target hour and lag, as the resolution study's
  B24_dyn was fitted, and the issue row keeps the forecast. Nothing unknown at the issue time is read (also where the target's rule changes over time: a period's newest target is capped at the hours its lagged twins reach); a lead of the base, a pooled
  learner and a learner with no regressor that reads the base are refused. The manifest records the setting only when it is `"actual"`,
  so folders written before resume as they were. No forecast of the default moves.

- **Stored fits: `ModelPipeline.refit(data, save_dir, issue="today", if_due=True)`.** Fits each model's units for an issue day
  ahead of time, on the backtest's rows and cut, and stores them in the live directory as `fits/<model>/<anchor>/units.npz` (arrays
  only, read without pickle) and `fit.json` (the configuration digest, the units, the hash of the rows read, the sha256 of
  `units.npz`, the hash of the rows read). A second call is a no-op; another configuration, kernel backend or file format refits, as do
  rows that moved since (`stale`). A fit is refused (`FitTooEarlyError`) while a training target, or an input of the newest
  training row, isn't out by its rule at the clock's now; a frame missing a newest target stores the fit marked `incomplete`. A forecast served from a stored fit is the backtest's record
  to the bit, with the engine on or off. OLS, Ridge, LassoCV and LEAR store fits (`_fit_state`/`_from_state`); every scaler has
  `state()`, `BaseScaler.from_state()` and `transform()`. The other families fit at serve time. A list of a predictor function
  that the anchor's stored fit lacks (the refit ran before an input the function switches on was out) is fitted inline at the
  anchor under the default `fit_missing="previous"`, as under `"fit"`; `"skip"` leaves it as `no_stored_fit` skips. See
  [Stored Fits](/epftoolbox2/model-pipeline/stored-fits/).
- **OLS, Ridge and LassoCV record their scikit-learn release.** Their manifests add `scikit_learn` (the release they fitted with),
  as provenance, and a resume under another release warns, every time while the file mixes them, and lists each release in the
  order first used. It isn't compared: every manifest written before has none, and comparing it would refuse to resume every
  existing results folder. The lock holds two releases now, 1.7.2 for an environment with `[patchtst-fm]` (granite-tsfm pins
  scikit-learn below 1.8) and 1.8.0 for every other, so one folder can meet both.
- **The licence is stated as `AGPL-3.0-or-later`.** The package metadata names the SPDX expression (`License-Expression`, with
  `LICENSE` shipped in the wheel) instead of the version-neutral `AGPL-3.0`: the GNU Affero General Public License v3 or, at your
  option, any later version. The licence text is unchanged.
- **One clock: `epftoolbox2.clock`.** Every time of day the library reads (`"today"` and the other date keywords, a source's
  Retry-After, manifest timestamps), every interval it times and every wait it makes for itself go through `current_clock()`:
  `SYSTEM`, the machine's, unless code runs inside `use_clock(clock)`. `FakeClock(start, *, tick=0.0)` stands still until
  advanced (`advance(seconds)`); its `sleep` returns at once, advances it and is counted in `sleeps`, so a test of a source's
  retries takes no time. What settles data (the cache's unsettled boundary, Energy-Charts' response cache, Open-Meteo's cut
  between final and provisional rows) reads the earlier of the clock's now and the machine's, so a clock ahead of real time
  can't leave provisional values in a real cache; waits on other processes (the tuner's for its workers, a results lock's) stay
  on real time. With `SYSTEM` every number is as before. A test that patched a source module's `time.sleep` must use a
  `FakeClock` now: the sources no longer import `time`. Two waits keep real time whatever the clock: a Retry-After
  given as an HTTP date is an instant on the server's clock, read against the machine's, and Energy-Charts' rate limit counts
  and waits real seconds, one limit per endpoint for the process, so a replay on a `FakeClock` against a real server keeps the
  server's limits; a test that drives that rate limit on a fake clock sets the source's `_clock` and `_sleep` (and `_wait`, its
  retries' waits, which follow the current clock). See [Clock](/epftoolbox2/reference/api/#clock).
- **A refresh with a budget: `DataPipeline.run(..., budget=, deadline=, timeout=, retries=, on_failure=)` and `last_refresh`**
  `budget` (seconds from now, on the clock) and `deadline` (an instant; a naive one in the pipeline's zone) bound the
  whole refresh, the earlier counting (`deadline="11:55"` is that time today in the pipeline's zone, on the clock, never
  tomorrow, and warns when more than 12 h past; another string needs a full date): the sources are asked one after another, each within what is left, a request only while time is left and
  with its timeout cut to it, and a wait that would end at or after the deadline (a backoff, a Retry-After, Energy-Charts' rate
  limit, another process's cache lock) is never started: the source raises `SourceTimeout` (`epftoolbox2.data.refresh`)
  instead (`skipped` when it couldn't send a request, `timeout` after). Every source is started, so a full cache hit or a
  local source needs no time. `timeout` and `retries` replace every request's own; they are run arguments, so YAML files and
  cache keys don't move. `on_failure="cache"` (with `cache=True`) gives a source out of reach (out of time, a network error,
  retries run out on 429 or 5xx) only what its cache holds, settled rows and never the last two days before now, and goes on;
  an invalid key, a missing file or a bug is raised, a source whose cache holds no row warns, and no row at all raises
  `RefreshError`. `"raise"`, the default, raises as before. `pipeline.last_refresh` is a `RefreshRecord`, also after a run that raised: per source
  its status (`ok`, `failed`, `timeout`, `skipped`), seconds on the clock, requests and retries, its error with every key of the
  pipeline's sources replaced by `***` (plain and URL-encoded), its rows and the last valid timestamp of each column; `to_dict()`
  is JSON. The retry loops of ENTSO-E, PSE, Energy-Charts, Open-Meteo and OpenHolidays are one (`data/sources/_http.py`) with each
  source's counts, backoffs, caps, timeouts and messages: a run without the new arguments sends the same requests, waits the same
  and returns the same frame (a non-retried request error of PSE and Energy-Charts is raised with no exception context at all
  now, as ENTSO-E's was, instead of a suppressed one). A full hit of the source cache takes its lock only inside each read, no
  longer across them. See [Refresh with a budget](/epftoolbox2/data-pipeline/caching/#refresh-with-a-budget).
- **Live directories: revisions visible once committed, deliveries, and readers by policy.** A live pipeline writes into a directory of its own (`live.json`), each call for an issue day a new revision of every
  model's records, numbered 1 + the highest number any line of the day carries and taken before its first record, so a crashed
  revision's number is never reused. Its records end with `issued_at`, `mode` `"live"` and `snapshot` after `revision` (three more
  Parquet columns in live parts), and the revision becomes visible only through its `committed` line in
  `issues.jsonl`, written last. Readers take each issue day from the highest of its committed revisions that their policy and
  cut-off let through and that has a record of the day: `ModelResultRef(..., policy="latest" | "first" | "delivered", cutoff="deadline")`, and
  `read_records(..., committed=..., issued_by=...)` underneath. `ModelPipeline.mark_delivered(save_dir, issue, revision, receipt,
  dry_run=False)` records a delivery (the receipt's sha256 and path) and refuses an uncommitted or unknown revision; a dry run writes
  nothing. Every write holds `live.lock`, and a call that finds it held raises `LiveBusyError` (exit code 75). `run()` and `report()`
  into a live directory, a backtest's store there, a live directory beside a backtest's results and a reader of live records that
  doesn't say what is committed all raise `LiveDirectoryError`. Live manifests (`"mode": "live"`) compare the configuration and the
  information set, not the data. `ForecastSource` reads a live upstream: each key from the newest revision committed by `available`
  (else the issue time) on its issue day; give a live upstream `available` at or after its deadline, or it warns. Each issue day
  of a model's live records is read from one revision, never a key of an older one, and the default cut-off fails closed where no
  deadline is recorded. Backtest records, readers, manifests and Parquet parts are bit for bit as before (the live columns are in
  live parts alone). A JSONL store now writes records saved after its `flush()` (they were dropped; no backtest saves any), and
  saving into a closed store raises. See [Live records](/epftoolbox2/model-pipeline/caching/#live-records).
- **`ModelPipeline.monitor`: how a live directory's forecasts did, skill first.** `monitor(data, save_dir, *, windows=(7, 30,
  90), benchmarks=None, policy="latest", cutoff="deadline", backtest=None, alerts=None, target="price")` reads a live directory and
  writes nothing, and returns a `MonitorReport` (`tables()`, `by_window()`, `daily()`, `rungs()`, `quality()`, `alerts`). Each key is
  read from the revision `policy` names (`"latest"`, `"first"`, `"delivered"`) of those committed by the cut-off; its actual is the
  data's value at the same period `horizon` local days after the issue day, scored once the target's rule says it is out on the
  clock. Per member and window: forecasts, MAE, RMSE (pooled and the mean of daily RMSE), bias, level (the mean of |daily mean
  error|), shape (MAE after removing each day's mean error), skill against each benchmark (MAE ratio on common keys, with the
  count, the days and the days won), participation and delivered shares, rung counts per policy, the score on fallback days,
  input-quality days and, with `backtest=`, the live/backtest skill ratio on matched target days, all through `LossPanel` on
  common keys. A live/backtest ratio is on the forecast keys both hold; `data` is converted to the zone the members' manifests record;
  `check_failed` keys and days are counted and warned about; `"delivered"` takes the delivered revision whenever its delivery was
  recorded (`LiveStore.visible` keeps asking for it by the cut-off); only the weekdays the pipeline issues on are due; `days_`, `wins_`
  and `for_days` count issue days (run dates); a day no rung served is a skipped day. `alerts` (a list of mappings or a YAML file: `skill_above` for n days, `participation_below`, `delivered_below`,
  `rung_at_least`, `stale_input`) fire into `report.alerts`. `LossPanel` gained `day_ids` and `run_days`. Nothing that exists moves:
  backtests, records and tables are bit for bit as before. See [Monitoring](/epftoolbox2/operations/monitoring/).
- **Snapshot archives and `ArchiveSource`: what the sources returned, when, replayed as an honest vintage.**
  `SnapshotArchive(path).record(data_pipeline, days_back=3, days_ahead=2)`, run by a job you schedule (cron, a systemd timer, SLURM:
  the library schedules nothing), fetches every source over the whole local days around today, bypassing every cache, and stores
  each frame as returned with a catalog line: when its answer was in hand on the clock, the range, rows, sha256 and the source's
  cache config, never a secret (a frame or line holding the source's or the environment's key is refused). `first_seen(column)`
  gives each cell's first fetch with a value, `rewrites(column)` each change between fetches. `ArchiveSource(path, source,
  known_at="11:45", days_before=1, timezone="Europe/Brussels", columns=None, prefix="archive")` gives each delivery day the values
  of the newest fetch by `known_at` on the day `days_before` before it, with the rule `published(known_at, days_before, timezone,
  vintage="snapshot")`, which `with_source_rules` puts before every other rule (one naming its columns raises, a pattern matching one warns;
  a name with a built-in rule of the live API warns when read). A fetch with no rows or fewer columns exits `EXIT_WARNING` (4).
  `record_snapshot()`
  records a pipeline YAML for a scheduled job. Both take `budget`, `deadline`, `timeout` and `retries`, as `DataPipeline.run` does. Only an
  answer that came whole is stored: a source that failed, ran out of the time (`timeout`) or got none of it (`skipped`) is a catalog line
  with its `error`, `requests` and `retries` and no frame, the recording exits 1, and a replay reads the source's newest whole fetch before
  it, as if that recording had never run. Nothing that doesn't read an archive moves. See
  [Snapshot Archives](/epftoolbox2/operations/snapshots/) and [ArchiveSource](/epftoolbox2/data-sources/archive/).
- **Checks before export: `ModelPipeline(checks=ForecastChecks(...))`.** Each model's forecasts of a target day are checked before
  anything uses them: `periods` (every period the clock gives the day: 23, 24 or 24 hours, 92, 96 or 96 quarter-hours, the autumn
  hour one period; one at `"1D"`), `finite`, `range=(low, high)`, `not_constant` and `max_step`, on the predictions and the clock,
  never an actual. A day that fails has `check_failed` skip records in place of its forecasts, with the failing checks in `detail`,
  counted in `forecast_counts()` and the manifest, so a `FallbackEnsemble` serves it from its next rung and an average counts it as
  `member_missing`. Off unless set (`checks=None`: every file and number as before); when set, backtests apply them too, so a
  rung's backtest score counts its failures. The manifest records them and a resume with others raises; a day a resume completes is
  checked with its forecasts on file, overruled one revision up when it fails. Saved to YAML (`checks: {class: ForecastChecks,
  params: ...}`), and a `Workflow`'s `model_pipeline.checks` sets them. See
  [Checks Before Export](/epftoolbox2/model-pipeline/checks/).
- **`FallbackEnsemble`: a ladder of forecasts for the mornings an input is late.** `FallbackEnsemble(members, per="day", name=...)`
  takes each (issue day, horizon, target day) whole from the first member whose forecasts of every planned key of that day exist
  with a finite prediction (the clock's keys: 23 hours on a spring day), so a delivered day is never stitched from two models;
  `per="key"` takes each key from the first member that has it. A skip record is no forecast (`check_failed` among them, from
  checks before export), and a day no member serves is `member_missing`; so is the day after a spring switch for every rung
  reading `price_d-1`, so end a ladder with a rung that doesn't. `report(allow_missing=True)` passes over a member without results,
  with a warning. Its records are the member's with `rung` and `member`, `status` `"ok"`, computed from stored results like an
  average, in backtests and live alike. `report.rungs(name)` gives per rung the days and forecasts it served, its MAE there with the
  count it is over, its and the rung-0 member's MAE on the keys both hold (identical keys, with the count) and each member's own MAE.
  `ModelPipeline.frozen(save_dir)` returns the pipeline with every `top=` ensemble replaced by a plain `AverageEnsemble` of the
  members chosen for the newest segment, chosen again from the members' results on validation alone, after comparing each member's
  manifest with the pipeline's model of its name (its `training_cut`'s refit, mask and newest-target settings too; a predictor
  function's fingerprint only warns), in `frozen_choices`. The frozen average has the new `chosen_through` (saved to YAML): it makes
  no forecast issued on or before the last day its choice read, counted as `chosen_in_sample`, and neither does any ensemble made of
  it, so a frozen pipeline run over the study's days is never scored in sample. Nothing else moves: without a fallback or `chosen_through` every
  record, manifest, YAML file and table is bit for bit as before. See [Fallbacks](/epftoolbox2/model-pipeline/fallback/).
- **`TabPFNModel` and `TabICLModel`: in-context tabular regressors, one extra each.** `pip install 'epftoolbox2[tabpfn]'` (or
  `[tabicl]`), then `epf weights fetch TabPFNModel` (TabPFN v2's regression weights, Prior Labs License 1.1 with its "Built with
  PriorLabs-TabPFN" attribution; only the v2 weights are ever used) or `TabICLModel` (TabICLv2, BSD-3-Clause). Each fits one model
  per period, horizon and refit day (728 days of context, weekly, the target as the Invariant, raw inputs) and predicts a refit
  block's issue days in one call; the forecast is the median. Their packages are imported by a worker's first fit, never by
  `import epftoolbox2`, a data pipeline or building, saving and loading the classes. The manifest compares the package's and torch's
  versions, the weights' sha256 and the device type; a package's error stops the run. `MitraModel` is not shipped (its 1,000-bin head
  needs patches of AutoGluon's internals). See [In-Context Models](/epftoolbox2/models/in-context/).
- **`target_transform="none"`: a pooled tree fits the raw target.** `HistGBModel`, `LightGBMModel`, `XGBoostModel` and
  `CatBoostModel` take a keyword-only `target_transform`: `"per_period"` (each period's own Invariant, the default and the only
  behaviour before), `"pooled"` (one Invariant over every row) or `"none"`, with which the estimator fits the stacked targets as
  they are and its prediction is the forecast (`scalers.target.RawTarget`). A solar capacity factor (`normalise_by`) can be better
  fitted raw: a reproduction of a solar and wind study found its pooled `HistGBModel`s up to 21 % worse in MAE through the
  per-period Invariant than the study's raw fits, and within 2 % of them with the raw target (the boosted trees weren't measured).
  Without each period's median put back, only the inputs tell the periods apart: list `"period"` or per-period predictors. `periods="each"` transforms its targets with `scaler=` and refuses another value. The default
  moves nothing: it is written to YAML only when set and kept out of `model_params`, and the manifest's `target_transform` field,
  compared on resume, records `"none"`. A `ResidualModel`'s pooled learner applies its own to the residuals. A day or pooled unit
  of your own takes `target_transform = "none"` too (a day unit `"per_period"` or `"none"`: `"pooled"` on a day unit, which it
  ignored, now raises). `TorchModel` and its presets train on each period's Invariant and refuse another value. See
  [Target transform](/epftoolbox2/models/trees/#target-transform).
- **`ForecastSource`: another pipeline's stored forecasts as an input.** `ForecastSource(path, model, column, horizon=1,
  available=None)` reads one horizon of the forecasts a `ModelPipeline` stored in `path` (JSONL or Parquet, bit for bit the same
  frame) and puts each at its target instant, the slot of its target date in the upstream's data zone (both rows of a repeated autumn
  slot, none of a skipped one; a daily run's value at its new `daily_stamp`, which every `freq="1D"` manifest records now, as
  provenance). Lag it like any other column: `solar_fc_d+1` is the forecast for D+1 issued on D. `with_source_rules` (so every
  `Workflow`) gives it the rule `published(issue time, days_before=horizon, timezone=issue zone, day_zone=data zone)` from the
  upstream's manifest and registers its upstream (`InformationSet.chained_inputs()`); that rule comes before every rule, assumption
  and pattern, and a rule naming the column is refused. A downstream model that reads it counts the rows its fits read (of the periods
  that read it) without a value of it, warns once per column at every level and refuses at `"raise"`, naming the upstream issue days
  that would cover them; an upstream that listed late inputs, or whose listing doesn't vouch for every forecast it stored (level
  `"none"`, `"raise"` with `unknown` other than `"raise"`, resumed under other rules or unverified, forecasts outside the test period
  it describes), makes its column `late upstream` (listed at `"warn"`, refused at `"raise"`). Its manifest records `chained_inputs`,
  and a resume refuses another upstream model, horizon, issue time or zone, data zone or `available`. A resume under another
  information set keeps the earlier listing under `availability["stored_under_other_rules"]`, for every model. The source refuses an upstream without an issue time or a named zone, live records (`issued_at`), and a horizon it
  lacks (`UpstreamError`). It has no per-source cache; a new `DataSource.content_digest()` hook makes the single-file cache fetch
  again after the upstream changed. See [ForecastSource](/epftoolbox2/data-sources/forecast/) and
  [Chaining Pipelines](/epftoolbox2/model-pipeline/chaining/). No existing record, listing or table moves; only daily manifests gain
  `daily_stamp`.
- **Generation inputs: `SolarGeometryTransformer`, `RollingStatsTransformer` and built-in rules for them and the installed
  capacity.** `SolarGeometryTransformer(locations, weights=None, freq="1h", prefix="", night_below=-0.05, algorithm="meeus")`
  adds `sun_elevation` (degrees, no refraction), `sun_sin_elevation`, `clear_sky_ghi` (Haurwitz) and `is_night` at the middle of
  each period, read at the row's UTC instant (each row of the repeated autumn hour gets its own), over one site or the weighted
  mean of several; `"meeus"` is the NOAA Solar Calculator's equations, astral's, and `"spencer"` the fractional-year series the
  renewables study used, up to about 0.5 degrees off near the equinoxes. `RollingStatsTransformer(column, window_days=365,
  stat="max", lag_days=1, min_days=None, freq="1h")` adds `{column}_roll{W}{stat}_d-{lag}`, the statistic of the column's complete
  days over the W local days ending `lag_days` before the row's, NaN where fewer than `min_days` of them are complete (all of them
  by default, so a window reaching before the frame's first day, or holding a missing hour, has no value and the forecasts that read
  it are skipped and counted): the study's capacity proxy is `generation_solar_roll365max_d-1` with `min_days=60`. Both refuse rows
  further apart than `freq`. The information set gives the four solar columns static rules by their exact names (a prefixed
  transformer's through `with_source_rules`, which a `Workflow` now calls with its data pipeline's transformers too), and
  `installed_capacity_*` a rule that knows a date's value at 00:00 seven days before it, in the data's zone (`latest_revision`; a
  an `EntsoeSource`'s through `with_source_rules`, in its market's zone): A68 is due a week before its year, so a lead of up to 7 days is known
  and a longer one, which can reach next year's value, is late. Those columns had no rule: a model that read them was refused at
  `"raise"` with `unknown="raise"` and listed as `no rule` at `"warn"`. A rolling column is judged by the rule of the column it was
  built from at the last slot of its window's newest day, and under rules over time when every day of the window is. See
  [Generation Targets](/epftoolbox2/model-pipeline/generation/).
  - **A column of yours named like a rolling statistic is judged as one.** A name that ends in `_roll<N>min`, `_roll<N>max` or
    `_roll<N>mean` before its shifts (`load_roll24mean`, `load_roll24mean_d-1`) now takes the rule of the column before
    `_roll<N>` and is judged at the last slot of the N-day window ending on its row's day, where it was judged at its own row's
    period, or had no rule. That can only call it later than before: a 24-hour rolling mean of realised load that your rule
    called known at 09:00 is now late on the issue day (a false refusal if it was a window of hours, never a leak). Rename such a
    column: a rule in `rules=` on its own name sets its timing, as for a day aggregate, but it is still read at the last slot of
    its newest day.
  - No record or table of a model that reads none of these columns moves; one that does lists them as known where it listed
    `no rule`.
- **`day_zone` on `Availability.published` and `daily_close`.** The delivery day as a date of another zone than `timezone`: a zone's
  name, or `"data"` for the data's (the later of the data's and the issue zone's date on a frame in another zone), the publication
  instant staying `time` in `timezone`; validity periods read the same day. `None`, the default, is every rule as it was, and YAML
  writes it only when set. See [Information Set](/epftoolbox2/model-pipeline/information-set/#delivery-days-of-another-zone).
- **Hour aggregates and the day's peak as inputs: `PeriodStatsTransformer` and `DailyStatsTransformer(stats=[..., "peak"])`.**
  `PeriodStatsTransformer(columns, period="1h", stats=("mean", "dev"), freq="15min")` adds `{column}_hour_mean`, the mean over the
  hour's slots on every row of the hour (NaN unless all are there), and `{column}_hour_dev`, the row's value less it; hours are the
  local clock's, the repeated autumn hour two hours of four quarter-hours, the skipped spring hour none. `DailyStatsTransformer`
  takes `"peak"` in `stats` for `{column}_day_peak`, the mean over `peak_hours=(8, 20)` (local, the end left out: the block of
  `report.aggregate("1D", agg="peak")`), on whole days only. The information set judges an hour aggregate at the last slot of its
  hour (10:45 for 10:00 to 11:00), in the occurrence of a repeated hour its row is in, by the rule of the column it was built from:
  the shape of a day-ahead forecast is known with it, that of a realised series only after its hour. `_day_peak` is judged at the
  day's last slot like `_day_max`. Both are in YAML and the TUI. See [PeriodStatsTransformer](/epftoolbox2/transformers/period-stats/)
  and [Information Set](/epftoolbox2/model-pipeline/information-set/#hour-aggregates). `DailyStatsTransformer`'s default statistics,
  and every existing verdict, are as before; a saved data pipeline writes `peak_hours` only when it isn't `(8, 20)`, so files saved now load in earlier versions.
  `DailyStatsTransformer` now refuses an index with a timestamp twice (a duplicated row could make a day with a missing slot look
  complete).
- **`ForecastSource(agg=)`: a day statistic of another pipeline's forecasts.** With `agg="min"`, `"max"`, `"mean"` or `"peak"` the
  source emits `{column}_day_{agg}`, the statistic of the forecasts of each target date of the upstream's data zone on every row of
  the date, bit for bit what `DailyStatsTransformer` makes of the plain column in that zone, taken over whole dates before the range
  is cut; a date with a missing forecast is NaN. Its column takes the source's rule under its own name: all forecasts of a date are
  issued at one instant, so the statistic is known exactly when the latest of them is, in every zone. The downstream's coverage
  check doesn't count the dates no upstream can complete (the day after a spring switch has no 02:00 forecast at horizon 1), and
  its manifest's `chained_inputs` records `agg` and each coverage entry `let_off`, the rows left out. A daily upstream is refused.
  A saved pipeline writes `agg` only when set. See
  [ForecastSource](/epftoolbox2/data-sources/forecast/#a-day-statistic-agg).
- **Hyper-parameter search: `run(validation_every=k)` and `tune.BayesSearch` (`[tune]` extra).** `ModelPipeline.run(...,
  validation_every=k)` issues on every k-th day of a fixed validation window, counted from its first day: each forecast is the full
  run's, bit for bit, the other days are neither forecast nor planned, the test window is never thinned, and the manifest records it
  (only when it isn't 1) and refuses a resume with another value. `tune.BayesSearch(make, space, sampler="tpe", n_trials=100,
  seed=0, rungs=[...], keep=1/3, warm_start=None, storage=None)` proposes settings with Optuna, scores every trial on the validation
  period alone (the frame cut after its end, so no target of the test period is scored, `test=` refused) at rungs of fewer days
  and seeds, promotes the best share, compares trials on identical keys, and returns ordinary models (`result.best(k, seeds=)`,
  named `{name}_bayes_00`, ...) whose manifests record where they were chosen; a run testing one on or before its search's
  validation end raises. `result.save()` is the record of a search; `epf tune search.py --workers N` runs it in parallel processes
  on a shared journal file, and `epf tune --requeue JOURNAL...` puts back trials of killed workers. `report.choices()` gains
  `kind`, `candidates`, `test_mae` and `gap` columns, and a row per model a search chose. See
  [Hyper-parameter Search](/epftoolbox2/model-pipeline/hyperparameter-search/).
- **`ShapeModel`: the 15-minute shape on a stored hourly forecast.** `ShapeModel(base, learner, *, period="1h",
  native="distinct", min_native_days=None, name="Shape")` in a 15-minute run trains its learner on each row's target less the mean of the target over
  its hour's quarter-hours on its target date (built by the targets' own calendar shift, NaN unless the hour is whole), on natively
  15-minute target dates only (`"distinct"`: a date with an hour of quarter-hours that aren't all equal, so not a step-filled hourly
  one; or the first such date, `native="2025-10-01"`), and forecasts the issue row's `base` plus the learner's forecast. `base` is
  the hourly forecast stepped over its quarter-hours, a [chained column](/epftoolbox2/model-pipeline/chaining/#a-15-minute-shape-on-an-hourly-forecast)
  (a warning says so where it isn't one), judged by the information set on the issue row and checked for a late upstream; the
  learner (`OLSModel`, `RidgeModel`, `LEARModel`, a pooled tree, with a list of names) brings its window, refit rule, scaler,
  newest target and mask rule, and an intercept-only one (`LEARModel([], scaler="standard")`) is the per-slot mean deviation. A
  fit whose window reaches before the first native date is skipped as `too_few_native_days` unless it has `min_native_days` native
  days (by default its window's length), with a warning naming the issue days; `explain()` shows the base apart, and a base named
  `{target}_hour_mean_d+k` is refused. The
  resolution study's B24_dyn and B24_static, with the shape trained on out-of-sample hourly forecasts where the study trained on
  actual ramps. In YAML (the learner nested); not in the TUI, an engine group or a `PooledModel`. See
  [Shape Model](/epftoolbox2/models/shape/). No other model's frame, record or manifest moves.
- **Generation targets: `normalise_by`, `bounds` and `zero_when` on every model that fits period or pooled units.**
  `normalise_by="capacity_d+{horizon}"` divides each training row's target by its value of the column (a row without a positive one
  drops out) and multiplies the forecast by the issue row's (a forecast without one is `missing_test_predictors`, with one at or
  below 0 the new skip reason `non_positive_scale`); `bounds=(low, high)` clips the forecast after that, in multiples of the scale
  with `normalise_by` (the renewables study's `(0, 1.05)`), in target units without, either side `None`;
  `zero_when="is_night_d+{horizon}"` makes a forecast 0 with no fit where the issue row's value is 1, its record `coefficients`
  `[]` and `detail` `"zero_when"`, decided after the skips of the training rows and of the issue row's inputs and before the scale
  and the fit (so a night with no capacity reported, or a fit that fails, still gives 0); a value other than 0, 1 or missing on an
  issue row raises. They are model parameters, so a benchmark beside the model stays as published; `NaiveModel` takes `bounds`
  alone. The columns are inputs the model reads, never regressors: `normalise_by`'s judged by the information set as a predictor
  (on the training rows too, for a rule over time), `zero_when`'s on the issue row alone, both listed at `"warn"` and refused at
  `"raise"` when late; hashed in the manifest, whose `model_params` record the three where set (compared on resume), and listed by
  `explain()`. `verify` perturbs the scale as a predictor and flips the flag's unknown values (0 to 1 and back), runs its copies
  without `bounds`, and doesn't ask a forecast of 0 to move under its control. A model with any of them never runs in an engine
  group. Day units, models that read series and models that fit nothing (bar `bounds`) refuse them, and they aren't supported on a
  `ResidualModel` or on the model a `PooledModel` pools. With all three `None`, the default, no record, manifest or table moves.
  See [Common Parameters](/epftoolbox2/models/common-parameters/#generation-targets).
- **What a sequence model reads, cut by the information set (internal).** Sequence models (the foundation models) read series, not lagged
  columns: `epftoolbox2.models._history` gives each forecast the target's context of a fixed number of steps in physical time,
  ending at its newest value known at the issue time (at the end of D-1 at the latest under `newest_target="d-1"`, the default),
  its past and known-ahead covariates on the same steps (the known-ahead ones to the end of the target day), and the (date, period)
  each step ahead forecasts. The cut reads every value through the per-cell rule `verify`'s probe perturbs by, and `verify` runs
  such a model on the frame cut after each target day. Its `report.availability()` has one row per series it reads, with how far
  it is read and the series' vintage class in two more columns, `newest` and `vintage`, which only such a model's rows bring; the
  terminal exporter shows its series read in time in a table of their own. A resume compares every series' rule, the issue time
  and zone, and what the last issue day reads after `test_end`. Nothing of a model of predictors moves. See [Extending](/epftoolbox2/reference/extending/#sequence-models-series-instead-of-rows-internal).
- **The `[torch]` extra and `epftoolbox2.nets`.** `pip install 'epftoolbox2[torch]'` installs torch (`uv.lock` takes it from
  PyTorch's CPU index); `epftoolbox2.nets` has `MLP(n_inputs, n_outputs, hidden=(256, 128), dropout=0.0, activation="relu")`, a
  counter-based `Dropout(p)` (its mask a hash of the member's key, the step, the layer and the element), `Linear(in_features,
  out_features)` and `Activation(name)`, the layers the neural-network families stack. Their trainer: members
  of a fit in a loop or in padded stacks, each member's numbers its own (alone, in a stack of any size or order, with other
  learning rates), early stopping on a random share of the member's own training days with the best weights restored (a member
  that never had a finite loss there counts as failed), TF32 off and torch's threads set for each fit and put back after it,
  torch's threads (and its bundled MKL's) pinned in each worker process, one per worker where the pool forks. Nothing of the core imports torch, and no
  record, manifest or table of a core model moves. See [Neural Networks](/epftoolbox2/models/neural-networks/).
- **A network's trained weights: `run(save_dir=..., save_weights=True)` and `load_fit`.** Each fit of a `TorchModel`,
  `MLPHourlyModel` or `MLPDailyModel` that trained is written to
  `<save_dir>/<name>.weights/<anchor>_h<horizon>[_p<period>]...pt`: every seed's weights, the fit's training rows
  (dates, raw inputs and targets), its scaler and target transform. `epftoolbox2.models.load_fit(path)` rebuilds the
  seeds, and `SavedFit.predict(x)` forecasts as the run did: to the bit from the rows the run predicted in one call for
  a fit trained in a loop (the default on a CPU), up to float32 rounding for one trained in a vmap stack. `load_fit`
  raises when a rebuilt network doesn't give the trained one's outputs (its module or a scaler changed since), and a run
  stops rather than write another fit over the file of forecasts stored already.
  `saved_fits(save_dir, model)` lists a model's files. Nothing a run stores changes, manifests included. In a `Workflow`
  the key is `model_pipeline.save_weights: true`. See
  [Trained weights](/epftoolbox2/models/neural-networks/#trained-weights).
- **`verify` checks determinism and what else is in a forecast's call.** `ModelPipeline.verify(..., rerun=None, co_batch=None,
  device=None)`: the rerun runs each sampled issue day twice first, each run from other seeds of the global generators, and a
  forecast that differs at all makes the model `inconclusive` (`nondeterministic`), never `ok`; on such a day a move under the
  probe is a `leak` only beyond 100 times the day's rerun difference (`NOISE_MARGIN`). The co-batch check runs the probe once more
  over runs widened to the other items of the call that predicts the issue day's forecasts (the other days of a refit block a
  model predicts in one call, or of a batch), with the probe's perturbation (a row after D read as of its own issue day, so a
  later row's `weather_cutoff` or `as_of` forecast is unknown), so a forecast that reads what it can't know through
  another item of its call is a `leak`, which the probe alone misses where the call is made of the run's own days. Both are on
  by default for the models that predict several items in one call (`_predicts_together`, or naming them with
  `_co_batch_items(run_day)`) or have a card (the model families that need an extra or weights), and off for every other. `device` sets an attribute
  named `device` on the models that have one (`report.devices`; a warning when none has). `epf verify` takes `--device`,
  `--rerun`/`--no-rerun` and `--co-batch`/`--no-co-batch`. `VerifyReport.table()` gains the columns `rerun` and `co_batch`,
  between `control moved` and `status`, empty for every model without them: **no status or other column moves**. `co_batch_probe`
  joins `leakage_probe` in `epftoolbox2.information_set`, and `leakage_probe` and `positive_control` take `span=`. See
  [Verifying a Pipeline](/epftoolbox2/model-pipeline/verification/#rerun-and-co-batch).
- **Several zones in one run, and `PooledModel`.** `ModelPipeline.run(data={"PL": df_pl, "FI": df_fi, ...})` runs every model once
  per zone on that zone's frame, in its own time zone, into `save_dir/<zone>/`, and returns a `PanelReport` (one `EvaluationReport`
  per zone, `summary()`, `forecast_counts()`, `choices()` and `availability()` with a `zone` column, `log_gain(benchmark, by=...)` and
  `cells_lost(benchmark)` with every model scored on the same cells and keys by default (`common=True`), `PanelReport.concat` for
  several targets); the run writes `save_dir/zone_run.json`, which alone makes `report(save_dir)` (and `epf report`) one of zones,
  refusing a zone whose folder is gone, and `verify` takes the dict too, each zone with its own positive control. A plain model in such a run is its run on the zone's frame alone, bit for bit. `issue_timezone="data"`
  issues each zone at the issue time on its own clock (on one frame, the frame's zone written out). `PooledModel(model, over=("zone",),
  zone_feature="onehot", missing="raise")` fits one model over every zone, each zone's rows standardised within its own fit, and
  judges every zone's training rows as of the earliest issue of the day; each zone's manifest records `pooled`, compared on resume.
  **No existing number moves**: a run of one frame, its records, manifests and tables are as before, and so are the goldens. See
  [Several Zones](/epftoolbox2/model-pipeline/zones/) and [PooledModel](/epftoolbox2/models/pooled/).
- **A model can predict a refit block in one call.** A model class that defines `_predict_block(fitted, rows)` (a prediction and a
  coefficient list per row) has each refit unit fitted once and predicted in one call: the issue rows of every day of the unit's block
  that the frame has with finite inputs, whichever days the run forecasts, padded to the rule's nominal length (7 rows for `"7D"`, 31
  for `"1MS"`) with copies of the first, each forecast taken from its own row. A forecast is then the same to the bit alone, in its
  block, from any `test_start` and after a resume. It is for the in-context models, whose call costs as much for one row as
  for a week of them; `block_predict=False` predicts one row at a time, and the manifest records which. Such a class gets
  `_predicts_together` and `_co_batch_items` (the other days of the block), so `verify`'s co-batch check runs on it by default,
  and that check also runs the issue day on the frame cut after its date and requires the same forecasts to the bit
  (`issue_day_cut`, `CutResult` in `epftoolbox2.information_set`): a forecast that depends on which later days its call holds
  is a `leak`. **No model that existed before defined it, and none of their numbers moves.** See [Extending](/epftoolbox2/reference/extending/#predicting-a-refit-block-in-one-call).
- **Day and pooled units: one fit of every period of a day at once.** A model class sets `_unit_kind = "day"` (rows are local dates,
  the outputs the P periods of the target day: `_fit_days(x, y, y_mask)` and `_predict_days(fitted, rows)`) or `"pooled"` (the
  (date, period) rows of every period, one output, with `period` a feature when a list names it: `_fit_model` and `_predict_block`,
  and `target_transform="per_period"` or `"pooled"`), for the neural networks and tree models. A unit is fitted on the refit
  calendar, with dates as rows and `training_span` as for any model (under `newest_target="published"` each period on the W dates
  of its own period unit); a slot with no target (the hour a spring switch skips, the repeated autumn hour) is masked and drops out
  of its period alone;
  each period's targets get their own Invariant (`epftoolbox2.scalers.target.MultiTargetAsinh`); and each unit predicts every issue
  day of its block that the frame has in one call of the block's nominal length, so a forecast is the same alone, in its block,
  after a resume and whatever the test start or the data's end. A day unit's predictors must hold one value per local date: a
  column that changes with the period (`price_d-1`) raises before any fit, naming its daily profile (`price_h00_d-1 …
  price_h23_d-1`), on every date the run's fits train on (an issue date's input is its last row's value; `verify` checks the whole
  frame). A list may change with the horizon and the issue day, not with the period. Manifests of such models record
  `unit_kind` and `target_transform`, compared on resume; `verify` runs the co-batch check and the cut frame on them by default.
  **No model that existed before is one, and none of their numbers, records or manifests moves.** See [Extending](/epftoolbox2/reference/extending/#day-and-pooled-units).
- **Model cards, weights and the pre-flight, for the families that need an extra or pretrained weights.** A family declares a
  `ModelCard` (licence, commercial use, revenue cap, attribution, corpus and its end, release, runtime packages with their pins, weight
  files with their sha256). `ModelPipeline.run`, each `Workflow` array task (before its data pipeline), `epf run` and `verify` (each
  model verified, before any probe) check every model first and raise one error naming every missing extra, runtime package outside its pin and missing or changed weight file
  (`MissingWeightsError` or `MissingExtraError`; `MissingExtraError` takes an optional message and pickles with it). Weights never
  download during a run: `epf weights fetch` downloads a card's files into `EPFTOOLBOX2_WEIGHTS_DIR` (default
  `~/.cache/epftoolbox2/weights`), verifies their sha256 and needs `--accept <licence>` for a non-commercial or revenue-capped
  licence; `epf weights list` and `epf weights verify` show and re-hash the cache. A carded model's manifest adds `card` (provenance)
  and `runtime` and `weights` (compared: another runtime version, commit, device type, thread count or weight hash refuses a resume).
  `report.provenance()` lists each carded model's licence, weights, runtime and the contamination verdict of each window (`clean`,
  `clean (released before)`, `possibly contaminated`, or the card's own), and the terminal, CSV (`<stem>.provenance.csv` next to its file) and Excel
  ("Provenance" sheet) exporters print it. `epftoolbox2.verify()` adds a table of extras and of the weights in the cache.
  `BaseModel._engine_ok = False` keeps a family out of the engine whatever it defines. **Nothing of the core models moves**: no
  shipped model has a card, so their records, manifests, tables and exporter files are as before. See
  [Licences and Weights](/epftoolbox2/models/licences-and-weights/).
- **Scoring by period: hourly and block aggregates, the shape within the hour, normalised MAEs, breakdowns by a data column.**
  `report.aggregate("1h", agg="mean")` turns 15-minute results into hourly ones (an hour counts with all four quarter-hours finite;
  dropped hours are `incomplete_hour` in its `forecast_counts()`), and `aggregate("1D", agg="peak")` / `"offpeak"` scores the mean over
  `peak_hours=(8, 20)` (local, the end left out) or the rest of the day, a block counting when every period of it the day's clock has
  is finite. `report.error_split()` divides a 15-minute model's squared error into the day's level, the hour profile and the shape
  within the hour. New evaluators: `ShapeMAEEvaluator()` (the error of the within-hour shape; NaN on hourly and daily results),
  `NMAEEvaluator()` (MAE over the mean actual on the same forecasts) and `ScaledMAEEvaluator(column)` (mean |error| over a source-data
  column such as capacity, with a `left out` count), all in YAML and the TUI. `report.by_column(column, bins=None)` groups forecasts by
  a column of the source data at the target row (a 0/1 flag such as `is_night`, or bins of a price), joined as
  `CsvExporter(extra_columns=)` joins, from a source in the results' time zone, which `CsvExporter(extra_columns=)` now checks too (a UTC frame under Europe/Berlin results gave every row another hour's value). A column an evaluator reads is checked before any fit, and `Workflow.report()` (`epf report`) loads the data for it. **No existing number moves**: the four daily aggregates, every table and the goldens are bit
  for bit as before. They reproduce the resolution study's R1 table (MAE15, MAEh, shape MAE, the error split), its DM list and R3's
  derived daily rows, and the renewables study's price and generation tables, from the studies' stored forecasts
  (the reproduction pages, such as [Resolution Study](/epftoolbox2/reproductions/resolution/#tier-s-the-published-tables-from-the-stored-forecasts)). See [Working with Results](/epftoolbox2/model-pipeline/results/#hourly-aggregates-shape-and-the-error-split).
- **`ResidualModel` and `HistGBModel`: a base model's forecasts corrected by gradient boosting.** `ResidualModel(base, learner,
  training_window="expanding", refit="7D", warmup=None, name="residual")` runs its own copy of a base model (a model, or the name of
  one added to the pipeline before it) over a warm-up, stores its out-of-sample forecasts in `<name>.base.jsonl`, and fits the
  learner, `HistGBModel` by default (scikit-learn's histogram gradient boosting over the pooled (date, hour) rows, with the
  research's defaults), on their residuals; the learner's predictors may name the base's forecasts (`base_fc_d+{horizon}`,
  `base_fc_hHH_d+{horizon}`), and `presets.tree_predictors` gives the research's inputs. On the research's DE_LU and AT years a LEAR-BIC
  base with boosted residuals was about 4 % below LEAR's window average. A base that is a `ResidualModel`, a `PooledModel` or reads
  series is refused. Nothing of a model without it moves. See [Residual Model](/epftoolbox2/models/residual/).
- **`LightGBMModel`, `XGBoostModel` and `CatBoostModel`: gradient-boosted trees, one extra each.** `pip install
  'epftoolbox2[lightgbm]'` (or `[xgboost]`, `[catboost]`; `[gbm]` is the first two). Each fits one tree model per horizon and refit
  day over the pooled (date, hour) rows of every hour (`periods="pooled"`, the default) or one per hour (`"each"`), at the research's
  settings: absolute error, an expanding window, weekly refits. They build, save and load without their package, and the pre-flight
  names a missing one. The manifest compares the package's version, the thread count of a fit (`threads`, 1; more than one is
  refused where workers fork, on Linux and macOS) and XGBoost's `device`; a package's own error stops the run.
  Each is also a `ResidualModel` learner, whose learner stage now runs with its learner's processes. See
  [Gradient-Boosted Trees](/epftoolbox2/models/trees/).
- **Torch stacks: the networks of an `add_model` loop trained together.** `ModelPipeline.run` trains the torch models of a run
  whose fits are stacks on their device (`stack="vmap"`, or `"auto"` on a GPU) and that share a stack key (the module and its
  parameters but `dropout`, `output`, training window, refit, loss, batch size, epochs, patience, early stopping, weight decay,
  device, `tf32`, `pad_to`) in stacks of `pad_to` networks on one device, after the engine groups and whatever `engine`. Speed
  only: each model's records and manifest are its own run's to the bit, alone, in any loop, order or `models_per_task` split and
  after a resume, on a GPU for any module and on a CPU for `nets.MLP` (the presets) with the `"l1"` or `"mse"` loss, the only
  models a CPU stacks (a module's own `torch.sigmoid` or power can give a CPU stack's last slot other last bits); a module whose
  structure is drawn from torch's generator when built trains alone, and one that no stack can compute (weights read from a
  plain list, a plain attribute that `forward` changes) trains in a loop, with a warning; a network that diverged makes its own fit's forecasts
  `fit_error`s and moves no other. Nothing moves for a model whose fits are a loop (`stack="auto"` on a CPU, the default there)
  or whose key is its own. `TORCH_STACKS=off` runs each model on its own, `TORCH_STACKS=check` also trains a sample of the
  stacked fits alone and records the comparison as `stack_check` in the manifest, and `TORCH_STACK_MEMBERS` sets the networks
  a job holds at least; `ModelPipeline.run` refuses either variable it can't read before any model writes. See
  [Neural Networks](/epftoolbox2/models/neural-networks/#many-networks-at-once-torch-stacks).
- **`TorchModel`, `MLPHourlyModel` and `MLPDailyModel`: neural networks on the library's trainer.** `TorchModel(module, ...)` trains
  a `torch.nn.Module` class of your own (flat predictors or named blocks), with one output per period (`output="period"`) or a day of
  outputs on day-level predictors (`output="day"`); `MLPHourlyModel` and `MLPDailyModel` are its presets with `epftoolbox2.nets.MLP`.
  A forecast is the mean of `seeds` members in target units, and is the same alone, in a loop, in a stack and after a resume. They
  build, save and load without torch and need the `[torch]` extra to fit (the pre-flight names it). The manifest compares the torch
  version, device, dtype, `tf32`, threads per fit, `stack` and `pad_to`. A module is saved by its import path and `module_hash`, a
  hash of its source file and its package's version; a network defined in a notebook, by `exec`, in a function or in the script being
  run has a `session-` token instead and resumes only within its session (`save()` raises for one from `__main__` or a function).
  `examples/mlp_search.py` is the default search. See [Neural Networks](/epftoolbox2/models/neural-networks/).
- **`ModelPipeline(engine="on")`: engine groups for studies of many models.** With `engine="on"` (the default now, see Changed
  defaults; `model_pipeline.engine: on` in a workflow) the models the engine takes, OLS, Ridge, LassoCV and LEAR, run in groups, one per refit rule: each group reads the
  data once for all its models, runs one pool of processes whose jobs are one day (or refit block) and period of every model, and
  writes every model's results into its own file as before, through one writer. A model's per-run cost beyond its fits drops (the
  pool start, the `gc.collect()` and the read of the data are once per group, and the checks of the frame and of the information
  set and each column's binary mask once for the models that share them): about 0.23 s per OLS model on its own, 0.005 s in a
  group of 1,000 (one test day, 24 periods). **OLS, Ridge, LassoCV and LEAR are fitted from exact sums shared across the group**,
  with `scaler="standard"` or a variance-stabilising scaler (`asinh`, LEAR's default, `npit`, `mlog`, `poly`: the scaler's own
  transform runs once per set of models with the same training rows, and every transformed column is the model's own to the bit),
  LassoCV and LEAR's `criterion="cv"` scored on the KFold blocks of those rows: the same bits alone and in any group, order or
  process count, within 1e-8 EUR/MWh of `"off"` for OLS, LassoCV and LEAR and 1e-9 for Ridge (the same penalty, the same kink),
  not to the bit, with the same counts of forecasts and skips; a fit the sums
  can't give to those digits is fitted as with `"off"`, to the bit, and so is the forecast of an issue row far outside its
  training values (more than 30 training standard deviations out for OLS and 10 for LEAR and LassoCV, along the eigenvectors of
  the fit's Gram; for OLS, whose normal equations are refined by one step of iterative refinement, also where the error that
  remains at the row, estimated per fit and row, is above 5e-9 EUR/MWh, 0.1 to 0.5 % more of OLS's forecasts on Lago's 247 DE
  inputs with a 364-day window; for Ridge, which has no
  distance bound, past scikit-learn's rounding budget at the row; with a
  variance-stabilising scaler also where its inverse is more than three times as steep as the median of its slopes at the
  training targets), a LEAR fit whose chosen columns are nearly collinear (their Gram's condition number above 1e6) and a
  LassoCV or LEAR fit with two near-copy inputs (1 − |correlation| at most 1e-5); within those bounds the largest gaps measured
  were 4.8e-9 (OLS), 4.6e-9 (LassoCV), 6.1e-10 (Ridge) and 1.1e-9 (LEAR) EUR/MWh. Their manifests record
  `fit_path: "engine-2"`, compared on resume, so results written with the engine on refuse a resume with it off and the other way
  round (`allow_manifest_mismatch=True` overrides), and as provenance how many fits came from the sums; `"engine-1"` results
  of a development build (before OLS's refinement step) are refused too, for every class, although only OLS's numbers moved,
  so for LEAR, Ridge and LassoCV `allow_manifest_mismatch=True` resumes them safely (with `engine` left out, a folder follows its
  own `fit_path`, see Changed defaults). LEAR's `solver="cd"`
  (`LEARModel.lago()`'s) is fitted as with `"off"`, to the bit. **`engine="check"`** is `"on"` with one fit in about 50 also
  fitted as `"off"` fits it: the results are `"on"`'s, the manifest records the gaps as provenance (`engine_check`: fits, largest
  absolute and relative gap, gaps that aren't finite, how many chose another kink or penalty, fits `"off"` couldn't fit), and a
  warning names a model whose largest gap is above its class's tolerance or that has either of the last two. On 1,000 LEAR
  variants (asinh) the engine spends 1.45-1.54 times fewer core-seconds than `"off"` where the inputs have no gaps, and runs at
  0.84-0.98 times its speed (2-19 % more core-seconds) where every variant's gaps give it rows of its own; LassoCV spends 1.64
  times fewer; a run's wall time is 5-14 times shorter. `NaiveModel`, a `train_on="matching"` list, a subclass with its own fit and a `forecast_only` run go through their own run as
  with `"off"`, which runs nothing of this entry. `ENGINE_MAX_MODELS` (20,000)
  and `ENGINE_MAX_COLUMNS` (4,096) bound how many models and columns a group reads at once; `verify` runs each model through the
  engine too. YAML writes `engine` only when it was given. At scale (10,000 OLS, 1,000 Ridge, 1,000 LEAR and 200 LassoCV
  variants of a gappy 40-column weather union, 24 periods, 7 issue days) every model's records, manifest and `epf report` tables
  are the same bytes over 64 array tasks, at 1 and 12 processes and alone, and `binary_mask="fit"` keeps every shared forecast of
  two test starts; the 10,000 OLS variants take 7.2 minutes on 12 cores, against about 48 with `"off"`. See
  [The Engine](/epftoolbox2/model-pipeline/engine/), a page of its own now.
- **`PseSource`: the Polish TSO's reports API, no key.** `PseSource(datasets=["kse-load", "csdac-pln"], columns=None, prefix="pse")` loads
  `kse-load` (`load_actual`, `load_fcst`), `his-wlk-cal` (`demand`, `wi`, `pv`, `jg` and more on request), `csdac-pln` (the SDAC price in
  PLN), `rce-pln` (the prosumer net-billing price, another series), `pdgsz` (recommended-usage code, the version stamped by
  `pdgsz_cutoff` on D-1, NaN where none was) and `przeplywy-mocy` (`flow_*`) on the 15-minute grid, UTC start of the period (PSE
  stamps the end), every column prefixed `pse_` by default. It loads from YAML, is offered in the TUI and has built-in availability
  rules (`load_fcst` 10:00 and the prices 15:00 on D-1, `usage_fcst` at the cutoff, the actuals 13:00 on D+1) with the classes
  `snapshot` (prices, `pdgsz`) and `last_write_stamp`. Nothing existing moves. See [PseSource](/epftoolbox2/data-sources/pse/).
- **`EntsoeSource(price_exaa=True)` adds the EXAA auction; CH prices are the Swiss auction.** For AT and DE_LU the new column
  `price_exaa` (A44, `classificationSequence` position 2) comes beside `price` on the same grid; other zones raise. Its built-in rule
  is `published("11:15", 1)` in Vienna or Berlin and the Swiss `price` gets `published("12:00", 1)` in Zurich, both the legal
  bounds and `snapshot`s (first-seen times unmeasured). A source without `price_exaa` returns and requests exactly what it did, and its
  cache key is unchanged. The [ENTSO-E page](/epftoolbox2/data-sources/entsoe/#early-auctions-exaa-and-switzerland) shows how
  to keep a model that works when the column is missing.
- **`EnergyChartsSource`: Energy-Charts (Fraunhofer ISE) without a key.** `EnergyChartsSource("de", type=["forecast", "power", "price"])`
  reads the TSOs' solar, wind onshore, wind offshore and load forecasts by vintage (`ec_solar_forecast_day_ahead`, `_intraday`, `_current`; every column is prefixed `ec_` by default so none takes another source's built-in rule),
  the actual generation and load by type (`actual_*`), the day-ahead price (`price_day_ahead`) and the cross-border flows (`cbet_*`,
  `cbpf_*`). Timestamps are the API's start-of-period unix seconds, so both DST days come out exact at 15 minutes and 1 hour. Built-in
  availability rules: `*_forecast_day_ahead` published 18:00 on D-1, `*_forecast_intraday` 08:00 on the delivery day (both `latest_revision`), `actual_*` 1 h
  after the period, `price_day_ahead` 13:00 on D-1 (CH 12:00), and `*_forecast_current`, filled in after the day, has no rule that
  holds on any day, so `availability="raise"` refuses it at every shift. The vintages are matched to ENTSO-E's by name and error ordering, not
  documentation. Data: Energy-Charts.info, CC BY 4.0, attribution required; the prices of zones outside the CC BY list (AT, BE, CH, CZ,
  DE-LU, DE-AT-LU, DK1, DK2, FR, HU, IT-North, NL, NO2, PL, SE4, SI) are for private use, and the source refuses them unless
  `allow_restricted_prices=True`. The API allows 2 requests a minute per IP and endpoint: the source throttles itself, waits
  `Retry-After` and caches on disk. See [EnergyChartsSource](/epftoolbox2/data-sources/energy-charts/).
- **`binary_mask=`: binary columns read on each fit's own rows, so no forecast depends on `test_start`.** Every model that fits takes
  `binary_mask=None | "first_day" | "fit"`. `None` was the rule of every release up to 2.3 and is now `"fit"`'s rule, `"first_day"` the old one
  (see Changed defaults). Up to 2.3, without `refit` a list's binary 0/1 columns (left
  unscaled) were read on the window's first day and kept for the window, so a column that is 0/1 there and not later (night-time
  solar at 06:00 from a winter start) made a forecast depend on where the test started; with `refit` each unit reads its own rows.
  `"first_day"` names that rule and raises with `refit`. `"fit"` reads each fit's own training rows, before any row is dropped, as a
  refit unit does: its records are `refit="1D"`'s, and runs from any start share their forecasts bit for bit. It moves only forecasts
  whose own rows disagree with the first day's (none of 2,928 on Lago's DE data with OLS, LassoCV or LEAR; on the Polish week-ahead
  Fridays none at the study's W = 1092, and 78 and 101 of 301 of a 91-day LassoCV, whose cooling degree days are 0 in January's
  rows). The manifest's `training_cut` records `"binary_mask": "fit"` without
  `refit`, so a resume under the other rule refuses; YAML writes it only when set. See
  [Time and Calendars](/epftoolbox2/model-pipeline/time-and-calendars/#binary-columns-and-test_start).
- **Parquet results: `run(save_format="parquet")`, `save_coefficients=False` and `epf results`.** With `save_format="parquet"`
  (`model_pipeline.save_format: parquet` in a workflow) each model's results are a directory of zstd Parquet parts,
  `save_dir/<model>.parquet/`, with a catalog of the committed parts, in place of `<model>.jsonl`: the same records (a record
  converts both ways exactly, keys, their order, nulls and float bits), read by the same rules, so every table and count is the same
  to the last bit, and resuming, skip records, the lock and array tasks work as with JSONL. A crash leaves at most an orphan part that
  no reader sees; a write that fails raises, and its keys are forecast again. Part files differ between identical runs (how
  records split into parts depends on timing), the records don't. `save_coefficients=False` writes `coefficients` as `[]` and
  changes no other key; the manifest records it (`save_coefficients: false`) and a resume with the other setting raises
  `ManifestMismatchError`. A writer of many models names its own lock file in each model's lock file, which an older epftoolbox2
  doesn't read: don't write one save_dir with two library versions at once. `epf results convert SAVE_DIR
  --to parquet|jsonl` converts a save_dir record for record (JSONL to Parquet and back gives the same lines), `epf results compact`
  merges each (model, year)'s parts, and `epf results verify` checks catalogs, part checksums, orphans and repeated keys. **Nothing
  moves without it**: JSONL stays the default and every file is as before; a run in the other format than a model's results on disk
  raises before any fit, naming `epf results convert`. The manifest of Parquet results records `save_format: "parquet"`
  (provenance). See [Parquet Results](/epftoolbox2/model-pipeline/caching/#parquet-results).
- **`MirrorLogScaler` and `PolyScaler`: the mirror-log and polynomial VSTs.** `scaler="mlog"` and `scaler="poly"` are the
  transformations of Uniejewski, Weron & Ziel (2018) on `AsinhScaler`'s median/MAD normalisation, then standardised like every VST:
  `sgn(u) (log(|u| + 1/c) + log c)` with `c=1/3`, and `sgn(u) ((|u| + (c/λ)^(1/(λ-1)))^λ - (c/λ)^(λ/(λ-1)))` with `lam=0.125`,
  `c=0.05` (keyword-only; at their defaults left out of the scaler's parameters, so `"mlog"` is the spec of the default). Both are odd,
  strictly increasing and invertible for every value; they take `apply_to` and `standardise` as the other VSTs do, and the same
  near-constant rule. They are two of the four scalers of the recommended LEAR. **Nothing else moves**: `AsinhScaler` and every other
  scaler give the same numbers, bit for bit. See [Scalers and VSTs](/epftoolbox2/models/scalers/).
- **The recommended LEAR, `examples/lear_lago.py` and the benchmark page.** The LEAR page now documents two settings: `LEARModel.lago()`,
  the paper's, and the recommended one, four `LEARModel`s on `[56, 84, 728, "expanding"]` with BIC and `newest_target="published"`
  that differ only in their scaler (Lago's Invariant asinh, mirror-log, polynomial, N-PIT), averaged by an `AverageEnsemble`, with the evidence for
  each setting. `examples/lear_lago.py` runs both on a benchmark market (`main(market, test_start, test_end, output_dir)`; no API key,
  the data come from Zenodo). [Benchmark Reproduction](/epftoolbox2/models/lear-benchmark/) holds every number measured on the
  benchmark, each on identical forecast keys with their counts: the original epftoolbox, the published forecasts, the criteria and
  solvers, the newest target, `refit="auto"`, blocked CV, Ridge, and the recommended settings and the defaults against `lago()`.
- **`LEARModel`: LEAR, and `LEARModel.lago()`, Lago et al. (2021) exactly.** `LEARModel(predictors, training_window=[56, 84, 728,
  "expanding"], criterion="bic", solver="lars", *, scaler="asinh", name="LEAR", newest_target="d-1", refit=None)` fits a Lasso per
  period whose penalty is chosen on every fit as old scikit-learn `LassoLarsIC(normalize=True)` chose it, AIC or BIC on the LARS path of
  unit-norm columns, then refits it on the columns as they are (Lago's refit), exactly (`"lars"`) or by Lago's coordinate descent of at
  most 2500 sweeps (`"cd"`). Its kernels follow scikit-learn 0.24.2, which the paper ran, and run in numpy or, with the new `[fast]`
  extra (`pip install 'epftoolbox2[fast]'`, numba), compiled (`EPFTOOLBOX2_KERNELS=auto|numpy|numba`); exact twin columns (copies, exact
  negatives, a daily value on 24 slots) are fitted as one, so the two backends agree within 1e-9 with the same kinks; a manifest
  records which ran as provenance (`kernels`, a list once a resume used the other), and a resume warns while a file mixes them. `LEARModel.lago(exogenous)` is the paper's
  model: AIC, `"cd"`, the Invariant scaler, the windows `[49, 77, 1085, 1449]` (the paper's 56 to 1456 days less the first week),
  `newest_target="published"` and its inputs in the original's order; on the first DE and BE test days it is within 1e-9 EUR/MWh of the
  original epftoolbox. Two options come with it: `AsinhScaler(standardise=False)` (on every VST scaler) is epftoolbox's Invariant
  scaler, and `lear_predictors(..., order="lago")` lists the same 247 inputs in the original's order. **Nothing moves for the other
  models or for the defaults of those two**: no existing manifest, scaler spec, YAML file or golden number changes. See
  [LEARModel](/epftoolbox2/models/lear/).
- **`LEARModel(criterion="cv")`: the penalty by blocked cross-validation.** Old scikit-learn `LassoLarsCV(cv=5,
  normalize=True, max_iter=2500)`: five contiguous blocks of the training rows in date order, each fold's LARS path on its own
  centred, normalised training part, α\* the first minimum of the folds' mean held-out squared error over their kinks (at most
  about 1,000), and the coefficients of the full window's path at α\*, with no refit. It takes `solver="lars"`; `"cd"` with it
  raises. On the first DE and BE test days of `lago()`'s setup it is 0.24.2's `LassoLarsCV` within 1e-9 in α\* and every
  coefficient. Over the paper's test periods the average of its four windows is within −0.1 to +0.9 % of the MAE of `"bic"` with
  Lago's refit (one-sided DM, unadjusted: BIC better in NP and PJM), at 1.7 to 1.9 times the cost of a run of `"bic"` with the
  default `solver="lars"` (1.5 to 1.7 against `"cd"`). It differs from `"bic"` in the penalty and in the coefficients: with the
  path's coefficients for both, CV's penalty has a 9 to 25 % lower MAE than BIC's; with BIC's penalty, the refit a 9 to 26 %
  lower MAE than the path. Each fold drops the exact twins and the columns constant up to rounding of its own training rows, which
  0.24.2 didn't; its blocks are cut by rows, as 0.24.2's were, so a doubled autumn hour can straddle a block edge (a known issue,
  about 0.05 % of hourly keys). **Nothing else moves**: `"aic"` and `"bic"` fit as before, bit for bit. See
  [LEARModel](/epftoolbox2/models/lear/#blocked-cross-validation).
- **`RidgeModel`: ridge regression with a leave-one-out penalty.** `RidgeModel(predictors, training_window=365, alphas=None, *,
  fit_intercept=True)` is scikit-learn's `RidgeCV` with `cv=None`: on every fit it chooses the penalty from a grid by the closed-form
  leave-one-out error of the training rows and fits with it, on the same standardised rows as `OLSModel` and `LassoCVModel`. `alphas=None`
  is `np.logspace(-3, 4, 36)`; the manifest records the grid in full (so a resume with another one is refused) and YAML writes `alphas` only
  when set. It takes `scaler`, `newest_target` and `refit` like the other models, a penalty below 1e-6 raises (scikit-learn's leave-one-out route loses digits as 1/penalty; use `OLSModel` for an unpenalised
  fit), and a fit needs at least 3 training rows (fewer is a counted `fit_error` skip). **Nothing moves for the other models**: no existing manifest, file or golden number changes. See
  [RidgeModel](/epftoolbox2/models/ridge/).
- **Training windows: days, `"expanding"`, or a list averaged inside the model.** `LassoCVModel(..., training_window=[56, 84, 728,
  "expanding"])` fits one member per window, each on its own rows with its own scaler and binary columns, exactly the model with that
  window alone, and forecasts their mean in target units (`math.fsum(...) / M`); a key is forecast only when every member is, else it is
  skipped with the first failing member's reason and window (`no_finite_training_rows: window 56`). Records add `member_predictions`
  and have `coefficients: []`. `"expanding"` trains on every row from the frame's first local date, which the manifest records as
  `training_cut["expanding_from"]`, and the data checks then read the whole frame. A list is sorted, and `[W]` is `W` in records,
  manifests and YAML, so **nothing moves for a single window**. Not yet with `train_on="matching"`, which raises. See
  [Training Windows](/epftoolbox2/model-pipeline/training-windows/).
- **`NaiveModel`: a published forecast as a benchmark.** `NaiveModel(predictors=["load_forecast_daily_max_d+{horizon}"], name="TSO")`
  forecasts that column's value on the row of the issue day: no fit, scaler or training rows, no coefficients, so a forecast needs no
  history. `{horizon}`, callables and functions of `ctx` work; more than one name raises, and so do `refit`, `newest_target` and a
  matching list. With an information set, `known_only=True` (the default) makes a value its rule puts after the issue time no
  forecast: counted as `not_published` in `forecast_counts()`, neither listed nor refused, at every availability level and in `verify`.
  The issue time and the column's rule are recorded in the manifest's `training_cut`, so a resume with others refuses. See
  [NaiveModel](/epftoolbox2/models/naive/).
- **Estimator options.** `LassoCVModel(fit_intercept=True)`, `OLSModel(fit_intercept=False)` and `StandardScaler(scale_binary=False)`, all
  keyword-only, whose defaults are what the models did before: **nothing moves without them**, and a default isn't written to the
  manifest or to YAML, so results and files made before keep resuming and loading as they were. `scale_binary=True` standardises the
  binary 0/1 columns too. A published week-ahead study needs all three; see
  [What the study needs](/epftoolbox2/model-pipeline/week-ahead/#what-the-study-needs).
- **Week-ahead forecasting, documented.** A new page builds the daily minimum and maximum load of D+3 to D+9 on Fridays at noon, against
  the TSO's A31 forecast, and the daily form for D+1 to D+7, whose lists drop the TSO's forecast where it isn't published yet. With the
  study's settings the library refits a published 20-market study's forecasts within 0.0005 MW (the stored rounding), and its list's
  `load_actual_h-1`, known at 13:00, is late at a noon issue. See [Week-ahead Forecasting](/epftoolbox2/model-pipeline/week-ahead/).
- **Vintage classes and rules over time.** `Availability(..., vintage=...)` (and `vintage=` on every constructor) says what the archive
  of a column holds: `snapshot`, `row_stamp`, `last_write_stamp` or `latest_revision`. The built-in ENTSO-E load and generation rules are
  `latest_revision` and `price` and Open-Meteo's are `snapshot`; a rule of yours has none unless you say. A class moves no number:
  `report.vintages()` lists every input's class, a run records them in its manifest as `vintages` (never compared), the terminal
  exporter prints the revised ones, and `tests()`, `compare()`, `leaderboard()` and a DM column warn when compared models read one
  series with different classes (`df.attrs["vintages"]`). `verify` calls a predictor function `inconclusive` when a
  `train_on="matching"` list reads a `latest_revision` or `last_write_stamp` column on a day it trains on, naming it: a revised value
  can move the set of days and no probe sees it. `.during(valid_from=, valid_until=)` gives a rule the days it holds on, and a list of
  rules with disjoint periods is a column's rule over time, for a lag that changed (observed: PSE's settlement prices went from D+4 to
  D+1 on business date 8 October 2026; `PseSource` now loads them). For such a column the check also reads the training rows
  (with `refit`, those of the refit day's fit) and every slot of a day aggregate, since an older value can come after a newer one;
  `check()` and `late_uses()` take them as `training_rows=TrainingRows(...)` and warn without; a model passes the frame's first date
  (`first_day`), before which no row exists or is judged, so a rule that starts on the frame's first date passes whatever the window.
  A value no rule holds for is never known. The check, `ctx`, `explain`, the probes and `newest_target="published"`
  all read it the same way. **Nothing moves without them**: records and tables are as before, and YAML writes the new keys only when
  set, so an old file is written back byte for byte. What moves: manifests of runs that read an input with a built-in class gain
  `vintages` (an ensemble's manifest doesn't), and a matching function reading a revised built-in column on a training day goes from
  `ok` to `inconclusive`. See [Vintage Classes](/epftoolbox2/model-pipeline/information-set/#vintage-classes) and
  [Rules Over Time](/epftoolbox2/model-pipeline/information-set/#rules-over-time).
- **`refit=`: fitting on a fixed calendar.** `OLSModel(..., refit="7D")` and `LassoCVModel(..., refit="1MS")` fit once per unit (a
  period, a horizon, a refit day and a predictor list) instead of once per forecast: `"kD"` every k days, `"kMS"` on the first of every
  k-th month, counted from Monday 1970-01-05, so a forecast's refit day depends on its issue day alone, never on where a run starts. A
  forecast issued on D trains on the rows of the forecast issued on its refit day a (dated a-W-h to a-1-h; with
  `newest_target="published"` the newest target known at a's issue time), finds its binary columns on those rows, and is predicted from
  its own row on its own, so it is bit for bit the same whichever run, process count or resume made it. Records gain `refit_anchor`,
  the manifest's `training_cut` gains `refit` and `refit_epoch` (changing `refit` refuses a resume), resume compares each stored
  anchor, and YAML writes `refit` only when set. A frame that doesn't hold W+h days before the refit day of the first issue day, and the predictors' deepest lag before
  that (`price_d-6` 6 days, an hour lag a day: else the first training rows miss their lags and drop out), raises `ValueError` naming
  the day it must start on (one sized for `refit=None` is too short whenever the test doesn't start on a refit day), and a run uses
  at most one process per refit day. Other values raise, and so does `refit` on a custom model with only
  `_fit_predict`, or whose `_fit_predict`, `_fit_model` and `_predict_fitted` aren't all defined in one class (a subclass that
  overrides some of them would fit one model with `refit=None` and another with `refit`). `verify`, `leakage_probe` and `positive_control` run a refit model from the issue day to the end of its block,
  so a leak that needs several days of a block shows, and cost that many more days of forecasts. **Nothing moves without the keyword**: `refit=None` is every record, manifest and table as before. With it the
  numbers move, since fits are older: on Lago DE in 2017 at horizon 1 (LassoCV on the LEAR inputs, W = 364, the same 8712
  forecasts), MAE was 4.6665 refitting daily, 4.6560 (-0.23 %) with `"7D"` from 1248 fits and 4.7134 (+1.00 %) with `"1MS"` from 288,
  with naive standard errors of the daily difference of 0.6 % and 1.4 % of the MAE; forecasts issued on a refit day equal the daily
  refit's bit for bit. See
  [Refitting on a calendar](/epftoolbox2/model-pipeline/time-and-calendars/#refitting-on-a-calendar).
- **`refit="auto"`: a refit rule per training window.** `LEARModel(..., training_window=[56, 84, 728, "expanding"], refit="auto")`
  (any model that takes `refit`) fits the windows of up to 84 days on every issue day and the longer ones and `"expanding"` on Mondays,
  each exactly as the single-window model with `refit="1D"` or `"7D"`, and forecasts their mean; a single window under `"auto"` is
  its rule in every record. A record's `refit_anchor` is the Monday, the oldest fit it uses, and `newest_target_day` the newest of its
  windows'; `training_cut` gains `refit_rules`, the rule of each window, so a resume with another `refit` is refused. A worker runs a
  Monday-to-Sunday block, the frame must reach back from each window's own refit day (a long window asks up to 6 days more than with
  `refit=None`, and the error names it), the training target is checked on every window's refit days, and a column whose rule changes
  over time on the rows of every window's own fit. **Nothing moves for `None`, `"kD"` or `"kMS"`**: records, manifests and YAML are as
  before. On `LEARModel.lago()` with `newest_target="d-1"` over DE (Lago's test period without its first day: 727 issue days, the same
  17,448 forecasts) the window average's MAE went from 3.6224 to 3.6252 (+0.08 %, DM p 0.09) at 57 % of the fits and about 40 % of the
  compute. See
  [`refit="auto"`](/epftoolbox2/model-pipeline/time-and-calendars/#refitauto).
- **`freq="1D"`: one model per day.** `pipeline.run(df.at_time("12:00"), ..., freq="1D")` fits one model per day on a frame with one row
  per local date, every row at one time of day. It is accepted wherever `freq` is: `ModelPipeline.run`, `report`, `verify` and
  `explain`, `BaseModel.run`, `leakage_probe` and `positive_control`, `Workflow` YAML (`model_pipeline.freq: 1D`), `epf model` and
  `epf verify` (`--freq 1D`) and the interactive wizard. Records have `hour` 0 and `freq` `"1D"`, the shape `report.aggregate()` gives.
  The row's time of day is read from the index and is what its names mean (`x_h-1` is one elapsed hour before the stamp), so stamp
  the rows at the time the forecast is made: a frame stamped at midnight that holds what is true at noon reads `load_actual_h-1` as
  23:00 on D-1, and neither the check nor `verify` can see the look-ahead. A run warns when the rows are stamped at or near midnight and a predictor counts hours from the stamp. A plain `realised` column such as `actual_daily_max` is the
  value of its whole local date, known `delay` after that date ends, so it is late on its own date at any issue time. A plain `published` or `weekly` column (a `daily_close` too) is read at its date's last slot, so a date that spans two of the rule's days is known when the later one is. A daily run of
  `df.at_time("12:00")` is period 12 of the hourly run of `df`, bit for bit. **Nothing else moves**: `"1h"` and `"15min"`
  runs are what they were. `EconomicEvaluator` with `freq="1D"` raises before any model is planned or run, since a schedule needs the
  periods of a day. `ModelPipeline.explain(hour=...)` now defaults to `None`, which is 12 at `"1h"` and `"15min"` as before and 0 at
  `"1D"`. See [Daily frames](/epftoolbox2/model-pipeline/time-and-calendars/#daily-frames).
- **`horizons=`: some horizons only.** `pipeline.run(df, test=..., horizons=[1, 3, 7])` (or `range(3, 10)`) forecasts the listed
  horizons and nothing else, and `report`, `verify`, `explain`, `BaseModel.run`, `leakage_probe` and `positive_control` take it too, as do
  `Workflow` YAML (`model_pipeline.horizons: [1, 3, 7]`) and `epf model` / `epf verify` (`--horizons 3-9`, `1,3,7` or `1-3,7`). Each
  forecast reads its own rows, so every record of a model, and of a plain average, is bit for bit the one `horizon=max(horizons)` gives
  that key. A `top=` ensemble chooses on validation pooled over the horizons the run made, so it may choose other members than a run of
  every horizon. `horizon=H` keeps meaning
  every horizon from 1 to H, and **nothing moves without the keyword**: `range(1, H + 1)` is `horizon=H` down to the bytes of the files.
  Giving both raises, so `horizon` now defaults to `None`, which is 7 for `run` and `report` and 1 for `verify`, `explain` and the probes,
  and `Workflow(model_horizon=...)` defaults to `None` (7). Targets are still built for 1 to the largest horizon, so `price_d+2` stays
  refused as an input at `horizons=[3]`. The manifest records `horizons` when they aren't 1 to the largest and a resume with another list
  refuses. `report()` told neither `horizon` nor `horizons` plans what the manifests record (7 without one, as before) and raises when
  the models ran different lists; it reads only the records of the horizons it plans. See
  [Some horizons only](/epftoolbox2/model-pipeline/time-and-calendars/#some-horizons-only).
- **`issue_days=`: some weekdays only.** `pipeline.run(df, test=..., horizons=range(3, 10), issue_days=["friday"])` issues forecasts on
  the listed weekdays and no others, as a week-ahead study does. `report`, `verify` and `BaseModel.run` take it too, as do `Workflow` YAML
  (`model_pipeline.issue_days: [friday]`) and `epf model` / `epf verify` (`--issue-days friday,monday`). Names in any case; all seven are
  every day, and an empty list, an unknown or repeated name, a bare string or numbers raise. Training is untouched: every date's row
  trains, a list's mask of binary columns is read on its window's first calendar day whatever its weekday, so for a fixed list a Friday's
  record is bit for bit the one a run of every day gives it (a predictor function's can differ where the two runs read a list's mask on
  different days, neither after the issue day), and `day_in_test` still counts calendar days. The other days are neither
  planned nor missing. **Nothing moves without the keyword.** The manifest records `issue_days` when it isn't every day and a resume
  with other weekdays refuses; `report()` reads the weekdays from the manifests, raises for models run on different ones, and told
  `issue_days` reads only the records issued on them. The information-set check and the `availability="warn"` listing look at the
  listed days alone, so a column published weekly (A31, Fridays 10:00) used at horizon 9 passes on a Friday and is late on a Monday. See
  [Some weekdays only](/epftoolbox2/model-pipeline/time-and-calendars/#some-weekdays-only).
- **A choice on few issue days warns.** An ensemble with `top=` warns when its validation forecasts were issued on fewer than 28
  distinct days, next to the warning on fewer than 28 target days, which four Fridays at horizons 1 to 7 pass. A run of every day
  that warned before warns once more; nothing is chosen differently. See [Ensembles](/epftoolbox2/model-pipeline/ensembles/).
- **The test-length messages read the calendar span.** The note below 365 days and the warning below 182, in `tests()`, `compare()`,
  `leaderboard()`, the set tables of `mcs()` and `ranks()`, `DMEvaluator` and `MCSEvaluator`, now count the days from the first run date
  to the last. `n_days` is still the days with forecasts, and the verdict (30 days), the Newey-West lag and the bootstrap intervals read
  it. With a forecast on every day the two are equal and the message is word for word as before; a run of every day with holes warns a
  little less, and 104 Fridays span 722 days and don't warn. No number changes. See
  [Test length](/epftoolbox2/model-pipeline/comparing-models/#test-length).
- **`newest_target` on every model.** `OLSModel(..., newest_target="published")` (any model) trains each forecast on every target
  that the target's availability rule says is known by the issue time on D, period by period, instead of stopping at D-1: at 11:45
  Brussels that is D's day-ahead prices, and D's realised load up to 10:00. A row dated D or later never trains. It needs an
  information set with a rule for the target, at every level, and reads nothing else from it. `"d-1"` stays the default and
  **nothing moves without the keyword**: records, manifests and YAML of such a model are byte for byte what they were. A published
  model's records have `newest_target_day` (the newest target date of its training span, which needn't have trained), its manifest's `training_cut` names the target's rule and the issue time and zone (so
  changing them refuses a resume, and changing the level doesn't), `explain()` shows the newest target, and `verify()` takes the rule
  as its boundary. See [The newest target](/epftoolbox2/model-pipeline/time-and-calendars/#the-newest-target).
- `environment.models_per_task: k` in `Workflow` YAML (`Workflow(models_per_task=k)`): SLURM array task `i` runs the block of models
  `[i*k, (i+1)*k)` instead of one model. `epf array experiment.yaml` prints the range for `sbatch --array=`, and
  `Workflow.array_size()` the number of tasks. `epf report` merges the blocks and computes the ensembles as before. The block size is no
  part of a result: nothing stored records it, and results resume at another block size and merge to what one run gives, bit for bit.
  Files without the key don't change. See [Workflow](/epftoolbox2/workflow/overview/#slurm-arrays-one-model-or-a-block-per-task).
- A merged `report()` has the skip reasons in `forecast_counts()`. A run that skipped forecasts records them per window in its
  manifest (`skipped`), when it finishes; a run with no skips has no such key, and a resume or a run naming one window replaces
  that window's counts only.
- A predictor function returning the same names in another order warns: the order is part of a list.
- `Use(list, train_on="matching")` in a predictor function of `ctx`: a forecast trains only on the past days for which the function
  returned that list and rule, per (period, horizon), after the usual training cut. The function is evaluated on those days too, once
  per (day, period, horizon), before any fit and as of each day's own issue time, which doubles the calls for a year of test and a
  window of 364. The window isn't extended, so such a forecast trains on fewer rows. A forecast with no such day is counted as
  `no_matching_days`, and as many days as predictors or fewer warns, also in the terminal exporter. Records of such a list gain
  `training_days` and `matching_days`, and resuming compares the set. `report.training_days()` and the `lists` table of `explain()` show how many days
  they train on. Anything without such a list doesn't change. See
  [Predictor Functions](/epftoolbox2/model-pipeline/predictor-functions/#training-only-on-the-days-with-the-same-list).
- A manifest gains `column_hashes` (each column a run reads, on its own) and `frame_hash` (the whole frame), through `test_end`,
  on every run, and `data_unverified` on a resume that accepted other data or had no manifest. They never refuse a resume, and
  manifests without them load. Records and tables don't change.
- `AverageEnsemble(members, top=None | k | "validation", by="validation", name=...)` and `pipeline.add_ensemble()`, from
  `epftoolbox2.ensembles`: the mean of stored forecasts on identical keys, with the members and their number chosen on validation
  per test period, `member_missing` in `forecast_counts()` and `report.choices()`. `ModelPipeline.report()` and `epf report` compute
  ensembles from stored results, and YAML has an `ensembles:` section. Members must share their issue time and what they read. See
  [Ensembles](/epftoolbox2/model-pipeline/ensembles/).
- `run(df, validation=(start, end) | "previous_year", test=(start, end))`: one run per model over both windows, into one results
  file and one manifest. Each forecast is bit for bit what a plain run over its window gives. `report.validation`, `report.window`
  and `report.windows`, also in `ModelPipeline.report()`, `Workflow` YAML and `epf model --validation`. Plain runs and their files
  don't change, `test_start` and `test_end` keep working. See
  [Validation and Test](/epftoolbox2/model-pipeline/validation-and-test/).
- `availability="none" | "warn" | "raise"` on `ModelPipeline` (and in YAML, and `epf model --availability`).
- `report.availability()`: the inputs a run can't vouch for, per model, list, period and horizon.
- `pipeline.explain()`: what a forecast's predictors hold relative to the target day, and when each is known; for a predictor
  function, the distinct lists with their days and what each adds or drops.
