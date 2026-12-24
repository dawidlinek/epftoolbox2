---
paths:
  - "epftoolbox2/_imputed.py"
  - "epftoolbox2/data/transformers/impute.py"
  - "epftoolbox2/data/sources/calendar.py"
  - "epftoolbox2/data/sources/_one_off_holidays.py"
  - "tests/data/sources/test_calendar*.py"
  - "tests/**/test_*impute*.py"
---

# One-off holidays and imputed cells

## One-off holidays (`data/sources/_one_off_holidays.py`; `tests/test_information_set_calendar.py`)
- A `CalendarSource`'s holiday columns (`is_holiday`, `holiday_name`, `holiday_*`) get a `_CalendarRule`: each one-off day of the `holidays` package is known from the end of its announcement date (the table; none is "on the day itself"), every other day years ahead. A calendar without one-offs keeps the static rule. A new one-off in a `holidays` release needs a row with its source, or a test fails.
- Calendars that share a column name keep the one-offs of all, told in one `with_source_rules` call or in several (`_with_calendar_rules`): the later announcement of a day counts, and in another zone the neighbouring dates wait too.
- `verify` takes a `_CalendarRule` as static except where a row in reach holds an unannounced day (`known_in_advance`); `perturb_recent` skips it, always: a holiday says nothing about the boundary. A list with an `over_time` rule is read over the whole test period (`verification._late_in_period`), since the sampled days needn't show the late one.

## Imputed cells (`_imputed.py`, `data/transformers/impute.py`; `tests/test_imputed_target.py`)
- `ImputeTransformer` decides whether a cell is filled from the cells up to it, so it fills a trailing gap too (`tests/data/transformers/test_impute.py::TestNoLookAhead`); `_seasonal_fill` looks back in calendar days to the frame's first day, never by the number of days the frame has.
- The flag of a series is `{column written}_imputed`, whatever the `suffix`. `_imputed.imputed_flag(frame, column)` is the one place that finds it (also `x_imputed_d+1` for `x_d+1`), and takes a column for a flag only if it holds numbers from 0 to 1 and has no flag of its own (`suffix="_imputed"` writes values there). With `flag=False` the transformer warns about every column it filled.
- **A run's target.** `without_filled(data, target)` makes every filled cell of the target missing and unflagged, i.e. the frame before the imputer, inside a gap too: a run inside the gap can't know that a real value follows. It returns the same object when there is nothing to do, since plans, checks and period frames are compared by the identity of the frame. It is applied where a frame comes in: `BaseModel._prepare_run` (a model's own run, stored fits), `ModelPipeline.run`/`verify`/`explain`/`refit`/`report`, `_live._Data.frame` (`forecast`), `verify_model` (the frames `rebuild` makes, before the label copy, whose name has no flag), `leakage_probe`/`positive_control`/`_issue_day_forecasts`, `results.monitor._Actuals` and `BayesSearch.run` (its journal's data hash). `BaseModel._lost_actual_lookup` refuses to resume a plain run whose stored actuals were filled prices. A new way for a frame to come in needs it too.
- Inputs keep their filled values. `ctx.published` answers False for every filled cell (`filled_cells`); `_live.lacking_cells` (`wait_for`) waits only for those after the column's last real value (`filled_tail`), since a hole with values after it is one the publisher left; `quality.json` counts every filled cell as missing.
