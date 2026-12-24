"""The dependence settings of comparisons that pool horizons (`horizon="all"`, `summary()`'s DM and MCS columns).

A run date's loss in a pooled slice is the mean over its horizons, and neighbouring run dates forecast the same target days
(horizons 1 to 7 issued every day share six of seven), so the daily loss differential is autocorrelated far beyond what the default
Newey-West lag (5 at 365 days) and blocks of 7 days allow for: a true null was rejected 13 % of the time at 5 %. The default
tests are therefore made on the losses by run date and on the same errors by target day (`_compare.TargetDays`), and the more
cautious answer counts. One horizon, a pooled slice whose issues share no target day and every setting given by hand are the code
before, to the bit: the first is also what `tests/test_report_evalproto.py` and `tests/test_issue_days_dm.py` pin, and all are
checked here against the kernels called with those settings.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.evaluators import DMEvaluator, MAEEvaluator, MCSEvaluator, stats
from epftoolbox2.evaluators._compare import LossPanel, compare_pair, compare_set, confidence_set, verdict
from epftoolbox2.results.report import EvaluationReport
from tests.forecast_records import daily_losses, forecast_records, shared_errors

DAYS = pd.date_range("2023-01-02", periods=120, freq="D")
FRIDAYS = pd.date_range("2023-01-06", periods=40, freq="7D")
NAMES = ["base", "better", "same"]


def keyed(run_days, horizons, losses, drop=None):
    """One model's keyed frame with one period a day: `losses[i, j]` is the absolute error of run date i at horizon j."""
    base = np.datetime64("2024-01-01")
    run = np.repeat(np.asarray(run_days), len(horizons))
    horizon = np.tile(np.asarray(horizons), len(run_days))
    frame = pd.DataFrame(
        {
            "run_date": base + run.astype("timedelta64[D]"),
            "target_date": base + (run + horizon).astype("timedelta64[D]"),
            "hour": 0,
            "horizon": horizon,
            "prediction": np.asarray(losses, dtype=float).ravel(),
            "actual": 0.0,
        }
    )
    return frame if drop is None else frame[~drop(run, horizon)]


def silent(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def study(horizons, run_dates=DAYS, evaluators=None):
    models = {
        "base": forecast_records(1, run_dates, noise=6.0, horizons=horizons),
        "better": forecast_records(2, run_dates, noise=5.9, horizons=horizons),
        "same": forecast_records(3, run_dates, noise=6.0, horizons=horizons),
    }
    return EvaluationReport(models, [MAEEvaluator()] if evaluators is None else evaluators)


# --------------------------------------------------------------------------------------------------------------------
# The two groupings
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "run_days, horizons, target_days",
    [
        (range(30), [1], None),  # day-ahead: a run date and its target day are one thing
        (range(30), [3], None),
        (range(30), [1, 2], 31),
        (range(30), range(1, 8), 36),  # the default run
        (range(30), [1, 7], 36),  # horizons that aren't neighbours: D+7 is D+6's horizon 1
        (range(6), [1, 7], None),  # too short for any day to be forecast twice
        (range(0, 210, 7), range(1, 8), None),  # weekly issues that share no target day
        (range(0, 210, 7), range(3, 10), None),  # the week-ahead study
        (range(0, 210, 7), range(1, 10), 212),  # a Friday's horizons 8 and 9 are the next Friday's 1 and 2
        ([0, 1, 2, 10, 11, 12], range(1, 4), 10),  # run dates with a gap: 5 target days on each side
    ],
)
def test_a_slice_has_target_days_when_two_run_dates_forecast_one(run_days, horizons, target_days):
    run_days, horizons = list(run_days), list(horizons)
    losses = np.random.default_rng(0).random((len(run_days), len(horizons)))
    panel = LossPanel({"a": keyed(run_days, horizons, losses)})
    found = panel.target_days(panel.rows(), ["a"])
    assert (found if found is None else found.n_days) == target_days
    for h in horizons:  # one horizon of the panel is never pooled
        assert panel.target_days(panel.rows(h), ["a"]) is None
    assert panel.target_days(np.array([], dtype=np.int64), ["a"]) is None


def test_the_losses_by_target_day_by_hand():
    """Run dates 0, 1 and 2 at horizons 1 and 2, the last without its horizon 2: target days 1, 2 and 3."""
    a = np.array([[1.0, 2.0], [4.0, 8.0], [3.0, 99.0]])
    b = np.array([[2.0, 2.0], [5.0, 1.0], [6.0, 99.0]])
    drop = lambda run, horizon: (run == 2) & (horizon == 2)  # noqa: E731
    panel = LossPanel({"a": keyed(range(3), [1, 2], a, drop), "b": keyed(range(3), [1, 2], b, drop)})
    daily = panel.daily(panel.rows(), ["a", "b"])
    found = panel.target_days(panel.rows(), ["a", "b"])
    assert found.sums.tolist() == [[1.0, 2.0], [2.0 + 4.0, 2.0 + 5.0], [8.0 + 3.0, 1.0 + 6.0]]
    # The weight of a loss in the mean over run dates: 1/6 at two horizons, 1/3 for the run date with one.
    m = (1.5 + 6 + 3) / 3
    by_hand = [m + 3 * (1 - m) / 6, m + 3 * ((2 - m) + (4 - m)) / 6, m + 3 * ((8 - m) / 6 + (3 - m) / 3)]
    assert found.losses[:, 0] == pytest.approx(by_hand, rel=1e-14)
    assert found.losses.mean(axis=0) == pytest.approx(daily.losses.mean(axis=0), rel=1e-14)


def test_target_days_of_unequal_length_against_a_groupby():
    """Days of 23 and 25 hours, missing pairs and missing periods: the losses and sums of an independent computation."""
    hours = lambda day: {2: 23, 9: 25}.get(day.day, 24)  # noqa: E731
    holes = np.random.default_rng(3).random((40, 5, 25)) < 0.05

    def drop(record):
        i, horizon = record["day_in_test"], record["horizon"]
        return (i % 11 == 4 and horizon == 2) or holes[i, horizon, record["hour"]]

    a = forecast_records(1, DAYS[:40], horizons=(1, 2, 4), periods=hours, drop=drop)
    b = forecast_records(2, DAYS[:40], horizons=(1, 2, 4), periods=hours)
    panel = LossPanel(EvaluationReport({"a": a, "b": b}, [])._model_frames())
    found = panel.target_days(panel.common(panel.rows(), ("a", "b")), ("a", "b"))

    errors = shared_errors(a, b)
    by_run = daily_losses(errors)
    pairs = errors.groupby(["run_date", "target_date"])[["a", "b"]].mean()
    weight = 1 / (len(by_run) * pairs.groupby("run_date")["a"].transform("size"))
    excess = (pairs - by_run.mean()).mul(weight, axis=0).groupby("target_date").sum()
    assert found.losses == pytest.approx((by_run.mean() + len(excess) * excess).to_numpy(), rel=1e-12)
    assert found.sums == pytest.approx(errors.groupby("target_date")[["a", "b"]].sum().to_numpy(), rel=1e-12)
    assert found.losses.mean(axis=0) == pytest.approx(by_run.mean().to_numpy(), rel=1e-12)


# --------------------------------------------------------------------------------------------------------------------
# What must not move: one horizon, a slice whose issues share no target day, every setting given
# --------------------------------------------------------------------------------------------------------------------


def by_kernel(report, horizon, lag=None, block=7, reps=200):
    """The numbers of `better` against `base`, and the set and ranks of the three, from the kernels on the losses by run date."""
    panel = LossPanel(report._model_frames())
    rows = panel.rows() if horizon == "all" else panel.rows(horizon)
    pair = panel.daily(panel.common(rows, ("better", "base")), ("better", "base"))
    dm = stats.dm_test(pair.losses[:, 0], pair.losses[:, 1], lag=lag)
    ci = stats.ratio_interval(pair.sums[:, 0], pair.sums[:, 1], block=block, reps=reps, seed=0)
    losses = panel.daily(panel.common(rows, NAMES), NAMES).losses
    ranks = stats.rank_bootstrap(losses, block=block, reps=reps, seed=0)
    return {
        "statistic": dm.statistic,
        "p_value": dm.p_value,
        "mde": stats.minimum_detectable_effect(pair.losses[:, 0], pair.losses[:, 1], lag=lag),
        "ci_low": ci.low,
        "ci_high": ci.high,
        "mcs": stats.model_confidence_set(losses, block=block, reps=reps, seed=0).p_values.tolist(),
        "p_best": ranks.p_best.tolist(),
        "rank_low": ranks.rank_low.tolist(),
        "rank_high": ranks.rank_high.tolist(),
    }


def by_report(report, horizon, lag=None, block=None, reps=200):
    """The same numbers from `tests()`, `mcs()` and `ranks()`, and the attributes of the three tables."""
    tests = silent(report.tests, benchmark="base", horizon=horizon, lag=lag, block=block, reps=reps)
    mcs = silent(report.mcs, horizon=horizon, block=block, reps=reps)
    ranks = silent(report.ranks, horizon=horizon, block=block, reps=reps)
    row = tests.set_index("model").loc["better"]
    numbers = {key: row[key] for key in ("statistic", "p_value", "mde", "ci_low", "ci_high")}
    numbers["mcs"] = mcs.set_index("model").loc[NAMES, "p_value"].tolist()
    numbers.update(
        {key: ranks.set_index("model").loc[NAMES, key].tolist() for key in ("p_best", "rank_low", "rank_high")}
    )
    return numbers, [table.attrs for table in (tests, mcs, ranks)]


@pytest.mark.parametrize(
    "horizons, run_dates, horizon",
    [
        ((1,), DAYS, 1),
        ((1,), DAYS, "all"),
        ((1, 2, 3), DAYS, 3),
        (tuple(range(1, 8)), FRIDAYS, "all"),
        (tuple(range(3, 10)), FRIDAYS, "all"),
    ],
    ids=["day-ahead", "day-ahead-all", "one-of-three", "fridays-1-to-7", "fridays-3-to-9"],
)
def test_a_slice_without_shared_target_days_is_the_test_before_to_the_bit(horizons, run_dates, horizon):
    report = study(horizons, run_dates)
    numbers, attrs = by_report(report, horizon)
    assert numbers == by_kernel(report, horizon)
    assert not any("target_days" in a for a in attrs)
    # The same as with the settings given by hand.
    assert numbers == by_report(report, horizon, lag=stats.default_lag(len(run_dates)), block=7)[0]


@pytest.mark.parametrize("lag, block", [(5, 7), (0, 1), (11, 13)])
def test_settings_given_on_pooled_horizons_are_used_as_they_are_to_the_bit(lag, block):
    report = study(range(1, 8))
    numbers, attrs = by_report(report, "all", lag=lag, block=block)
    assert numbers == by_kernel(report, "all", lag=lag, block=block)
    assert not any("target_days" in a for a in attrs)
    # The evaluators given the same settings give the same columns.
    evaluators = [DMEvaluator("base", lag=lag, block=block, reps=200), MCSEvaluator(block=block, reps=200)]
    summary = silent(study(range(1, 8), evaluators=evaluators).summary).set_index("model")
    assert summary.loc["better", "DM p"] == numbers["p_value"]
    assert summary.loc["better", ["DM ci_low", "DM ci_high"]].tolist() == [numbers["ci_low"], numbers["ci_high"]]
    assert summary.loc[NAMES, "MCS p"].tolist() == numbers["mcs"]


def test_each_setting_is_its_own_default():
    """A lag given leaves the interval's default alone, and a block given the test's."""
    report = study(range(1, 8))
    default = by_report(report, "all")[0]
    lag_given, block_given = by_report(report, "all", lag=5)[0], by_report(report, "all", block=7)[0]
    before = by_kernel(report, "all", lag=5)
    for key in ("statistic", "p_value", "mde"):
        assert lag_given[key] == before[key] and block_given[key] == default[key]
    for key in ("ci_low", "ci_high"):
        assert lag_given[key] == default[key] and block_given[key] == before[key]


def test_the_plain_variance_is_epftoolboxs_on_pooled_horizons_too():
    report = study(range(1, 8))
    panel = LossPanel(report._model_frames())
    losses = panel.daily(panel.rows(), ("better", "base")).losses
    plain = stats.dm_test(losses[:, 0], losses[:, 1], variance="plain")
    row = (
        silent(report.tests, benchmark="base", horizon="all", variance="plain", reps=100)
        .set_index("model")
        .loc["better"]
    )
    assert (row["statistic"], row["p_value"]) == (plain.statistic, plain.p_value)
    # `mde` is the HAC one whatever the variance.
    assert row["mde"] == by_report(report, "all")[0]["mde"]
    assert silent(report.compare, "better", "base").loc[0, "p_plain"] == plain.p_value


# --------------------------------------------------------------------------------------------------------------------
# Pooled horizons by default
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizons", [(1, 2), tuple(range(1, 8)), (1, 7)])
def test_pooled_defaults_keep_the_more_cautious_grouping(horizons):
    report = study(horizons)
    panel = LossPanel(report._model_frames())
    rows = panel.rows()
    by_run, by_target = panel.daily(rows, ("better", "base")), panel.target_days(rows, ("better", "base"))
    dm = [stats.dm_test(x.losses[:, 0], x.losses[:, 1]) for x in (by_run, by_target)]
    mde = [stats.minimum_detectable_effect(x.losses[:, 0], x.losses[:, 1]) for x in (by_run, by_target)]
    ci = [stats.ratio_interval(x.sums[:, 0], x.sums[:, 1], block=7, reps=200, seed=0) for x in (by_run, by_target)]
    losses = [panel.daily(rows, NAMES).losses, panel.target_days(rows, NAMES).losses]
    mcs = [stats.model_confidence_set(x, block=7, reps=200, seed=0) for x in losses]
    ranks = [stats.rank_bootstrap(x, block=7, reps=200, seed=0) for x in losses]

    numbers, (tests, sets, ranking) = by_report(report, "all")
    assert abs(numbers["statistic"]) == min(abs(r.statistic) for r in dm)
    assert numbers["p_value"] == max(r.p_value for r in dm)
    assert numbers["mde"] == max(mde)
    assert (numbers["ci_low"], numbers["ci_high"]) == (min(i.low for i in ci), max(i.high for i in ci))
    assert numbers["mcs"] == np.maximum(mcs[0].p_values, mcs[1].p_values).tolist()
    assert numbers["rank_low"] == np.minimum(ranks[0].rank_low, ranks[1].rank_low).tolist()
    assert numbers["rank_high"] == np.maximum(ranks[0].rank_high, ranks[1].rank_high).tolist()
    first = int(np.argmin(ranks[0].rank))
    assert numbers["p_best"] == min(ranks, key=lambda r: r.p_best[first]).p_best.tolist()
    assert sum(numbers["p_best"]) == pytest.approx(1)

    target_days = len(DAYS) + horizons[-1] - horizons[0]
    assert tests["target_days"] == {"all": target_days} and sets["target_days"] == ranking["target_days"] == target_days
    # Per horizon nothing is pooled, and the table has no such attribute.
    assert "target_days" not in silent(report.tests, benchmark="base", reps=100).attrs


def test_every_table_gives_the_pooled_defaults():
    evaluators = [DMEvaluator("base", reps=200), MCSEvaluator(reps=200)]
    report = study(range(1, 8), evaluators=evaluators)
    numbers, _ = by_report(report, "all")
    summary = silent(report.summary).set_index("model")
    assert summary.loc["better", "DM p"] == numbers["p_value"]
    assert summary.loc["better", ["DM ci_low", "DM ci_high"]].tolist() == [numbers["ci_low"], numbers["ci_high"]]
    assert summary.loc[NAMES, "MCS p"].tolist() == numbers["mcs"]
    compared = silent(report.compare, "better", "base").loc[0]
    assert (compared["statistic"], compared["p_hac"], compared["mde"]) == (
        numbers["statistic"],
        numbers["p_value"],
        numbers["mde"],
    )


def test_clones_share_a_result_on_pooled_horizons():
    records = {name: forecast_records(i, DAYS, noise=6.0, horizons=(1, 2, 3)) for i, name in enumerate("abc")}
    panel = LossPanel(EvaluationReport({**records, "twin": records["b"]}, [])._model_frames())
    alone = LossPanel(EvaluationReport(records, [])._model_frames())
    with_twin = confidence_set(compare_set(panel, ["a", "b", "c", "twin"], panel.rows()), 0.1, "R", None, 300, 0)
    without = confidence_set(compare_set(alone, ["a", "b", "c"], alone.rows()), 0.1, "R", None, 300, 0)
    assert with_twin.p_values.tolist() == [*without.p_values, without.p_values[1]]
    assert sorted(with_twin.elimination_order) == [0, 1, 2, 3]
    assert np.diff(with_twin.p_values[list(with_twin.elimination_order)]).min() >= 0


def few_target_days(run_days, every, names="abc"):
    """A report in which each run date forecasts one day only, and `every` run dates in a row the same one. `a` is far better."""
    run_days = np.arange(run_days)
    ahead = every - run_days % every
    rng = np.random.default_rng(5)
    frames = {}
    for i, name in enumerate(names):
        losses = np.abs(rng.normal(1 if i == 0 else 2, 0.1, (len(run_days), every)))
        frames[name] = keyed(run_days, range(1, every + 1), losses, lambda run, h: ahead[run] != h)
    records = {name: frame.assign(run_weekday=0, day_in_test=0).to_dict("records") for name, frame in frames.items()}
    evaluators = [DMEvaluator("b", reps=100), MCSEvaluator(reps=100)]
    return LossPanel(frames), EvaluationReport(records, evaluators)


def test_a_verdict_and_a_set_need_thirty_target_days_too():
    """Forty run dates that all forecast one of ten target days hold ten days of prices."""
    panel, report = few_target_days(40, 4)
    pair = compare_pair(panel, "a", "b", panel.rows(), reps=100)
    assert (pair.n_days, pair.target_days, pair.tested_days) == (40, 10, 10)
    assert pair.p_value < 1e-6
    assert verdict(pair, pair.p_value, 0.05) is None
    given = compare_pair(panel, "a", "b", panel.rows(), lag=3, block=7, reps=100)
    assert (given.target_days, given.tested_days) == (0, 40)
    assert verdict(given, given.p_value, 0.05) == "better"

    sets, sets_given = silent(report.mcs, reps=100), silent(report.mcs, block=7, reps=100)
    assert sets["p_value"].notna().all() and sets[["in_90", "in_75"]].isna().all(axis=None)
    assert sets_given["in_90"].tolist() == [True, False, False]
    summary = silent(report.summary).set_index("model")
    assert summary["MCS p"].notna().all() and summary["in MCS"].isna().all()
    assert summary["DM verdict"].isna().all()


def test_target_days_that_fit_in_one_block_give_no_interval():
    """Twenty run dates and five target days: every resample of the latter would hold all of them."""
    panel, report = few_target_days(20, 4)
    pair = compare_pair(panel, "a", "b", panel.rows(), reps=100)
    assert (pair.n_days, pair.target_days) == (20, 5)
    assert math.isfinite(pair.p_value) and math.isnan(pair.ci_low) and math.isnan(pair.ci_high)
    with pytest.warns(UserWarning, match="5 target days fit in one bootstrap block of 7"):
        ranks = report.ranks(reps=100)
    assert ranks[["rank", "p_best", "rank_low", "rank_high"]].isna().all(axis=None)
    assert "target_days" not in ranks.attrs
    # A block given is about run dates alone.
    assert math.isfinite(compare_pair(panel, "a", "b", panel.rows(), block=7, reps=100).ci_low)
    assert silent(report.ranks, block=7, reps=100)["rank_low"].notna().all()


def test_one_target_day_tests_nothing():
    """Seven run dates that all forecast the same day share its price: no variance to measure, so no p-value, interval or set."""
    panel, report = few_target_days(7, 7)
    pair = compare_pair(panel, "a", "b", panel.rows(), reps=100)
    assert (pair.n_days, pair.target_days) == (7, 1)
    assert all(math.isnan(x) for x in (pair.statistic, pair.p_value, pair.mde, pair.ci_low, pair.ci_high))
    for call in (report.mcs, report.ranks):
        with pytest.warns(UserWarning, match=r"share only 1 target day\(s\)"):
            table = call(reps=100)
        assert table["n_days"].tolist() == [7, 7, 7] and "target_days" not in table.attrs
    with pytest.warns(UserWarning, match="at least 2 common target days, got 1"):
        summary = report.summary()
    assert summary["MCS p"].isna().all()


def test_a_pair_on_one_target_day_is_not_in_the_family():
    """Like a pair on one run date it has no p-value, so it doesn't count in Holm's `m`; the others are tested as ever."""
    base, other = (forecast_records(seed, DAYS[:60], horizons=range(1, 8)) for seed in (1, 2))
    day = (DAYS[0] + pd.Timedelta(days=20)).date().isoformat()
    one = forecast_records(3, DAYS[:60], horizons=range(1, 8), drop=lambda r: r["target_date"] != day)
    table = silent(
        EvaluationReport({"base": base, "other": other, "one": one}, []).tests, "base", horizon="all", reps=100
    ).set_index("model")
    assert table["n_days"].to_dict() == {"other": 60, "one": 7}
    assert math.isnan(table.loc["one", "p_value"]) and table["m"].tolist() == [1, 1]
    assert table.loc["other", "p_holm"] == table.loc["other", "p_value"]


def test_target_days_are_named_only_where_they_were_used():
    report = study(range(1, 8))
    target_days = len(DAYS) + 6
    tests = lambda **settings: silent(report.tests, benchmark="base", horizon="all", reps=100, **settings).attrs  # noqa: E731
    assert tests(lag=5)["target_days"] == tests(block=7)["target_days"] == {"all": target_days}  # interval; test
    assert "target_days" not in tests(lag=5, interval=None)
    assert "target_days" not in silent(report.mcs, models=["base", "better"], reps=100).attrs  # too few for a set
    assert silent(report.compare, "better", "base").attrs["target_days"] == target_days
    assert silent(report.leaderboard, "base").attrs["target_days"] == target_days
    for table in (
        silent(report.compare, "better", "base", horizon=2),
        silent(report.leaderboard, "base", horizon=2),
        silent(report.leaderboard),
    ):
        assert "target_days" not in table.attrs


# --------------------------------------------------------------------------------------------------------------------
# The size
# --------------------------------------------------------------------------------------------------------------------


def null_losses(rng, n, horizons, k=3):
    """Daily losses (n, len(horizons), k) of k equally accurate models. A target day has a price surprise all of them miss and
    each has a level of its own there, shared by the run dates that forecast the day."""
    target = np.arange(n)[:, None] + np.asarray(horizons)[None, :]
    common = rng.normal(size=(target.max() + 1, 24))
    out = []
    for _ in range(k):
        own = rng.normal(size=(target.max() + 1, 1))
        out.append(np.abs(common[target] + own[target] + rng.normal(0, 0.5, (n, len(horizons), 24))).mean(axis=2))
    return np.stack(out, axis=-1)


def test_a_true_null_on_pooled_horizons_is_rejected_at_about_its_level():
    """Fixed-seed samples of a year of daily issues at horizons 1 to 7: the DM test at 5 %, the 95 % interval and the 90 % set by
    default, and with the lag and block of one horizon on the run dates alone, as before."""
    days, horizons, names = range(365), range(1, 8), ["a", "b", "c"]
    settings = {"default": ({}, 400), "before": ({"lag": 5, "block": 7}, 200)}
    found = {label: [] for label in settings}
    for seed in range(400):
        losses = null_losses(np.random.default_rng(seed), len(days), horizons)
        panel = LossPanel({name: keyed(days, horizons, losses[:, :, j]) for j, name in enumerate(names)})
        compared = compare_set(panel, names, panel.rows())
        for label, (given, samples) in settings.items():
            if seed < samples:
                pair = compare_pair(panel, "a", "b", panel.rows(), reps=400, **given)
                kept = confidence_set(compared, 0.1, "R", given.get("block"), 300, 0).included()
                found[label].append([pair.p_value < 0.05, not pair.ci_low <= 1 <= pair.ci_high, not kept.all()])
    dm, interval, dropped = np.mean(found["default"], axis=0)  # 7.0, 7.8 and 14.5 %
    assert 0.03 <= dm <= 0.08 and 0.03 <= interval <= 0.09 and dropped <= 0.16, (dm, interval, dropped)
    dm, interval, dropped = np.mean(found["before"], axis=0)  # 16.5, 15.0 and 24.5 %
    assert dm > 0.12 and interval > 0.12 and dropped > 0.2, (dm, interval, dropped)
