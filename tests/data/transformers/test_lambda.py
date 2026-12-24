"""LambdaTransformer: custom columns/expressions, the index guard, and YAML serialization."""

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import CalendarSource
from epftoolbox2.data.transformers import LambdaTransformer
from epftoolbox2.pipelines import DataPipeline

TZ = "Europe/Warsaw"


def frame(n: int = 48) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=n, freq="1h", tz=TZ)
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "load_forecast": rng.normal(20000, 1000, n),
            "wind_forecast": rng.uniform(0, 3000, n),
            "solar_forecast": rng.uniform(0, 2000, n),
        },
        index=index,
    )


# --------------------------------------------------------------------------- validation


def test_needs_exactly_one_of_func_or_columns():
    with pytest.raises(ValueError, match="exactly one"):
        LambdaTransformer()
    with pytest.raises(ValueError, match="exactly one"):
        LambdaTransformer(func=lambda df: df, columns={"a": "load_forecast"})


def test_columns_must_not_be_empty():
    with pytest.raises(ValueError, match="empty"):
        LambdaTransformer(columns={})


def test_columns_must_be_a_dict():
    with pytest.raises(TypeError, match="dict"):
        LambdaTransformer(columns=["load_forecast"])


def test_columns_values_must_be_str_or_callable():
    with pytest.raises(TypeError, match="string or a callable"):
        LambdaTransformer(columns={"a": 1.0})


def test_func_must_be_a_lambda_or_its_source():
    with pytest.raises(TypeError, match="lambda"):
        LambdaTransformer(func=42)
    with pytest.raises(ValueError, match="must be a lambda"):
        LambdaTransformer(func="not a lambda")
    with pytest.raises(ValueError, match="not valid Python"):
        LambdaTransformer(func="lambda df: df.assign(")


# --------------------------------------------------------------------------- columns: string expressions


def test_string_expression_is_same_row_arithmetic():
    df = frame()
    out = LambdaTransformer(columns={"residual_load": "load_forecast - wind_forecast - solar_forecast"}).transform(df)
    expected = df["load_forecast"] - df["wind_forecast"] - df["solar_forecast"]
    pd.testing.assert_series_equal(out["residual_load"], expected, check_names=False)
    # Original columns are untouched, new column appended.
    assert list(out.columns) == [*df.columns, "residual_load"]


def test_later_expression_can_reference_an_earlier_new_column():
    df = frame()
    df["installed_capacity"] = 30000.0
    out = LambdaTransformer(
        columns={
            "residual_load": "load_forecast - wind_forecast - solar_forecast",
            "residual_load_ratio": "residual_load / installed_capacity",
        }
    ).transform(df)
    expected = (df["load_forecast"] - df["wind_forecast"] - df["solar_forecast"]) / df["installed_capacity"]
    pd.testing.assert_series_equal(out["residual_load_ratio"], expected, check_names=False)


def test_string_expression_can_overwrite_an_existing_column():
    df = frame()
    out = LambdaTransformer(columns={"load_forecast": "load_forecast * 2"}).transform(df)
    pd.testing.assert_series_equal(out["load_forecast"], df["load_forecast"] * 2, check_names=False)


def test_backticked_column_name():
    df = frame().rename(columns={"load_forecast": "load forecast"})
    out = LambdaTransformer(columns={"x": "`load forecast` - wind_forecast"}).transform(df)
    expected = df["load forecast"] - df["wind_forecast"]
    pd.testing.assert_series_equal(out["x"], expected, check_names=False)


# --------------------------------------------------------------------------- columns: callables


def test_callable_expression():
    df = frame()
    out = LambdaTransformer(columns={"residual_load": lambda d: d["load_forecast"] - d["wind_forecast"]}).transform(df)
    pd.testing.assert_series_equal(out["residual_load"], df["load_forecast"] - df["wind_forecast"], check_names=False)


def test_callable_expression_sees_earlier_new_columns_too():
    df = frame()
    out = LambdaTransformer(
        columns={
            "a": "load_forecast - wind_forecast",
            "b": lambda d: d["a"] * 2,
        }
    ).transform(df)
    pd.testing.assert_series_equal(out["b"], out["a"] * 2, check_names=False)


# --------------------------------------------------------------------------- func


def test_func_full_control():
    df = frame()
    out = LambdaTransformer(func=lambda d: d.assign(spread=d["load_forecast"] - d["wind_forecast"])).transform(df)
    pd.testing.assert_series_equal(out["spread"], df["load_forecast"] - df["wind_forecast"], check_names=False)


def test_func_can_drop_columns():
    df = frame()
    out = LambdaTransformer(func=lambda d: d.drop(columns=["solar_forecast"])).transform(df)
    assert "solar_forecast" not in out.columns
    assert out.index.equals(df.index)


# --------------------------------------------------------------------------- index guard


def test_func_that_drops_rows_raises():
    df = frame()
    with pytest.raises(ValueError, match="index"):
        LambdaTransformer(func=lambda d: d.iloc[:-1]).transform(df)


def test_func_that_reorders_rows_raises():
    df = frame()
    with pytest.raises(ValueError, match="index"):
        LambdaTransformer(func=lambda d: d.iloc[::-1]).transform(df)


def test_func_that_resamples_raises():
    df = frame()
    with pytest.raises(ValueError, match="index"):
        LambdaTransformer(func=lambda d: d.resample("2h").mean()).transform(df)


# --------------------------------------------------------------------------- YAML serialization


def test_string_columns_round_trip(tmp_path):
    transformer = LambdaTransformer(columns={"residual_load": "load_forecast - wind_forecast - solar_forecast"})
    path = tmp_path / "dp.yaml"
    DataPipeline().add_transformer(transformer).save(path)

    loaded = DataPipeline.load(path).transformers[0]
    assert type(loaded) is LambdaTransformer
    assert loaded.func is None
    assert loaded.columns == transformer.columns


def _round_trip(transformer, tmp_path):
    path = tmp_path / "dp.yaml"
    DataPipeline().add_transformer(transformer).save(path)
    return path, DataPipeline.load(path).transformers[0]


def test_lambda_func_is_saved_as_source_text(tmp_path):
    transformer = LambdaTransformer(func=lambda df: df.assign(net=df["load_forecast"] - df["wind_forecast"]))
    path, loaded = _round_trip(transformer, tmp_path)

    assert "lambda df: df.assign(net=" in path.read_text()
    pd.testing.assert_frame_equal(loaded.transform(frame()), transformer.transform(frame()))


def test_lambda_in_columns_is_saved_as_source_text(tmp_path):
    transformer = LambdaTransformer(columns={"net": lambda df: df["load_forecast"] - df["wind_forecast"]})
    path, loaded = _round_trip(transformer, tmp_path)

    assert loaded.columns == {"net": 'lambda df: df["load_forecast"] - df["wind_forecast"]'}
    pd.testing.assert_frame_equal(loaded.transform(frame()), transformer.transform(frame()))


def test_lambda_text_can_use_numpy_and_pandas(tmp_path):
    transformer = LambdaTransformer(
        func="lambda df: df.assign(log_load=np.log(df['load_forecast']), hour=pd.Series(df.index.hour, df.index))"
    )
    _, loaded = _round_trip(transformer, tmp_path)
    out = loaded.transform(frame())
    np.testing.assert_allclose(out["log_load"], np.log(frame()["load_forecast"]))
    assert (out["hour"] == frame().index.hour).all()


def test_lambda_closing_over_a_variable_raises_on_save(tmp_path):
    base = 18.0
    transformer = LambdaTransformer(columns={"hdd": lambda df: (base - df["load_forecast"]).clip(lower=0)})
    with pytest.raises(TypeError, match="callable"):
        DataPipeline().add_transformer(transformer).save(tmp_path / "dp.yaml")


def test_named_function_raises_on_save(tmp_path):
    def net(df):
        return df["load_forecast"] - df["wind_forecast"]

    transformer = LambdaTransformer(columns={"net": net})
    with pytest.raises(TypeError, match="callable"):
        DataPipeline().add_transformer(transformer).save(tmp_path / "dp.yaml")


def test_two_different_lambdas_on_one_line_are_each_found(tmp_path):
    transformer = LambdaTransformer(
        columns={"a": lambda df: df["load_forecast"] * 2, "b": lambda df: df["wind_forecast"] + 1}
    )
    path, loaded = _round_trip(transformer, tmp_path)
    pd.testing.assert_frame_equal(loaded.transform(frame()), transformer.transform(frame()))


# --------------------------------------------------------------------------- DataPipeline integration


def test_data_pipeline_integration():
    pipeline = (
        DataPipeline()
        .add_source(CalendarSource(country="PL", weekday="number", holidays=False))
        .add_transformer(LambdaTransformer(columns={"weekend": "weekday >= 5"}))
    )
    df = pipeline.run("2024-01-01", "2024-01-08")
    assert "weekend" in df.columns
    assert (df["weekend"] == (df["weekday"] >= 5)).all()


def test_lambda_calling_an_imported_module_is_saved_as_source_text(tmp_path):
    # CPython 3.14 compiles `np.log(...)` differently when `np` is imported in the same file, so the source
    # text must be matched on more than raw bytecode.
    transformer = LambdaTransformer(columns={"log_load": lambda df: np.log(df["load_forecast"])})
    path, loaded = _round_trip(transformer, tmp_path)

    assert loaded.columns == {"log_load": 'lambda df: np.log(df["load_forecast"])'}
    pd.testing.assert_frame_equal(loaded.transform(frame()), transformer.transform(frame()))


def test_two_similar_lambdas_on_one_line_keep_their_own_text(tmp_path):
    transformer = LambdaTransformer(
        columns={
            "a": lambda df: df["load_forecast"] - df["wind_forecast"],
            "b": lambda df: df["load_forecast"] + df["wind_forecast"],
        }
    )
    _, loaded = _round_trip(transformer, tmp_path)

    assert loaded.columns["a"].endswith('df["load_forecast"] - df["wind_forecast"]')
    assert loaded.columns["b"].endswith('df["load_forecast"] + df["wind_forecast"]')


# ------------------------------------------------- overwriting a column that carries an availability rule


def _warned(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught if "LambdaTransformer" in str(w.message)]


def test_string_overwrite_reading_another_column_warns_and_still_computes():
    df = frame()
    out, messages = _warned(
        lambda: LambdaTransformer(columns={"load_forecast": "load_forecast - solar_forecast"}).transform(df)
    )
    pd.testing.assert_series_equal(out["load_forecast"], df["load_forecast"] - df["solar_forecast"], check_names=False)
    assert len(messages) == 1
    assert "'load_forecast'" in messages[0] and "['solar_forecast']" in messages[0] and "new column" in messages[0]


def test_backticked_names_count_as_reads():
    df = frame().rename(columns={"solar_forecast": "solar forecast"})
    _, messages = _warned(
        lambda: LambdaTransformer(columns={"load_forecast": "load_forecast - `solar forecast`"}).transform(df)
    )
    assert len(messages) == 1


def test_callable_overwrite_reading_another_column_warns():
    df = frame()
    _, by_key = _warned(
        lambda: LambdaTransformer(
            columns={"load_forecast": lambda d: d["load_forecast"] - d["solar_forecast"]}
        ).transform(df)
    )
    _, by_attribute = _warned(
        lambda: LambdaTransformer(columns={"load_forecast": lambda d: d.load_forecast - d.solar_forecast}).transform(df)
    )
    assert len(by_key) == len(by_attribute) == 1


def test_func_overwrite_reading_another_column_warns():
    df = frame()
    _, messages = _warned(
        lambda: LambdaTransformer(
            func=lambda d: d.assign(load_forecast=d["load_forecast"] - d["solar_forecast"])
        ).transform(df)
    )
    assert len(messages) == 1 and "'load_forecast'" in messages[0]


@pytest.mark.parametrize(
    "build",
    [
        lambda: LambdaTransformer(
            columns={"residual": "load_forecast - solar_forecast"}
        ),  # a new name: refused without a rule
        lambda: LambdaTransformer(columns={"load_forecast": "load_forecast * 2"}),  # reads only itself
        lambda: LambdaTransformer(columns={"load_forecast": lambda d: np.log(d["load_forecast"])}),
        lambda: LambdaTransformer(func=lambda d: d.assign(residual=d["load_forecast"] - d["solar_forecast"])),
        lambda: LambdaTransformer(func=lambda d: d.assign(load_forecast=d["load_forecast"] * 2)),
        lambda: LambdaTransformer(func=lambda d: d.assign(load_forecast=d["load_forecast"])),  # unchanged
    ],
)
def test_no_warning_without_an_overwrite_that_reads_another_column(build):
    _, messages = _warned(lambda: build().transform(frame()))
    assert messages == []


def test_a_later_expression_overwriting_a_column_an_earlier_one_added_is_judged_the_same():
    _, messages = _warned(
        lambda: LambdaTransformer(
            columns={"residual": "load_forecast - solar_forecast", "load_forecast": "residual + wind_forecast"}
        ).transform(frame())
    )
    assert len(messages) == 1 and "'load_forecast'" in messages[0]


def test_a_func_that_edits_in_place_is_seen_and_leaves_the_caller_s_frame_alone():
    """Without a copy the caller's frame changed with the result, so nothing looked overwritten and no warning came."""

    def net(d):
        d["load_forecast"] = d["load_forecast"] - d["solar_forecast"]
        return d

    df = frame()
    before = df.copy(deep=True)
    out, messages = _warned(lambda: LambdaTransformer(func=net).transform(df))
    pd.testing.assert_frame_equal(df, before)
    pd.testing.assert_series_equal(
        out["load_forecast"], before["load_forecast"] - before["solar_forecast"], check_names=False
    )
    assert len(messages) == 1 and "'load_forecast'" in messages[0] and "['solar_forecast']" in messages[0]


@pytest.mark.parametrize(
    "columns",
    [
        {"load_forecast": "load_forecast - load_forecast.mean()"},
        {"load_forecast": lambda d: d["load_forecast"] / d["load_forecast"].mean()},
        {"load_forecast": lambda d: d.load_forecast.clip(upper=d.load_forecast.max())},
    ],
    ids=["string-method", "lambda-method", "lambda-attribute"],
)
def test_a_method_is_no_column_of_its_name(columns):
    """A frame can have columns called `mean`, `max` and `clip`: `load_forecast.mean()` reads none of them."""
    df = frame().assign(mean=1.0, max=2.0, clip=4.0)
    _, messages = _warned(lambda: LambdaTransformer(columns=columns).transform(df))
    assert messages == []


def test_a_column_by_such_a_name_still_counts_where_it_is_read():
    df = frame().assign(mean=1.0)
    for expr in ("load_forecast - mean", lambda d: d["load_forecast"] - d["mean"]):
        _, messages = _warned(lambda expr=expr: LambdaTransformer(columns={"load_forecast": expr}).transform(df))
        assert len(messages) == 1 and "['mean']" in messages[0]


def test_a_func_that_rescales_a_column_beside_another_output_does_not_warn():
    """The solar forecast is read for the new column, not for the load, which is its old self in GW with 2 % losses."""

    def scaled(d):
        return d.assign(
            load_forecast=d["load_forecast"] * 1.02 / 1000 + 5, net=d["wind_forecast"] - d["solar_forecast"]
        )

    df = frame()
    df.iloc[3, 0] = np.nan
    _, messages = _warned(lambda: LambdaTransformer(func=scaled).transform(df))
    assert messages == []


@pytest.mark.parametrize(
    "func",
    [
        lambda d: d.assign(load_forecast=d["load_forecast"] - d["solar_forecast"], net=d["wind_forecast"] * 2),
        lambda d: d.assign(load_forecast=d["load_forecast"] / d["solar_forecast"].max()),  # its only output reads it
    ],
    ids=["beside-a-new-column", "scaled-by-another-column"],
)
def test_a_func_that_makes_a_column_from_another_warns_whatever_else_it_makes(func):
    _, messages = _warned(lambda: LambdaTransformer(func=func).transform(frame()))
    assert len(messages) == 1 and "'load_forecast'" in messages[0]


def _net(d):
    return d["load_forecast"] - d["solar_forecast"]


@pytest.mark.parametrize(
    "expr",
    [lambda d: _net(d), functools.partial(_net), lambda d: d.iloc[:, 0] - d.iloc[:, 2]],
    ids=["helper", "partial", "position"],
)
def test_what_the_warning_does_not_see(expr):
    """The docs say so: the expression is read, not what it does. If one of these starts to warn, tell the docs."""
    _, messages = _warned(lambda: LambdaTransformer(columns={"load_forecast": expr}).transform(frame()))
    assert messages == []
