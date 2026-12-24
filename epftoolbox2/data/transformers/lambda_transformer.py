import ast
import inspect
import linecache
import re
import warnings
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from .base import Transformer

ColumnExpr = Union[str, Callable[[pd.DataFrame], pd.Series]]


class LambdaTransformer(Transformer):
    """Custom columns or a custom transform, for one-off feature arithmetic that doesn't need its own class.

    Exactly one of `func` and `columns` must be given.

    Args:
        func: A `df -> df` lambda for full control over the output frame, either a real lambda or its source
            as a string (``"lambda df: df.assign(spread=df['price'] - df['price_d-1'])"``). It is given a copy, so
            an edit in place never reaches the frame passed to `transform`.
        columns: A dict `{new_or_existing_column: expression}`. Each expression is a `df -> Series` lambda
            (real or as a ``"lambda df: ..."`` string), or any other string, which is evaluated with
            `df.eval(...)`. Entries run in the order given, each against the frame as built so far, so a later
            expression may refer to a column an earlier one just added.

    Lambdas are saved to YAML as their source text. A real lambda is converted when its source can be
    recovered unambiguously and it only uses its argument, `pd`, `np` and builtins; one that closes over
    other variables (``lambda df: df.x * k``) can't be saved and raises `TypeError` on `save()`: write the
    value into the lambda, or pass the lambda as a string. Named functions (`def`) are never saved. Text
    lambdas are evaluated with `pd`, `np` and the builtins in scope, so loading a pipeline YAML runs the code
    in it: only load pipeline files you trust.

    Column names that `df.eval` can't parse as a plain identifier (spaces, operators, a name starting with a
    digit, ...) need backticks, exactly as in `pandas.DataFrame.eval`: ``"`price (EUR)` - load"``.

    The result must have exactly the same index as the input: the same rows, in the same order. `columns`
    mode can't break this (it only ever assigns aligned columns onto a copy of the input), but a `func` that
    resamples, filters or reorders rows raises `ValueError` instead of silently changing what runs after it.

    Nothing here understands look-ahead. Same-row arithmetic (`"load_forecast - wind_forecast"`) only
    combines values already on that row, so it adds no look-ahead of its own. But the information set judges a column
    by its name's rule, and a new column has none (it is refused until you give it one), while a column this
    transformer OVERWRITES keeps its old rule: `load_forecast - generation_solar_forecast` written over
    `load_forecast` is judged as the day-ahead load forecast, though it holds the solar forecast, published later.
    So an expression that overwrites an existing column while reading another one warns; give the result a new name
    and a rule. The warning reads the expression, not what it does: a column read by a helper function, a
    `functools.partial`, a name held in a variable or default argument, or a position (`df.iloc[:, 1]`) is not seen,
    so no warning is no proof. `df[c].shift(-1)`, `.bfill()`, a rolling window that reaches past the current row, or
    normalising with a whole-sample statistic (mean/std/min/max of the entire column, computed once over the loaded
    range) all pull in values a forecast issued on that row's day would not yet have. Writing a leak-free expression is your responsibility; see the docs page.

    Example:
        >>> df = LambdaTransformer(
        ...     columns={"residual_load": "load_forecast - wind_forecast - solar_forecast"}
        ... ).transform(df)
        >>> df = LambdaTransformer(func=lambda df: df.assign(spread=df["price"] - df["price_d-1"])).transform(df)
    """

    def __init__(
        self,
        func: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        columns: Optional[dict] = None,
    ):
        if (func is None) == (columns is None):
            raise ValueError("LambdaTransformer needs exactly one of `func` or `columns`, not both or neither")
        self._func = None
        self._exprs = None
        if func is not None:
            if isinstance(func, str):
                self._func = _compile_lambda(func, "func")
            elif callable(func):
                self._func = func
                func = _lambda_source(func) or func
            else:
                raise TypeError(f"func must be a lambda or its source text, got {type(func).__name__}")
        if columns is not None:
            if not isinstance(columns, dict):
                raise TypeError(f"columns must be a dict {{column: expression}}, got {type(columns).__name__}")
            if not columns:
                raise ValueError("columns must not be empty")
            bad = {k: v for k, v in columns.items() if not (isinstance(v, str) or callable(v))}
            if bad:
                raise TypeError(f"columns values must be a string or a callable df -> Series, got {bad}")
            self._exprs = {}
            saved = {}
            for name, expr in columns.items():
                if callable(expr):
                    self._exprs[name] = expr
                    saved[name] = _lambda_source(expr) or expr
                elif _is_lambda_text(expr):
                    self._exprs[name] = _compile_lambda(expr, f"columns[{name!r}]")
                    saved[name] = expr
                else:
                    self._exprs[name] = expr
                    saved[name] = expr
            columns = saved

        self.func = func
        self.columns = columns

    def lookback_days(self) -> None:
        """A function can read any row: it can't be told."""
        return None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._func is not None:
            # A copy: an edit in place would change `df` too, and nothing would look overwritten.
            result = self._func(df.copy())
            if isinstance(result, pd.DataFrame):
                changed = [c for c in df.columns if c in result.columns and _changed(df[c], result[c])]
                if len(changed) + len(result.columns.difference(df.columns)) > 1:
                    # The other columns it read can be for another of its outputs: one that is its old self rescaled isn't
                    # made from them.
                    changed = [c for c in changed if not _rescaled(df[c], result[c])]
                _warn_overwrite(changed, _names_read(self._func, df.columns), "func")
        else:
            result = df.copy()
            for name, expr in self._exprs.items():
                if name in result.columns:
                    _warn_overwrite([name], _names_read(expr, result.columns), f"columns[{name!r}]")
                result[name] = expr(result) if callable(expr) else result.eval(expr)

        if not isinstance(result, pd.DataFrame) or not result.index.equals(df.index):
            raise ValueError(
                "LambdaTransformer changed the index: the result must have exactly the same rows, in the same "
                "order, as the input. A transform that resamples, drops or reorders rows belongs in a dedicated "
                "transformer, not here."
            )
        return result


_NAMESPACE = {"pd": pd, "np": np}


def _changed(before: pd.Series, after: pd.Series) -> bool:
    """Whether a column's values differ (NaN equal to NaN)."""
    if not before.index.equals(after.index):
        return True
    try:
        return not before.equals(after)
    except Exception:
        return True


def _rescaled(before: pd.Series, after: pd.Series) -> bool:
    """Whether `after` is `before` times a number plus a number (a unit, a loss factor, an offset), to rounding."""
    try:
        x, y = before.to_numpy(dtype=np.float64, na_value=np.nan), after.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        return False
    held = np.isfinite(x)
    if not np.array_equal(held, np.isfinite(y)) or not held.any():
        return False
    x, y = x[held], y[held]
    low, high = x.argmin(), x.argmax()
    if x[low] == x[high]:
        return bool(np.all(y == y[0]))
    slope = (y[high] - y[low]) / (x[high] - x[low])
    return bool(np.allclose(y, y[low] + slope * (x - x[low]), rtol=1e-9, atol=1e-9 * np.abs(y).max()))


def _names_in_text(expr: str) -> set:
    """The names an `eval` string reads: every identifier that isn't a function called (`sqrt(load)`) or a method or attribute
    (`load.mean()`), and the backticked ones."""
    quoted = re.findall(r"`([^`]+)`", expr)
    text = expr
    for i, name in enumerate(quoted):
        text = text.replace(f"`{name}`", f"_backticked_{i}_", 1)
    try:
        nodes = list(ast.walk(ast.parse(text.strip())))
    except SyntaxError:  # not plain Python (`@x`): every word of it
        return set(quoted) | set(re.findall(r"[A-Za-z_]\w*", text))
    called = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    return set(quoted) | {node.id for node in nodes if isinstance(node, ast.Name) and id(node) not in called}


def _names_read(expr, columns) -> set:
    """The columns an expression names: those of an `eval` string (`_names_in_text`), string constants and attribute names of a
    function's code (`df["x"]`, `df.x`; `df.mean` is the frame's method whatever its columns are called). What it reads through
    another function, a variable or a position is not seen."""
    columns = set(columns)
    if isinstance(expr, str):
        return _names_in_text(expr) & columns
    found, todo = set(), [getattr(expr, "__code__", None)]
    while todo:
        code = todo.pop()
        if code is None:
            continue
        found |= {name for name in code.co_names if not hasattr(pd.DataFrame, name)}
        for const in code.co_consts:
            if isinstance(const, str):
                found.add(const)
            elif isinstance(const, tuple):
                found |= {c for c in const if isinstance(c, str)}
            elif hasattr(const, "co_code"):
                todo.append(const)
    return found & columns


def _warn_overwrite(overwritten, read, where: str) -> None:
    """Warn when an expression replaces an existing column while reading another one: the information set keeps the
    replaced column's rule, which says nothing about the other column's."""
    for name in overwritten:
        others = sorted(read - {name})
        if others:
            warnings.warn(
                f"LambdaTransformer {where} overwrites the existing column {name!r} from {others}. The information set "
                f"still judges {name!r} by its own rule, as if it held nothing from {others}, which may be published "
                f"later: a forecast can read it before it was known. Write the result to a new column and give that "
                f"column a rule (InformationSet(rules={{...}})), or give the later column's rule to {name!r}.",
                UserWarning,
                stacklevel=3,
            )


def _is_lambda_text(text: str) -> bool:
    return text.lstrip().startswith("lambda")


def _compile_lambda(text: str, where: str) -> Callable:
    """Evaluate the source of a lambda with `pd`, `np` and the builtins in scope."""
    if not _is_lambda_text(text):
        raise ValueError(f'{where} must be a lambda, e.g. \'lambda df: df.assign(x=df["a"] - df["b"])\'')
    try:
        fn = eval(text, dict(_NAMESPACE))
    except SyntaxError as e:
        raise ValueError(f"{where} is not valid Python: {e.msg} in {text!r}") from None
    if not callable(fn):
        raise ValueError(f"{where} must evaluate to a callable, got {type(fn).__name__}")
    return fn


def _lambda_source(fn: Callable) -> Optional[str]:
    """Source text of a self-contained lambda, or None if it can't be recovered unambiguously.

    The lambda is found by parsing the file (or notebook cell) it was defined in and keeping the only lambda
    node on its first line that compiles to the same code as `fn`. It must not close over local variables and
    may only use `pd`, `np` and builtins as globals, so that the text means the same thing when reloaded.
    """
    code = getattr(fn, "__code__", None)
    if code is None or getattr(fn, "__name__", None) != "<lambda>":
        return None
    try:
        free = inspect.getclosurevars(fn)
    except (TypeError, ValueError):
        return None
    if free.nonlocals or set(free.globals) - set(_NAMESPACE):
        return None
    source = "".join(linecache.getlines(code.co_filename))
    if not source:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    exact, similar = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Lambda) and node.lineno == code.co_firstlineno:
            text = ast.get_source_segment(source, node)
            if text is None:
                continue
            try:
                other = eval(compile(text, "<lambda>", "eval"), dict(_NAMESPACE)).__code__
            except Exception:
                continue
            # Bytecode can differ for the same source (e.g. CPython 3.14 compiles `np.log(...)` differently when
            # `np` comes from an import in the same file), so fall back to names, constants and arguments, and
            # give up rather than guess when two different lambdas on the line both fit.
            if _signature(other) == _signature(code):
                similar.add(text)
                if other.co_code == code.co_code:
                    exact.add(text)
    for found in (exact, similar):
        if len(found) == 1:
            return found.pop()
    return None


def _signature(code) -> tuple:
    return code.co_names, code.co_consts, code.co_varnames, code.co_argcount
