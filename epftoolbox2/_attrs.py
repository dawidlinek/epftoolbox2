"""What the library's transformers write into `DataFrame.attrs` for the information set, and how it stays with a frame.

Every key starts with "epftoolbox2_" and holds one string: pandas deep-copies `attrs` on every operation, writes them into Parquet
as JSON, and keeps them in a `concat` only where they compare equal.
"""

import pandas as pd

ATTRS_PREFIX = "epftoolbox2_"


def carry_attrs(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """`after`, with what the library's transformers wrote into the `attrs` of the frame it was made from, where it has none: a
    transformer that builds a new frame drops `attrs`."""
    for key, value in before.attrs.items():
        if isinstance(key, str) and key.startswith(ATTRS_PREFIX):
            after.attrs.setdefault(key, value)
    return after
