"""IMF PCPS provider: SDMX-ML parsing, request shape, release model. Offline, synthetic numbers."""

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources import fuel as fuel_module
from epftoolbox2.data.sources._fuel import FuelSourceError
from epftoolbox2.data.sources._fuel.imf import PROVIDER, parse_sdmx
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources.fuel import FuelSource

IDS = ["imf_gas_eu", "imf_coal_au", "imf_coal_za", "imf_brent"]
HEAD = (
    "<?xml version='1.0' encoding='UTF-8'?><message:StructureSpecificData "
    'xmlns:message="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message" '
    'xmlns:ss="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/data/structurespecific">'
    '<message:DataSet PUBLICATION_DATE="2026-10-06T17:27:04Z" LICENSE="(c) IMF">'
)
TAIL = "</message:DataSet></message:StructureSpecificData>"


def xml(data, extra=""):
    body = ""
    for ind, obs in data.items():
        body += f'<Series COUNTRY="G001" INDICATOR="{ind}" DATA_TRANSFORMATION="USD" FREQUENCY="M" SCALE="0">'
        body += "".join(f'<Obs TIME_PERIOD="{p}" OBS_VALUE="{v}" DERIVATION_TYPE="R"/>' for p, v in obs)
        body += "</Series>"
    return HEAD + extra + body + TAIL


GOOD = {
    "PNGASEU": [("2026-M07", 10.5), ("2026-M08", 11.5), ("2026-M09", 12.5)],
    "PCOALAU": [("2026-M07", 100), ("2026-M08", 101), ("2026-M09", 102)],
    "PCOALSA": [("2026-M07", 90), ("2026-M08", 91), ("2026-M09", 92)],
    "POILBRE": [("2026-M07", 70), ("2026-M08", 71), ("2026-M09", 72)],
}


class Resp:
    def __init__(self, text):
        self.text = text


class FakeHttp:
    def __init__(self, text):
        self.text, self.calls = text, []

    def get(self, url, label, params=None, headers=None, ca_bundle=None, timeout=None):
        self.calls.append((url, params))
        return Resp(self.text)


def spec(sid):
    return _fuel.CATALOGUE[sid]


def test_parsing_labels_each_month_by_its_first_day():
    got = parse_sdmx(xml(GOOD))
    assert list(got["PNGASEU"].index) == [
        pd.Timestamp("2026-07-01"),
        pd.Timestamp("2026-08-01"),
        pd.Timestamp("2026-09-01"),
    ]
    assert got["POILBRE"].tolist() == [70.0, 71.0, 72.0]


def test_one_request_with_all_indicators_and_start_period():
    http = FakeHttp(xml(GOOD))
    got = PROVIDER.fetch(http, [spec(i) for i in IDS], pd.Timestamp("2026-07-15"), pd.Timestamp("2026-11-08"))
    ((url, params),) = http.calls
    assert url.endswith("/PCPS/G001.PCOALAU+PCOALSA+PNGASEU+POILBRE.USD.M")
    assert params == {"startPeriod": "2026-07"}
    assert got["imf_coal_za"].iloc[-1] == 92.0 and got["imf_gas_eu"].iloc[0] == 10.5


def test_malformed_answers_raise():
    with pytest.raises(FuelSourceError, match="DTD"):
        parse_sdmx('<!DOCTYPE x [<!ENTITY a "b">]>' + xml(GOOD))
    with pytest.raises(FuelSourceError, match="not valid XML"):
        parse_sdmx("<html>")
    with pytest.raises(FuelSourceError, match="root"):
        parse_sdmx("<error/>")
    with pytest.raises(FuelSourceError, match="TIME_PERIOD"):
        parse_sdmx(xml({"POILBRE": [("2026-09", 1)]}))
    with pytest.raises(FuelSourceError, match="non-numeric"):
        parse_sdmx(xml({"POILBRE": [("2026-M09", "n/a")]}))


def test_missing_indicator_in_a_range_that_should_have_data_raises_but_a_future_range_is_empty():
    partial = {k: v for k, v in GOOD.items() if k != "POILBRE"}
    with pytest.raises(FuelSourceError, match="POILBRE"):
        PROVIDER.fetch(
            FakeHttp(xml(partial)), [spec("imf_brent")], pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-08")
        )
    got = PROVIDER.fetch(
        FakeHttp(xml({})), [spec("imf_brent")], pd.Timestamp.now().normalize(), pd.Timestamp.now().normalize()
    )
    assert got["imf_brent"].empty


def test_release_is_the_fifteenth_of_the_next_month():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-08-01", "2026-09-01"]))
    s = spec("imf_gas_eu")
    days = pd.DatetimeIndex(["2026-10-14", "2026-10-15"])
    values, _, _ = as_known(obs, s, s.release, days, "11:45", "UTC", s.max_age)
    np.testing.assert_array_equal(values, [1.0, 2.0])


def test_end_to_end_through_fuelsource(monkeypatch):
    monkeypatch.setattr(fuel_module, "Http", lambda session, logger: FakeHttp(xml(GOOD)))
    df = FuelSource("imf_brent", timezone="UTC", freq="1D").fetch(
        pd.Timestamp("2026-10-14", tz="UTC"), pd.Timestamp("2026-10-16", tz="UTC")
    )
    assert df["fuel_imf_brent"].tolist() == [71.0, 72.0]
    assert df["fuel_imf_brent_age"].tolist() == [44, 15]  # Aug 31 -> Oct 14; Sep 30 -> Oct 15


def test_catalogue_entries():
    for sid in IDS:
        s = spec(sid)
        assert s.period == "month" and s.vintage == "latest_revision" and s.max_age == 75
        assert s.release.day_of_month == 15 and s.release.months_after == 1
    assert "IMF" in PROVIDER.attribution or "International Monetary Fund" in PROVIDER.attribution


@pytest.mark.integration
def test_live_imf():
    import logging

    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    today = pd.Timestamp.now().normalize()
    got = PROVIDER.fetch(http, [spec(i) for i in IDS], today - pd.Timedelta(days=400), today)
    for sid, series in got.items():
        assert len(series) >= 6 and series.index[-1] <= today
        assert series.between(1, 1000).all(), sid
