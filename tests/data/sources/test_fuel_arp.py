"""ARP PSCMI provider: JSON parsing, TLS bundle, release model. Offline, synthetic numbers."""

import numpy as np
import pandas as pd
import pytest

from epftoolbox2.data.sources import _fuel
from epftoolbox2.data.sources import fuel as fuel_module
from epftoolbox2.data.sources._fuel import FuelSourceError
from epftoolbox2.data.sources._fuel.arp import INTERMEDIATE, PROVIDER, ArpProvider, parse_indices
from epftoolbox2.data.sources._fuel.spec import as_known
from epftoolbox2.data.sources.fuel import FuelSource

IDS = ["arp_pscmi1", "arp_pscmi2", "arp_pscmi1_gj", "arp_pscmi2_gj"]
DATES = ["07.2026", "08.2026", "09.2026"]


def payload(dates=DATES):
    return {
        "field_data_left_left": {
            "data": [{"date": d, "value2": 300.0 + i, "value3": 14.0 + i} for i, d in enumerate(dates)],
            "series": [
                {"name": "PSCMI 1/T [PLN/T]", "field": "value2"},
                {"name": "PSCMI 1/Q [PLN/GJ]", "field": "value3"},
            ],
        },
        "field_data_left_right": {"data": [{"date": d} for d in dates], "series": []},
        "field_right_left": {
            "data": [{"date": d, "value4": 400.0 + i, "value5": 18.0 + i} for i, d in enumerate(dates)],
            "series": [
                {"name": "PSCMI 2/T [PLN/T]", "field": "value4"},
                {"name": "PSCMI 2/Q [PLN/GJ]", "field": "value5"},
            ],
        },
        "field_right_right": {"data": [{"date": d} for d in dates], "series": []},
    }


class Resp:
    def __init__(self, data):
        self.data = data

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class FakeHttp:
    def __init__(self, data):
        self.data, self.calls = data, []

    def get(self, url, label, params=None, headers=None, verify=True, timeout=None):
        self.calls.append((url, verify))
        return Resp(self.data)


def spec(sid):
    return _fuel.CATALOGUE[sid]


def test_parsing_labels_months_and_picks_fields():
    http = FakeHttp(payload())
    got = PROVIDER.fetch(http, [spec(i) for i in IDS], pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-08"))
    assert list(got["arp_pscmi1"].index) == [
        pd.Timestamp("2026-07-01"),
        pd.Timestamp("2026-08-01"),
        pd.Timestamp("2026-09-01"),
    ]
    assert got["arp_pscmi1"].tolist() == [300.0, 301.0, 302.0]
    assert got["arp_pscmi2"].iloc[-1] == 402.0
    assert got["arp_pscmi1_gj"].iloc[0] == 14.0 and got["arp_pscmi2_gj"].iloc[0] == 18.0


def test_request_verifies_with_a_bundle_containing_certifi_and_the_intermediate():
    http = FakeHttp(payload())
    provider = ArpProvider()
    provider.fetch(http, [spec("arp_pscmi1")], pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-08"))
    ((url, verify),) = http.calls
    assert url == "https://polskirynekwegla.pl/coal-index/212/json"
    assert verify not in (True, False, None) and isinstance(verify, str)
    bundle = open(verify).read()
    assert INTERMEDIATE.read_text().strip() in bundle
    assert bundle.count("BEGIN CERTIFICATE") > 100  # certifi's roots are there too


def test_shipped_intermediate_is_a_certificate():
    import ssl

    context = ssl.create_default_context(cadata=INTERMEDIATE.read_text())
    (cert,) = context.get_ca_certs()
    assert ("commonName", "Certum DV TLS G2 R39 CA") in [pair for rdn in cert["subject"] for pair in rdn]


def test_malformed_answers_raise():
    with pytest.raises(FuelSourceError, match="object"):
        parse_indices([])
    bad = payload()
    del bad["field_right_left"]
    with pytest.raises(FuelSourceError, match="field_right_left"):
        parse_indices(bad)
    with pytest.raises(FuelSourceError, match="expected 'MM.YYYY'"):
        parse_indices(payload(["2026-09"]))
    odd = payload()
    odd["field_data_left_left"]["series"][0]["name"] = "something"
    with pytest.raises(FuelSourceError, match="unrecognised"):
        parse_indices(odd)
    nonnum = payload()
    nonnum["field_data_left_left"]["data"][0]["value2"] = "n/a"
    with pytest.raises(FuelSourceError, match="non-numeric"):
        parse_indices(nonnum)
    with pytest.raises(FuelSourceError, match="not JSON"):
        PROVIDER.fetch(
            FakeHttp(ValueError("x")), [spec("arp_pscmi1")], pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-08")
        )


def test_release_is_day_5_of_month_plus_two():
    obs = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-08-01", "2026-09-01"]))
    s = spec("arp_pscmi1")
    days = pd.DatetimeIndex(["2026-10-04", "2026-10-05", "2026-11-04", "2026-11-05"])
    values, ages, _ = as_known(obs, s, s.release, days, "11:45", "UTC", s.max_age)
    np.testing.assert_array_equal(values, [np.nan, 1.0, 1.0, 2.0])
    assert ages[3] == 36  # 2026-11-05 minus 2026-09-30


def test_end_to_end_through_fuelsource(monkeypatch):
    monkeypatch.setattr(fuel_module, "Http", lambda session, logger: FakeHttp(payload()))
    df = FuelSource("arp_pscmi2", timezone="UTC", freq="1D").fetch(
        pd.Timestamp("2026-11-04", tz="UTC"), pd.Timestamp("2026-11-06", tz="UTC")
    )
    assert df["fuel_arp_pscmi2"].tolist() == [401.0, 402.0]


def test_catalogue_and_attribution():
    for sid in IDS:
        s = spec(sid)
        assert s.period == "month" and s.vintage == "latest_revision" and s.max_age == 75
        assert s.release.months_after == 2 and s.release.day_of_month == 5
    assert "Agencja Rozwoju Przemysłu S.A." in PROVIDER.attribution and "polskirynekwegla.pl" in PROVIDER.attribution


@pytest.mark.integration
def test_live_arp_with_tls_verification():
    import logging

    import requests

    from epftoolbox2.data.sources._fuel import Http

    http = Http(requests.Session(), logging.getLogger("test"))
    today = pd.Timestamp.now().normalize()
    got = ArpProvider().fetch(http, [spec(i) for i in IDS], today - pd.Timedelta(days=400), today)
    for sid, series in got.items():
        assert len(series) >= 6 and series.index[-1] <= today
        assert series.between(5, 2000).all(), sid
