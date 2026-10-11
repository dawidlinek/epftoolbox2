import json
import logging
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests

from epftoolbox2.data.sources import EcmwfForecastSource
from epftoolbox2.data.sources import _ecmwf as ec
from epftoolbox2.data.sources import ecmwf as ecmwf_module
from epftoolbox2.information_set import source_rules
from epftoolbox2.pipelines import DataPipeline

HOUR = pd.Timedelta(hours=1)
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
TZ = "Europe/Warsaw"

# ---------------------------------------------------------------------------
# A synthetic archive. Every stored value encodes the run it belongs to and its lead, so a test can tell from a
# returned value exactly which run and which hour of it a row used:
#   2t (°C) at step s of the run initialised at I = hours(I) / 1000 + s / 10000 ... kept apart below
# Medium range (TIGGE / Open Data): instantaneous 2t = 1000 * days(I) + s, linear in s, so linear interpolation
# returns 1000 * days(I) + lead hours exactly; tp accumulates 1 mm per hour, ssr 3600 J per hour (1 W m-2).
# S2S: the daily-mean 2t of window k = 1000 * days(I) + k.
# ---------------------------------------------------------------------------


def utc(value) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize("UTC") if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value)


def _days(init: pd.Timestamp) -> float:
    return (init - EPOCH) / pd.Timedelta(days=1)


def medium_range_table(init: pd.Timestamp, max_step: int = 360, missing=()) -> pd.DataFrame:
    rows = []
    for step in range(0, max_step + 1, 6):
        if "2t" not in missing:
            rows.append(("2t", step, step, 1000 * _days(init) + step))
        rows.append(("10u", step, step, 0.0))
        rows.append(("10v", step, step, -10.0))  # 10 m/s from the north
        rows.append(("tp", 0, step, float(step)))  # 1 mm per hour
        rows.append(("ssr", 0, step, 3600.0 * step))  # 1 W m-2
        rows.append(("tcc", step, step, 50.0))
    return pd.DataFrame(rows, columns=ec.TABLE_COLUMNS)


def s2s_table(init: pd.Timestamp, max_window: int = 45) -> pd.DataFrame:
    rows = []
    for k in range(max_window + 1):
        rows.append(("2t", 24 * k, 24 * k + 24, 1000 * _days(init) + k))
        rows.append(("tcc", 24 * k, 24 * k + 24, 40.0))
    for step in range(0, 24 * (max_window + 1) + 1, 6):
        rows.append(("10u", step, step, 3.0))
        rows.append(("10v", step, step, 4.0))  # 5 m/s
        rows.append(("tp", 0, step, step / 2.0))  # 0.5 mm per hour
    for step in range(0, 24 * (max_window + 1) + 1, 24):
        rows.append(("ssr", 0, step, 7200.0 * step))  # 2 W m-2
    return pd.DataFrame(rows, columns=ec.TABLE_COLUMNS)


def _decode_runs(blob: str):
    """Fake GRIB: a JSON list of {"archive", "init"}; returns the synthetic run tables."""
    out = {}
    for item in json.loads(blob):
        init = pd.Timestamp(item["init"])
        out[init] = s2s_table(init) if item["archive"] == "s2s" else medium_range_table(init)
    return out


class FakeEcds:
    """ECDS stand-in: records requests, finishes jobs after `delay` polls, writes a fake GRIB on download.

    `fail` fails every job with that message, or only the months in a {"YYYY-MM": message} dict; `absent` lists
    run days ("YYYY-MM-DD") a successful download leaves out."""

    def __init__(self, delay=0, fail=None, absent=(), gone=(), expired=(), poll_errors=0):
        self.requests = []
        self.delay = delay
        self.fail = fail
        self.absent = set(absent)
        self.gone = set(gone)  # job ids ECDS reports as unknown
        self.expired = set(expired)  # job ids whose results can no longer be downloaded
        self.poll_errors = poll_errors  # this many state() calls raise a network error first
        self.polls = {}
        self.downloaded = set()
        self.queued_at_submit = []

    def submit(self, collection, request):
        self.queued_at_submit.append(len(self.requests) - len(self.downloaded))
        job_id = f"job{len(self.requests)}"
        self.requests.append((collection, request))
        self.polls[job_id] = 0
        return job_id

    def state(self, job_id):
        if self.poll_errors:
            self.poll_errors -= 1
            raise requests.ConnectionError("connection reset by peer")
        if job_id in self.gone:
            return "gone", "404 job not found"
        self.polls[job_id] = self.polls.get(job_id, 0) + 1
        _, request = self.requests[int(job_id[3:])]
        fail = self.fail.get(f"{request['year']}-{request['month']}") if isinstance(self.fail, dict) else self.fail
        if fail:
            return "failed", fail
        return ("successful", "") if self.polls[job_id] > self.delay else ("pending", "")

    def download(self, job_id, target):
        if job_id in self.expired:
            return False
        self.downloaded.add(job_id)
        collection, request = self.requests[int(job_id[3:])]
        archive = "s2s" if collection == "s2s-forecasts" else "tigge"
        hour = request["time"][:2]
        inits = [
            f"{request['year']}-{request['month']}-{day}T{hour}:00:00+00:00"
            for day in request["day"]
            if f"{request['year']}-{request['month']}-{day}" not in self.absent
        ]
        Path(target).write_text(json.dumps([{"archive": archive, "init": i} for i in inits]))
        return True


def make_source(tmp_path, now, ecds=None, od_missing=(), **kwargs):
    """A source on a fake clock, fake ECDS and fake Open Data (which has every run since OPENDATA_START)."""
    kwargs.setdefault("timezone", TZ)
    kwargs.setdefault("columns", ["temperature_2m"])
    source = EcmwfForecastSource(52.23, 21.01, store_dir=str(tmp_path / "store"), **kwargs)
    source._now = lambda: utc(now)
    source._sleep = lambda seconds: None
    source._ecds = ecds or FakeEcds()
    source._decode_file = lambda path, cells: _decode_runs(Path(path).read_text())

    def decode(messages, cells):
        out = {}
        for message in messages:
            iso, last_step = message.decode().split("|")
            out[pd.Timestamp(iso)] = medium_range_table(pd.Timestamp(iso), int(last_step))
        return out

    source._decode = decode
    source.opendata_calls = []

    def fetch_run(client, init, params, steps):
        """Every run since OPENDATA_START, published step by step: up to 24 h 7.5 h after the start, all of it
        from 8 h on, except the runs in `od_missing`."""
        source.opendata_calls.append(init)
        age = source._now() - init
        if init in od_missing or init < ec.OPENDATA_START:
            return None
        if age < pd.Timedelta(hours=7.5):
            return None
        complete = age >= pd.Timedelta(hours=8)
        return [f"{init.isoformat()}|{max(steps) if complete else 24}".encode()], complete

    return source, fetch_run


@pytest.fixture
def opendata(monkeypatch):
    def install(fetch_run):
        monkeypatch.setattr(ec.OpenDataClient, "fetch_run", fetch_run)

    return install


def build(tmp_path, opendata, now, **kwargs):
    source, fetch_run = make_source(tmp_path, now, **kwargs)
    opendata(fetch_run)
    return source


def lead_of(value, init):
    """Lead hours encoded in a medium-range 2t value of run `init`."""
    return value - 1000 * _days(init)


# ---------------------------------------------------------------------------
# Units and evaluation of a run
# ---------------------------------------------------------------------------


class TestCanonicalUnits:
    @pytest.mark.parametrize(
        "param,units,value,expected",
        [
            ("2t", "K", 273.15, 0.0),
            ("msl", "Pa", 101325.0, 1013.25),
            ("tcc", "%", 55.0, 55.0),
            ("tcc", "(0 - 1)", 0.55, 55.0),
            ("tp", "m", 0.003, 3.0),
            ("tp", "kg m**-2", 3.0, 3.0),
            ("ssr", "J m**-2", 3600.0, 3600.0),
        ],
    )
    def test_archives_agree_after_conversion(self, param, units, value, expected):
        assert ec.canonical(param, units, np.array([value]))[0] == pytest.approx(expected)

    def test_unknown_unit_raises_instead_of_guessing(self):
        with pytest.raises(ValueError, match="unexpected units"):
            ec.canonical("tp", "mm", np.array([1.0]))


class TestHourlyValues:
    def test_instants_interpolated_within_the_run(self):
        table = medium_range_table(EPOCH)
        out = ec.hourly_values(table, np.array([0, 3, 6, 359, 360, 361, np.nan]), ["temperature_2m"])
        np.testing.assert_allclose(out["temperature_2m"][:5], [0, 3, 6, 359, 360])
        assert np.isnan(out["temperature_2m"][5:]).all()

    def test_accumulations_are_rates_over_the_hour_ending_at_valid_time(self):
        table = medium_range_table(EPOCH)
        table.loc[(table["param"] == "tp") & (table["end"] >= 12), "value"] += 6.0  # 6 mm more in (6, 12]
        out = ec.hourly_values(table, np.array([0, 1, 6, 7, 12, 13]), ["precipitation", "net_solar_radiation"])
        np.testing.assert_allclose(out["precipitation"][1:], [1, 1, 2, 2, 1])
        assert np.isnan(out["precipitation"][0])  # no hour ends at the run's start
        np.testing.assert_allclose(out["net_solar_radiation"][1:], 1.0)

    def test_wind_speed_and_direction_from_components(self):
        out = ec.hourly_values(medium_range_table(EPOCH), np.array([6.0]), ["wind_speed_10m", "wind_direction_10m"])
        assert out["wind_speed_10m"][0] == pytest.approx(36.0)  # km/h, like Open-Meteo
        assert out["wind_direction_10m"][0] == pytest.approx(0.0)  # from the north

    def test_missing_step_is_not_bridged(self):
        table = medium_range_table(EPOCH)
        table.loc[(table["param"] == "2t") & (table["end"] == 12), "value"] = np.nan
        out = ec.hourly_values(table, np.array([5, 7, 12, 17, 19]), ["temperature_2m"])
        assert out["temperature_2m"][0] == pytest.approx(5)
        assert np.isnan(out["temperature_2m"][1:4]).all()
        assert out["temperature_2m"][4] == pytest.approx(19)


class TestDailyValues:
    def test_s2s_daily_means(self):
        init = pd.Timestamp("2025-01-01", tz="UTC")
        cols = ["temperature_2m", "cloud_cover", "wind_speed_10m", "precipitation", "net_solar_radiation"]
        out = ec.daily_values(s2s_table(init), np.array([0, 20, 45, 46]), cols)
        np.testing.assert_allclose(out["temperature_2m"][:3], 1000 * _days(init) + np.array([0, 20, 45]))
        np.testing.assert_allclose(out["cloud_cover"][:3], 40)
        np.testing.assert_allclose(out["wind_speed_10m"][:3], 18)  # 5 m/s
        np.testing.assert_allclose(out["precipitation"][:3], 0.5)
        np.testing.assert_allclose(out["net_solar_radiation"][:3], 2.0)
        assert all(np.isnan(out[c][3]) for c in cols)  # beyond the run

    def test_pressure_has_no_daily_mean(self):
        with pytest.raises(ValueError, match="no daily value"):
            ec.daily_values(s2s_table(EPOCH), np.array([0]), ["pressure_msl"])


class TestS2SCalendar:
    @pytest.mark.parametrize(
        "day,expected",
        [
            ("2022-03-07", "2022-03-07"),  # Monday
            ("2022-03-08", "2022-03-07"),
            ("2022-03-09", "2022-03-07"),
            ("2022-03-10", "2022-03-10"),  # Thursday
            ("2022-03-13", "2022-03-10"),  # Sunday
            ("2023-06-27", "2023-06-26"),  # the Tuesday before daily runs began
            ("2023-06-28", "2023-06-28"),
            ("2026-10-08", "2026-10-08"),
        ],
    )
    def test_latest_run(self, day, expected):
        assert ec.latest_s2s_run(pd.Timestamp(day)) == pd.Timestamp(expected)


class TestGribPlumbing:
    def test_split_messages(self):
        def message(payload: bytes) -> bytes:
            length = 16 + len(payload) + 4
            return b"GRIB\x00\x00\x00\x02" + length.to_bytes(8, "big") + payload + b"7777"

        a, b = message(b"one"), message(b"second")
        assert list(ec.split_messages(b"junk" + a + b)) == [a, b]

    def test_merge_adjacent_ranges(self):
        assert ec._merge_ranges([(0, 10), (10, 5), (40, 2)]) == [(0, 14, 2), (40, 41, 1)]


# ---------------------------------------------------------------------------
# The run store
# ---------------------------------------------------------------------------


class TestRunStore:
    def test_round_trip_and_requested_extent(self, tmp_path):
        store, init = ec.RunStore(str(tmp_path)), pd.Timestamp("2025-01-01", tz="UTC")
        store.write("tigge", "p", init, 192, ["2t", "tp"], medium_range_table(init, 192))
        assert store.read("tigge", "p", init, 192, ["2t"]) is not None
        assert store.read("tigge", "p", init, 198, ["2t"]) is None  # needs more steps
        assert store.read("tigge", "p", init, 192, ["2t", "tcc"]) is None  # needs another field
        table = store.read("tigge", "p", init, 100, ["tp"])
        assert set(table["param"]) == {"tp"}

    def test_requested_but_absent_field_counts_as_fetched(self, tmp_path):
        store, init = ec.RunStore(str(tmp_path)), pd.Timestamp("2025-01-01", tz="UTC")
        store.write("opendata", "p", init, 192, ["2t", "tcc"], medium_range_table(init, 192)[lambda t: t.param == "2t"])
        table = store.read("opendata", "p", init, 192, ["2t", "tcc"])
        assert table is not None and set(table["param"]) == {"2t"}

    def test_run_spread_over_files_is_combined_and_superseded_files_removed(self, tmp_path):
        store, init = ec.RunStore(str(tmp_path)), pd.Timestamp("2025-01-01", tz="UTC")
        table = s2s_table(init)
        store.write("s2s", "p", init, 1104, ["2t"], table)
        assert store.read("s2s", "p", init, 1104, ["2t", "tp"]) is None
        store.write("s2s", "p", init, 1104, ["tp"], table)
        assert set(store.read("s2s", "p", init, 1104, ["2t", "tp"])["param"]) == {"2t", "tp"}
        store.write("s2s", "p", init, 1104, ["2t", "tp"], table)
        assert len(list((tmp_path / f"v{ec.STORE_VERSION}" / "s2s" / "p").glob("*.parquet"))) == 1

    def test_jobs_file(self, tmp_path):
        store = ec.RunStore(str(tmp_path))
        store.update_job("a", {"x": 1})
        store.update_job("b", {"x": 2})
        store.update_job("a", None)
        assert store.jobs() == {"b": {"x": 2}}


# ---------------------------------------------------------------------------
# Open Data client
# ---------------------------------------------------------------------------


def _response(status, content=b""):
    response = Mock()
    response.status_code = status
    response.content = content
    return response


class TestOpenDataClient:
    INIT = pd.Timestamp("2026-10-08 00:00", tz="UTC")

    def client(self, responses, now="2026-10-09"):
        session = Mock()
        session.get.side_effect = responses
        client = ec.OpenDataClient(session, logging.getLogger("t"), lambda: pd.Timestamp(now, tz="UTC"), lambda s: None)
        return client, session

    def test_reads_only_requested_fields_with_ranges(self):
        index = "\n".join(
            json.dumps({"param": p, "levtype": lev, "type": "fc", "_offset": off, "_length": 10})
            for p, lev, off in [("2t", "sfc", 0), ("10u", "sfc", 10), ("t", "pl", 20), ("tp", "sfc", 40)]
        ).encode()
        client, session = self.client([_response(200, index), _response(206, b"A"), _response(206, b"B")])
        assert client.fetch_run(self.INIT, ["2t", "10u", "tp"], [0]) == ([], True)  # bodies aren't GRIB here
        ranges = [call.kwargs["headers"]["Range"] for call in session.get.call_args_list[1:]]
        assert ranges == ["bytes=0-19", "bytes=40-49"]
        assert session.get.call_args_list[0].args[0].startswith("https://data.ecmwf.int/forecasts/20261008/00z/")

    def test_throttling_body_with_http_200_is_retried(self):
        index = json.dumps({"param": "2t", "levtype": "sfc", "_offset": 0, "_length": 5}).encode()
        client, session = self.client(
            [_response(200, b"Too Many Requests"), _response(503), _response(200, index), _response(206, b"x")]
        )
        client.fetch_run(self.INIT, ["2t"], [0])
        assert session.get.call_count == 4

    def test_missing_run_is_none(self):
        client, _ = self.client([_response(404), _response(404)])
        assert client.fetch_run(self.INIT, ["2t"], [0, 6]) is None

    def test_old_runs_go_to_the_archive_mirror_first(self):
        client, session = self.client([_response(404), _response(404)], now="2026-10-30")
        client.fetch_run(self.INIT, ["2t"], [0])
        assert "amazonaws" in session.get.call_args_list[0].args[0]


# ---------------------------------------------------------------------------
# The source: configuration
# ---------------------------------------------------------------------------


class TestConfig:
    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"horizon": 44}, "horizon"),
            ({"horizon": 0}, "horizon"),
            ({"extended_from": 16}, "extended_from"),
            ({"run": "06"}, "run"),
            ({"backend": "s3"}, "backend"),
            ({"columns": ["rain"]}, "unknown columns"),
            ({"columns": ["pressure_msl"], "horizon": 20}, "no daily mean"),
            ({"neighbourhood": 5}, "neighbourhood"),
            ({"timezone": "Mars/Base"}, "timezone"),
        ],
    )
    def test_invalid(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            EcmwfForecastSource(52.2, 21.0, **kwargs)

    def test_pressure_fine_for_hourly_leads(self):
        EcmwfForecastSource(52.2, 21.0, columns=["pressure_msl"], horizon=14)

    def test_timezone_required_at_fetch(self, tmp_path):
        source = EcmwfForecastSource(52.2, 21.0, store_dir=str(tmp_path))
        with pytest.raises(ValueError, match="timezone is required"):
            source.fetch(pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-02", tz="UTC"))

    def test_cache_config_has_everything_that_changes_output(self):
        config = EcmwfForecastSource(52.2, 21.0, timezone=TZ, store_dir="x", api_key="k").get_cache_config()
        assert set(config) == {
            "source_type", "schema_version", "latitude", "longitude", "timezone", "horizon", "columns", "run",
            "extended_from", "backend", "neighbourhood", "prefix",
        }  # fmt: skip

    def test_yaml_round_trip_keeps_key_out_of_the_file(self, tmp_path):
        path = tmp_path / "p.yaml"
        source = EcmwfForecastSource(52.2, 21.0, horizon=20, columns=["temperature_2m"], prefix="waw", api_key="sec")
        DataPipeline(timezone=TZ).add_source(source).save(path)
        assert "sec" not in path.read_text() and "${ECMWF_DATASTORES_KEY}" in path.read_text()
        os.environ["ECMWF_DATASTORES_KEY"] = "sec"
        try:
            loaded = DataPipeline.load(path).sources[0]
        finally:
            del os.environ["ECMWF_DATASTORES_KEY"]
        assert isinstance(loaded, EcmwfForecastSource)
        assert (loaded.horizon, loaded.columns, loaded.prefix, loaded.api_key) == (20, ["temperature_2m"], "waw", "sec")
        assert loaded.market_timezone == TZ

    def test_information_set_rule(self):
        source = EcmwfForecastSource(52.2, 21.0, columns=["temperature_2m", "precipitation"], prefix="waw", run="12")
        rules = source_rules([source])
        assert set(rules) == {"waw_temperature_2m", "waw_precipitation"}
        rule = rules["waw_temperature_2m"]
        assert (rule.kind, rule.time, rule.delay) == ("weather_cutoff", "12:00", "9.0h")


# ---------------------------------------------------------------------------
# The source: which run each row uses (look-ahead)
# ---------------------------------------------------------------------------


class TestRunPerRow:
    @pytest.mark.parametrize("start", ["2025-03-25", "2025-10-21"])  # both DST switches (30 March, 26 October)
    def test_every_value_comes_from_d_run_at_the_same_local_hour(self, tmp_path, opendata, start):
        source = build(tmp_path, opendata, "2026-01-15", horizon=3, backend="tigge")
        start = pd.Timestamp(start, tz="UTC")
        df = source.fetch(start, start + pd.Timedelta(days=10))
        local = df.index.tz_convert(TZ)
        for lead in (1, 2, 3):
            column = df[f"temperature_2m_d+{lead}"]
            for t, value in column.items():
                day = t.tz_convert(TZ).tz_localize(None).normalize()
                init = pd.Timestamp(day).tz_localize("UTC")  # D at 00 UTC
                target = (t.tz_convert(TZ).tz_localize(None) + pd.Timedelta(days=lead)).tz_localize(
                    TZ, ambiguous=True, nonexistent="NaT"
                )
                if target is pd.NaT:
                    assert np.isnan(value)  # the hour skipped in spring has no value
                    continue
                assert lead_of(value, init) == pytest.approx((target - init) / HOUR), (t, lead)
        assert len(set(local.normalize())) == 11  # 10 UTC days touch 11 local ones

    def test_run_12(self, tmp_path, opendata):
        source = build(tmp_path, opendata, "2026-01-15", horizon=1, backend="tigge", run="12")
        df = source.fetch(pd.Timestamp("2025-01-10", tz="UTC"), pd.Timestamp("2025-01-11", tz="UTC"))
        t = df.index[5]
        init = t.tz_convert(TZ).tz_localize(None).normalize().tz_localize("UTC") + pd.Timedelta(hours=12)
        assert lead_of(df.iloc[5, 0], init) == pytest.approx((t + pd.Timedelta(days=1) - init) / HOUR)

    def test_extended_leads_use_the_s2s_run_two_days_back(self, tmp_path, opendata):
        source = build(tmp_path, opendata, "2026-01-15", horizon=17, backend="tigge")
        df = source.fetch(pd.Timestamp("2025-06-09 22:00", tz="UTC"), pd.Timestamp("2025-06-10 22:00", tz="UTC"))
        # D = 2025-06-10 (local): the run of 2025-06-08, window k = (D + i) - 2025-06-08
        s2s_init = pd.Timestamp("2025-06-08", tz="UTC")
        for lead in (15, 16, 17):
            np.testing.assert_allclose(df[f"temperature_2m_d+{lead}"], 1000 * _days(s2s_init) + lead + 2)
        assert df["temperature_2m_d+14"].notna().all()

    def test_twice_weekly_s2s_never_looks_ahead(self, tmp_path, opendata):
        source = build(tmp_path, opendata, "2026-01-15", horizon=16, extended_from=15, backend="tigge")
        start = pd.Timestamp("2022-03-06 23:00", tz="UTC")  # local days 7 .. 13 March 2022
        df = source.fetch(start, start + pd.Timedelta(days=7))
        for t, value in df["temperature_2m_d+16"].items():
            day = t.tz_convert(TZ).tz_localize(None).normalize()
            init_days = np.floor((value) / 1000)
            init = EPOCH + pd.Timedelta(days=init_days)
            assert init.weekday() in (0, 3)
            assert init + pd.Timedelta(hours=48) <= day.tz_localize("UTC")  # released by D 00 UTC
            assert value - 1000 * init_days == (day.tz_localize("UTC") + pd.Timedelta(days=16) - init).days

    def test_hourly_leads_need_no_account(self, tmp_path, opendata):
        source = build(tmp_path, opendata, "2026-10-11 12:00", horizon=2, backend="opendata")
        source._ecds = None
        df = source.fetch(pd.Timestamp("2026-10-05", tz="UTC"), pd.Timestamp("2026-10-07", tz="UTC"))
        assert df.notna().all().all() and "settled_until" not in df.attrs


# ---------------------------------------------------------------------------
# The source: archives, waiting, settling
# ---------------------------------------------------------------------------


class TestBackends:
    NOW = "2026-10-11 12:00"

    def test_auto_uses_tigge_for_released_months_and_open_data_after(self, tmp_path, opendata):
        ecds = FakeEcds()
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1)
        df = source.fetch(pd.Timestamp("2026-09-28", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
        assert [(c, r["year"], r["month"]) for c, r in ecds.requests] == [("tigge-forecasts", "2026", "09")]
        assert ecds.requests[0][1]["day"] == ["28", "29", "30"]  # rows from 27 Sep 22:00 UTC belong to the 28th
        october = {pd.Timestamp(f"2026-10-{d:02d}", tz="UTC") for d in range(1, 11)}
        assert october <= set(source.opendata_calls)
        assert df.attrs["settled_until"] == pd.Timestamp("2026-09-30 22:00", tz="UTC").isoformat()

    def test_tigge_request_shape(self, tmp_path, opendata):
        ecds = FakeEcds()
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=7, backend="tigge", columns=["precipitation"])
        source.fetch(pd.Timestamp("2025-01-10", tz="UTC"), pd.Timestamp("2025-01-11", tz="UTC"))
        ((collection, request),) = ecds.requests
        assert collection == "tigge-forecasts"
        assert request["forecast_type"] == "control_forecast" and request["time"] == "00:00"
        assert request["variable"] == ["total_precipitation"]
        assert request["leadtime_hour"][-1] == str(24 * 7 + 36) and request["grid"] == "0.25/0.25"
        north, west, south, east = request["area"]
        assert south < 52.23 < north and west < 21.01 < east and north - south == 1.25  # 3x3 points plus one cell

    def test_s2s_requests_per_kind_of_field(self, tmp_path, opendata):
        ecds = FakeEcds()
        source = build(
            tmp_path, opendata, self.NOW, ecds=ecds, horizon=20, backend="tigge",
            columns=["temperature_2m", "precipitation", "net_solar_radiation"],
        )  # fmt: skip
        source.fetch(pd.Timestamp("2025-01-10", tz="UTC"), pd.Timestamp("2025-01-11", tz="UTC"))
        s2s = [r for c, r in ecds.requests if c == "s2s-forecasts"]
        assert [r["variable"] for r in s2s] == [
            ["2_m_temperature"], ["total_precipitation"], ["surface_net_solar_radiation"]
        ]  # fmt: skip
        assert s2s[0]["leadtime_hour"][-1] == "600_624" and s2s[1]["leadtime_hour"][-1] == "624"
        assert s2s[2]["leadtime_hour"][1] == "24" and all(r["time"] == "00:00" for r in s2s)

    def test_waits_for_queued_tigge_jobs(self, tmp_path, opendata):
        ecds = FakeEcds(delay=3)
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2025-01-10", tz="UTC"), pd.Timestamp("2025-01-12", tz="UTC"))
        assert df.notna().all().all() and ecds.polls["job0"] == 4

    def test_auto_does_not_wait_when_open_data_already_has_the_run(self, tmp_path, opendata):
        ecds = FakeEcds(delay=10**9)
        source = build(tmp_path, opendata, "2026-09-25 12:00", ecds=ecds, horizon=1)
        source.fetch(pd.Timestamp("2026-09-20", tz="UTC"), pd.Timestamp("2026-09-22", tz="UTC"))  # live, September
        source._now = lambda: utc(self.NOW)
        df = source.fetch(pd.Timestamp("2026-09-20", tz="UTC"), pd.Timestamp("2026-09-22", tz="UTC"))
        assert ecds.requests and df.notna().all().all() and "settled_until" in df.attrs

    def test_a_queued_job_is_collected_by_the_next_fetch_not_resubmitted(self, tmp_path, opendata):
        ecds = FakeEcds(delay=10**9)
        source = build(tmp_path, opendata, "2026-09-25 12:00", ecds=ecds, horizon=1)
        source.fetch(pd.Timestamp("2026-09-20", tz="UTC"), pd.Timestamp("2026-09-22", tz="UTC"))
        source._now = lambda: utc(self.NOW)
        source.fetch(pd.Timestamp("2026-09-20", tz="UTC"), pd.Timestamp("2026-09-22", tz="UTC"))
        ecds.delay = 0
        again = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1)
        df = again.fetch(pd.Timestamp("2026-09-20", tz="UTC"), pd.Timestamp("2026-09-22", tz="UTC"))
        assert len(ecds.requests) == 1 and "settled_until" not in df.attrs
        stored = ec.RunStore(str(tmp_path / "store")).read(
            "tigge", ec.point_key(52.23, 21.01, 1), pd.Timestamp("2026-09-20", tz="UTC"), 60, ["2t"]
        )
        assert stored is not None

    @pytest.mark.parametrize(
        "error,days,settled", [("connection reset", 1, False), ("damaged tape: J4422900", 7, True)]
    )
    def test_failed_job(self, tmp_path, opendata, caplog, monkeypatch, error, days, settled):
        ecds = FakeEcds(fail={"2025-01": error})
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        monkeypatch.setattr(source.logger, "propagate", True)
        start, end = pd.Timestamp("2025-01-30 23:00", tz="UTC"), pd.Timestamp("2025-02-01 23:00", tz="UTC")
        with caplog.at_level(logging.WARNING, logger="epftoolbox2.data.sources.ecmwf"):
            df = source.fetch(start, end)
        assert error in caplog.text
        assert df.loc[:"2025-01-31 22:00"].isna().all().all() and df.loc["2025-01-31 23:00":].notna().all().all()
        # failed for now: fetched again next time; lost: settled as NaN
        assert ("settled_until" in df.attrs) is not settled
        if not settled:
            assert pd.Timestamp(df.attrs["settled_until"]) == start
        failed = [e for e in ec.RunStore(str(tmp_path / "store")).jobs().values() if e["state"] == "failed"]
        assert pd.Timestamp(failed[0]["retry_after"]) == utc(self.NOW) + pd.Timedelta(days=days)
        source.fetch(start, end)
        assert len(ecds.requests) == 2  # January not requested again before retry_after

    def test_failure_of_a_smaller_request_does_not_block_a_larger_one(self, tmp_path, opendata):
        start, end = pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC")
        small = build(tmp_path, opendata, self.NOW, ecds=FakeEcds(fail="connection reset"), horizon=1, backend="tigge")
        small.fetch(start, end)
        larger = build(tmp_path, opendata, self.NOW, horizon=7, backend="tigge")
        df = larger.fetch(start, end)
        assert df.notna().all().all() and "settled_until" not in df.attrs

    def test_partly_published_open_data_run_is_read_again(self, tmp_path, opendata):
        source = build(tmp_path, opendata, "2026-10-09 07:45", horizon=3, backend="opendata")
        start, end = pd.Timestamp("2026-10-08 22:00", tz="UTC"), pd.Timestamp("2026-10-09 22:00", tz="UTC")
        early = source.fetch(start, end)
        assert early["temperature_2m_d+1"].notna().any() and early["temperature_2m_d+3"].isna().all()
        assert pd.Timestamp(early.attrs["settled_until"]) == start
        source._now = lambda: utc("2026-10-12")
        late = source.fetch(start, end)
        assert late.notna().all().all() and "settled_until" not in late.attrs

    def test_auto_keeps_a_run_missing_from_open_data_unsettled(self, tmp_path, opendata):
        missing = {pd.Timestamp("2026-10-01", tz="UTC")}
        source = build(tmp_path, opendata, self.NOW, od_missing=missing, horizon=1)
        start = pd.Timestamp("2026-09-30 22:00", tz="UTC")  # local 1 October
        df = source.fetch(start, pd.Timestamp("2026-10-03 22:00", tz="UTC"))
        assert df.loc[:"2026-10-01 21:00"].isna().all().all()
        assert pd.Timestamp(df.attrs["settled_until"]) == start  # TIGGE will have it once October is released

    def test_run_absent_from_a_download_is_asked_for_again_while_young(self, tmp_path, opendata):
        ecds = FakeEcds(absent={"2025-01-10"})
        start, end = pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC")
        source = build(tmp_path, opendata, "2025-01-14 12:00", ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(start, end)
        assert df.iloc[:24].isna().all().all() and pd.Timestamp(df.attrs["settled_until"]) == start
        source._now = lambda: utc("2025-03-01")
        df = source.fetch(start, end)
        assert len(ecds.requests) == 2 and "settled_until" not in df.attrs  # now known to be absent for good

    # -- a long download that breaks halfway ------------------------------------------------------------------

    def test_interrupted_wait_resumes_without_requesting_again(self, tmp_path, opendata):
        ecds = FakeEcds(delay=5)
        start, end = pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-02-02 23:00", tz="UTC")
        first = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")

        def killed(seconds):
            raise KeyboardInterrupt

        first._sleep = killed
        with pytest.raises(KeyboardInterrupt):
            first.fetch(start, end)
        assert len(ecds.requests) == 2  # January and February, recorded in jobs.json
        second = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = second.fetch(start, end)
        assert len(ecds.requests) == 2 and df.notna().all().all()

    def test_stored_runs_survive_a_crash(self, tmp_path, opendata):
        start, end = pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-12 23:00", tz="UTC")
        build(tmp_path, opendata, self.NOW, horizon=1, backend="tigge").fetch(start, end)
        broken = FakeEcds(fail="should not be asked")
        df = build(tmp_path, opendata, self.NOW, ecds=broken, horizon=1, backend="tigge").fetch(start, end)
        assert broken.requests == [] and df.notna().all().all()

    def test_a_job_ecds_forgot_is_requested_again(self, tmp_path, opendata):
        ecds = FakeEcds(gone={"job0"})
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC"))
        assert len(ecds.requests) == 2 and df.notna().all().all()

    def test_expired_results_are_requested_again(self, tmp_path, opendata):
        ecds = FakeEcds(expired={"job0"})
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC"))
        assert len(ecds.requests) == 2 and df.notna().all().all()

    def test_polling_survives_short_network_errors(self, tmp_path, opendata):
        ecds = FakeEcds(delay=1, poll_errors=3)
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC"))
        assert df.notna().all().all()

    def test_polling_gives_up_on_a_lasting_outage_and_resumes_later(self, tmp_path, opendata):
        ecds = FakeEcds(poll_errors=ecmwf_module.MAX_POLL_ERRORS + 1)
        start, end = pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-11 23:00", tz="UTC")
        with pytest.raises(requests.ConnectionError):
            build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge").fetch(start, end)
        df = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge").fetch(start, end)
        assert len(ecds.requests) == 1 and df.notna().all().all()

    def test_a_long_backfill_keeps_a_limited_number_of_requests_queued(self, tmp_path, opendata):
        ecds = FakeEcds(delay=1)
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2023-12-31 23:00", tz="UTC"), pd.Timestamp("2025-03-01", tz="UTC"))
        assert len(ecds.requests) == 15  # one per month
        assert max(ecds.queued_at_submit) < ecmwf_module.MAX_QUEUED_JOBS
        missing = df.index[df.isna().any(axis=1)].tz_convert(TZ)
        assert list(missing) == [pd.Timestamp("2024-03-30 02:00", tz=TZ)]  # d+1 would be the skipped hour

    def test_unreleased_runs_are_unsettled_under_tigge(self, tmp_path, opendata):
        source = build(tmp_path, opendata, self.NOW, horizon=1, backend="tigge")
        df = source.fetch(pd.Timestamp("2026-10-07 22:00", tz="UTC"), pd.Timestamp("2026-10-10 22:00", tz="UTC"))
        # runs of 8 and 9 October are released (48 h), the 10th isn't: its rows are NaN, so dropped from the end
        assert df.index[-1] < pd.Timestamp("2026-10-09 22:00", tz="UTC")
        assert "settled_until" not in df.attrs or pd.Timestamp(df.attrs["settled_until"]) >= df.index[-1]

    def test_before_the_archives_start_nothing_is_requested(self, tmp_path, opendata):
        ecds = FakeEcds()
        source = build(tmp_path, opendata, self.NOW, ecds=ecds, horizon=20, backend="tigge")
        df = source.fetch(pd.Timestamp("2005-01-01", tz="UTC"), pd.Timestamp("2005-01-03", tz="UTC"))
        assert df.empty and ecds.requests == []

    def test_skipped_spring_hour_is_not_reported_missing(self, tmp_path, opendata):
        source = build(tmp_path, opendata, self.NOW, horizon=2, backend="tigge", strict=True)
        df = source.fetch(pd.Timestamp("2025-03-27", tz="UTC"), pd.Timestamp("2025-04-02", tz="UTC"))
        assert df.isna().sum().sum() == 2  # 02:00 on 29 March (d+2) and 30 March (d+1) point at 31 March 02:00

    def test_strict_raises_on_missing_settled_values(self, tmp_path, opendata):
        source = build(
            tmp_path, opendata, self.NOW, horizon=1, backend="tigge", strict=True,
            columns=["temperature_2m", "precipitation"],
        )  # fmt: skip
        init = pd.Timestamp("2025-01-10", tz="UTC")
        source._decode_file = lambda path, cells: {init: medium_range_table(init, missing=("2t",))}
        with pytest.raises(ValueError, match="missing values"):
            source.fetch(pd.Timestamp("2025-01-09 23:00", tz="UTC"), pd.Timestamp("2025-01-10 23:00", tz="UTC"))


# ---------------------------------------------------------------------------
# GRIB decoding (needs a working eccodes)
# ---------------------------------------------------------------------------


def _eccodes():
    try:
        return ec.import_eccodes()
    except ImportError:
        pytest.skip("eccodes with its library is not available here")


def grib_message(eccodes, param_id, values, date=20250115, time=0, step="6", lat=(52.5, 52.0), lon=(20.75, 21.25)):
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        nlat = int(round((lat[0] - lat[1]) / 0.25)) + 1
        nlon = int(round((lon[1] - lon[0]) / 0.25)) + 1
        for key, value in (
            ("Ni", nlon), ("Nj", nlat),
            ("latitudeOfFirstGridPointInDegrees", lat[0]), ("latitudeOfLastGridPointInDegrees", lat[1]),
            ("longitudeOfFirstGridPointInDegrees", lon[0]), ("longitudeOfLastGridPointInDegrees", lon[1]),
            ("iDirectionIncrementInDegrees", 0.25), ("jDirectionIncrementInDegrees", 0.25),
            ("paramId", param_id), ("dataDate", date), ("dataTime", time),
        ):  # fmt: skip
            eccodes.codes_set(handle, key, value)
        if "-" in step:
            eccodes.codes_set(handle, "stepType", "accum")
        eccodes.codes_set(handle, "stepRange", step)
        eccodes.codes_set_values(handle, np.asarray(values, dtype=float).ravel())
        return eccodes.codes_get_message(handle)
    finally:
        eccodes.codes_release(handle)


class TestDecode:
    def test_neighbourhood_mean_and_units(self):
        eccodes = _eccodes()
        grid = np.arange(9, dtype=float).reshape(3, 3)
        kelvin = grib_message(eccodes, 167, 273.15 + grid)
        tp_m = grib_message(eccodes, 228, grid / 1000.0, step="0-6")
        tp_kg = grib_message(eccodes, 228228, grid, step="0-6")
        tcc_frac = grib_message(eccodes, 164, grid / 100.0)
        tables = ec.decode_messages([kelvin, tp_m, tp_kg, tcc_frac], 52.23, 21.01, cells=1)
        ((init, table),) = tables.items()
        assert init == pd.Timestamp("2025-01-15", tz="UTC")
        by = table.groupby("param")
        assert by.get_group("2t")["value"].iloc[0] == pytest.approx(grid.mean())
        assert sorted(by.get_group("tp")["value"]) == pytest.approx([grid.mean()] * 2)
        assert tuple(by.get_group("tp")[["start", "end"]].iloc[0]) == (0, 6)
        assert by.get_group("tcc")["value"].iloc[0] == pytest.approx(grid.mean())

    def test_nearest_point_only(self):
        eccodes = _eccodes()
        grid = np.arange(9, dtype=float).reshape(3, 3)
        (table,) = ec.decode_messages([grib_message(eccodes, 167, 273.15 + grid)], 52.23, 21.01, 0).values()
        assert table["value"].iloc[0] == pytest.approx(grid[1, 1])  # 52.25 N, 21.0 E


# ---------------------------------------------------------------------------
# Real archives
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_live_open_data_and_s2s(tmp_path):
    if not os.environ.get("ECMWF_DATASTORES_KEY"):
        pytest.skip("ECMWF_DATASTORES_KEY not set")
    source = EcmwfForecastSource(
        52.23, 21.01, timezone=TZ, horizon=15, columns=["temperature_2m"], store_dir=str(tmp_path), backend="opendata"
    )
    day = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    df = source.fetch(day, day + pd.Timedelta(hours=6))
    assert df["temperature_2m_d+1"].between(-40, 45).all()
    assert df["temperature_2m_d+15"].between(-40, 45).all()
