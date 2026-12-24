"""FuelSource inside the package's refreshes: its requests through the sources' one HTTP helper (retries, waits, a refresh's
deadline, timeout and retries), its clock reads, what it leaves unsettled for the cache, and its columns in a snapshot archive.

Nothing here opens a socket (`no_network`) or sleeps for real: every wait is on a `FakeClock`."""

import json
import logging

import numpy as np
import pandas as pd
import pytest
import requests

from epftoolbox2.clock import SYSTEM, FakeClock, use_clock
from epftoolbox2.data.archive import SnapshotArchive
from epftoolbox2.data.refresh import SourceTimeout
from epftoolbox2.data.sources import ArchiveSource, _fuel, _http
from epftoolbox2.data.sources._fuel import eurostat, imf, mibgas, the, yahoo
from epftoolbox2.data.sources._fuel._http import FuelSourceError, Http
from epftoolbox2.data.sources._fuel.spec import FuelSeries, Provider, Release
from epftoolbox2.data.sources.fuel import FuelSource
from epftoolbox2.information_set import InformationSet
from epftoolbox2.pipelines import DataPipeline

pytestmark = pytest.mark.usefixtures("no_network")

BRUSSELS = "Europe/Brussels"
WARSAW = "Europe/Warsaw"
DAY = pd.Timedelta(days=1)
LOG = logging.getLogger("test_fuel_refresh")


class Reply:
    def __init__(self, status=200, text="ok", headers=None):
        self.status_code = status
        self.reason = ""
        self.text = text
        self.content = text.encode()
        self.headers = dict(headers or {})

    def json(self):
        return json.loads(self.text)


class Session:
    """Answers each `get` with the next of `answers`, the last one again and again; an exception is raised."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


# -- requests -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("answer", [Reply(503), Reply(429), requests.ConnectionError("down"), requests.Timeout("slow")])
def test_an_unreachable_provider_is_asked_five_times_with_waits_on_the_clock(answer):
    session = Session(answer)
    with use_clock(FakeClock("2026-11-08")) as clock, pytest.raises(FuelSourceError, match="X failed after 5") as info:
        Http(session, LOG).get("https://x", "X")
    assert clock.sleeps == [2.0, 4.0, 8.0, 16.0]
    assert len(session.calls) == 5 and {call["timeout"] for call in session.calls} == {60}
    assert _http.is_unavailable(info.value)  # so on_failure="cache" serves what the cache holds


def test_a_refused_request_is_not_asked_again_and_is_no_outage():
    session = Session(Reply(403))
    with use_clock(FakeClock("2026-11-08")) as clock, pytest.raises(FuelSourceError, match="HTTP 403") as info:
        Http(session, LOG).get("https://x", "X")
    assert len(session.calls) == 1 and clock.sleeps == []
    assert not _http.is_unavailable(info.value)
    with pytest.raises(FuelSourceError, match="X failed: bad"):
        Http(Session(requests.exceptions.InvalidURL("bad")), LOG).get("https://x", "X")


def test_a_retry_after_is_waited_up_to_a_minute():
    session = Session(Reply(429, headers={"Retry-After": "7"}), Reply(429, headers={"Retry-After": "900"}), Reply())
    with use_clock(FakeClock("2026-11-08")) as clock:
        assert Http(session, LOG).get("https://x", "X").text == "ok"
    assert clock.sleeps == [7.0, 60.0]


def test_a_refresh_s_timeout_retries_and_deadline_replace_the_source_s_own():
    session = Session(Reply(503))
    with use_clock(FakeClock("2026-11-08")), _http.limits(timeout=5, retries=1), pytest.raises(FuelSourceError):
        Http(session, LOG).get("https://x", "X", timeout=120)
    assert [call["timeout"] for call in session.calls] == [5, 5]
    session = Session(Reply(503))
    with use_clock(FakeClock("2026-11-08")) as clock:
        with _http.limits(deadline=clock.now() + pd.Timedelta(seconds=5)), pytest.raises(SourceTimeout, match="X"):
            Http(session, LOG).get("https://x", "X")
    assert clock.sleeps == [2.0]  # the 4 s wait would end after the deadline
    assert session.calls[0]["timeout"] == 5.0


def test_yahoo_s_second_host_is_not_asked_once_no_time_is_left_and_an_outage_of_both_is_one():
    since, until = pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-04")
    session = Session(Reply(503))
    with use_clock(FakeClock("2026-11-08")) as clock:
        with _http.limits(deadline=clock.now() + pd.Timedelta(seconds=5)), pytest.raises(SourceTimeout):
            yahoo.PROVIDER.fetch(Http(session, LOG), yahoo.SERIES[:1], since, until)
    assert all("query1" in call["url"] for call in session.calls)
    session = Session(Reply(503))
    with use_clock(FakeClock("2026-11-08")), pytest.raises(FuelSourceError) as info:
        yahoo.PROVIDER.fetch(Http(session, LOG), yahoo.SERIES[:1], since, until)
    assert len(session.calls) == 10 and "query2" not in str(info.value)  # the first host's error is the one shown
    assert _http.is_unavailable(info.value)


def test_a_ca_bundle_is_what_the_certificate_is_verified_with():
    session = Session(Reply())
    Http(session, LOG).get("https://x", "X", ca_bundle="/certs/bundle.pem")
    Http(session, LOG).get("https://x", "X")
    assert session.calls[0]["verify"] == "/certs/bundle.pem"
    assert "verify" not in session.calls[1]  # requests' own default: certifi's bundle


# -- the clock ----------------------------------------------------------------------------------------------------


def test_the_providers_read_the_clock_but_never_ahead_of_the_machine():
    with use_clock(FakeClock("2026-01-31 23:30")):  # 00:30 on 1 February in Berlin and Madrid
        assert the._today_berlin() == mibgas._today_madrid() == pd.Timestamp("2026-02-01")
    machine = SYSTEM.now()
    with use_clock(FakeClock(machine + 400 * DAY)):
        for today, zone in ((the._today_berlin(), "Europe/Berlin"), (mibgas._today_madrid(), "Europe/Madrid")):
            assert today <= SYSTEM.now().tz_convert(zone).tz_localize(None).normalize()


@pytest.mark.parametrize(
    "provider, series, empty, days",
    [
        (imf.PROVIDER, imf.SERIES[:1], "<StructureSpecificData/>", 120),
        (eurostat.PROVIDER, eurostat.SERIES[:1], "reporter,indicators,TIME_PERIOD,OBS_VALUE\n", 200),
    ],
)
def test_an_empty_answer_is_judged_on_the_clock(provider, series, empty, days):
    since = pd.Timestamp("2020-01-01")
    for today, fails in ((since + (days - 1) * DAY, False), (since + (days + 1) * DAY, True)):
        with use_clock(FakeClock(today)):
            http = Http(Session(Reply(text=empty)), LOG)
            if fails:
                with pytest.raises(FuelSourceError, match="no "):
                    provider.fetch(http, series, since, since + DAY)
            else:
                assert provider.fetch(http, series, since, since + DAY)[series[0].id].empty


def test_yahoo_s_running_session_is_judged_on_the_clock_and_never_ahead_of_the_machine():
    def chart(start, end):
        meta = {
            "exchangeTimezoneName": "America/New_York",
            "currency": "USD",
            "dataGranularity": "1d",
            "currentTradingPeriod": {"regular": {"start": start, "end": end}},
        }
        result = {"meta": meta, "timestamp": [start], "indicators": {"quote": [{"close": [70.0]}]}}
        return {"chart": {"result": [result], "error": None}}

    start = int(pd.Timestamp("2026-10-20", tz="America/New_York").timestamp())
    end = start + 86_340
    for now, bars in ((end - 60, 0), (end, 1)):
        with use_clock(FakeClock(pd.Timestamp(now, unit="s"))):
            assert len(yahoo.parse_chart(chart(start, end), "BZ=F")) == bars
    machine = int(SYSTEM.now().timestamp())  # a session of the real world, still open: a clock ahead can't end it
    with use_clock(FakeClock(SYSTEM.now() + 10 * DAY)):
        assert yahoo.parse_chart(chart(machine - 3600, machine + 3600), "BZ=F").empty


# -- the cache ----------------------------------------------------------------------------------------------------


class FakeProvider(Provider):
    name = "fake"
    attribution = "Fake data"

    def __init__(self, data):
        self.data = data
        self.calls = 0
        self.error = None

    def fetch(self, http, series, since, until):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {s.id: self.data[s.id] for s in series}


def fake_series(vintage, **kwargs):
    release = Release("after_day", days_after=1, time="00:00", zone=BRUSSELS)
    base = dict(id="fake", provider="fake", key="k", unit="EUR", period="day", release=release, max_age=9)
    return FuelSeries(**{**base, "vintage": vintage, "description": "fake", **kwargs})


@pytest.fixture
def fake(monkeypatch):
    days = pd.date_range("2026-08-01", "2026-10-31")
    provider = FakeProvider({"fake": pd.Series(np.arange(len(days), dtype=float), index=days)})
    monkeypatch.setitem(_fuel.CATALOGUE, "fake", fake_series("snapshot"))
    monkeypatch.setitem(_fuel.PROVIDERS, "fake", provider)
    return provider


@pytest.mark.parametrize(
    "vintage, revised, window", [("snapshot", 0, 7), ("latest_revision", 21, 21), ("latest_revision", 3, 7)]
)
def test_recent_rows_stay_unsettled_on_the_clock_for_late_and_for_revised_values(
    fake, monkeypatch, vintage, revised, window
):
    monkeypatch.setitem(_fuel.CATALOGUE, "fake", fake_series(vintage, revision_days=revised))
    source = FuelSource("fake", timezone=WARSAW, freq="1D")
    start, end = pd.Timestamp("2026-09-01", tz="UTC"), pd.Timestamp("2026-10-22", tz="UTC")
    with use_clock(FakeClock("2026-10-20 23:30")):  # already 21 October in Warsaw
        frame = source.fetch(start, end)
    boundary = pd.Timestamp(frame.attrs["settled_until"]).tz_convert(WARSAW)
    assert boundary == pd.Timestamp("2026-10-21", tz=WARSAW) - pd.DateOffset(days=window)
    # A clock ahead of the machine's settles nothing the machine's doesn't.
    machine = SYSTEM.now().tz_convert(WARSAW).normalize()
    start = machine.tz_convert("UTC") - 30 * DAY
    with use_clock(FakeClock(SYSTEM.now() + 100 * DAY)):
        frame = source.fetch(start, machine.tz_convert("UTC"))
    assert pd.Timestamp(frame.attrs["settled_until"]) <= machine - pd.DateOffset(days=window - 1)


def test_an_observation_that_came_late_reaches_a_cached_frame(fake, tmp_path, monkeypatch):
    """A mirror four days behind: the rows read then hold the older value, and once it has caught up a cached run gives what a
    fresh one does."""
    monkeypatch.chdir(tmp_path)
    everything = fake.data["fake"]
    pipeline = DataPipeline(sources=[FuelSource("fake")], timezone=WARSAW)
    fake.data["fake"] = everything[:"2026-10-16"]
    with use_clock(FakeClock("2026-10-21 08:00")):
        before = pipeline.run("2026-09-01", "2026-10-21", cache=True)
    fake.data["fake"] = everything
    with use_clock(FakeClock("2026-10-21 18:00")):
        cached = pipeline.run("2026-09-01", "2026-10-21", cache=True)
        fresh = pipeline.run("2026-09-01", "2026-10-21")
    assert before["fuel_fake"].iloc[-1] == everything["2026-10-16"]
    pd.testing.assert_frame_equal(cached, fresh, check_freq=False)


def test_a_failed_provider_gives_its_cached_settled_rows_alone(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline = DataPipeline(sources=[FuelSource("fake", age=False)], timezone=WARSAW)
    with use_clock(FakeClock("2026-10-21 08:00")):
        whole = pipeline.run("2026-10-01", "2026-10-21", cache=True)
        fake.error = _http.unavailable(FuelSourceError("down"))
        served = pipeline.run("2026-10-01", "2026-10-21", cache=True, on_failure="cache")
        assert pipeline.last_refresh.sources[0].status == "failed"
        fake.error = FuelSourceError("the page layout changed")  # no outage: an error to see
        with pytest.raises(FuelSourceError, match="layout"):
            pipeline.run("2026-10-01", "2026-10-21", cache=True, on_failure="cache")
    settled = pd.Timestamp("2026-10-14", tz=WARSAW)
    kept = served["fuel_fake"].dropna()
    pd.testing.assert_series_equal(kept, whole.loc[whole.index < settled, "fuel_fake"], check_freq=False)


# -- the archive --------------------------------------------------------------------------------------------------


def test_an_archived_fuel_column_is_what_was_fetched_by_the_issue_time_on_the_day(fake, tmp_path):
    """Recorded at 08:00 every day over the autumn switch by a pipeline without a zone of its own: whole Warsaw days, and
    `ArchiveSource(days_before=0)` gives day D the value of D's own recording, under a rule known at `known_at` on D."""
    everything = fake.data["fake"].copy()
    pipeline = DataPipeline(sources=[FuelSource("fake", timezone=WARSAW, age=False)])
    archive = SnapshotArchive(tmp_path / "archive")
    days = pd.date_range("2026-10-23", "2026-10-27")
    late = pd.Timestamp("2026-10-24")  # its observation arrives a day late
    for day in days:
        fake.data["fake"] = everything[: day - DAY].drop(late if day == late + DAY else [])
        with use_clock(FakeClock(pd.Timestamp(f"{day.date()} 08:00").tz_localize(WARSAW))):
            assert archive.record(pipeline).exit_code == 0
    spans = archive.catalog()[["start", "end"]]
    assert all(pd.DatetimeIndex(spans[side]).tz_convert(WARSAW).hour.isin([0]).all() for side in spans)

    source = ArchiveSource(
        str(tmp_path / "archive"), "FuelSource", known_at="11:45", days_before=0, timezone=WARSAW, prefix="seen"
    )
    start, end = (pd.Timestamp(text, tz=WARSAW).tz_convert("UTC") for text in ("2026-10-23", "2026-10-28"))
    seen = source.fetch(start, end)["seen_fuel_fake"].tz_convert(WARSAW)
    by_day = seen.groupby(seen.index.tz_localize(None).normalize())
    assert (by_day.nunique() == 1).all() and list(by_day.size()) == [24, 24, 25, 24, 24]
    expected = [everything[day - DAY] for day in days]
    expected[2] = everything[late - DAY]  # 25 October had not seen the 24th's
    assert list(by_day.first()) == expected
    rule = InformationSet("11:45", WARSAW).with_source_rules([source]).resolve("seen_fuel_fake").rule
    assert (rule.time, rule.days_before, rule.timezone) == ("11:45", 0, WARSAW)
