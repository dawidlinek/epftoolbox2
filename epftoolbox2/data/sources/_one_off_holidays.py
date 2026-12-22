"""When the one-off holidays of the `holidays` package became known.

A regular holiday (Easter Monday, 1 May) is a rule of the calendar, known years ahead. A one-off day (a state funeral, a
centenary, a bridge day a decree turns into a day off) is a decision taken weeks or months before it, so a forecast issued
before the decision cannot know `is_holiday` for it. `CalendarSource` marks it from the `holidays` package regardless, so the
information set needs its announcement date (`information_set.source_rules` builds the rule from `announcements`).

`ANNOUNCED` lists the one-off dates (from 2015, the span of the library's data) of the countries of `CalendarSource`, found in
the package's `special_*_holidays` tables (version in `PACKAGE_VERSION`), each with the date it became public and the source
read. The date is the first one the source shows: the act's publication in the official gazette, or the official
announcement where that came first and is documented. Where the day itself could not be established, it is the latest one the
source allows (a bound, so the holiday counts as known later than it was, never earlier): Germany 2017-10-31 and Bulgaria
2015. A date of `None` is for a day no bound can be defended for: it counts as known only on the day itself (the
conservative fallback). The rule treats a holiday as known from the END of its announcement date (a
forecast issued on that day may not have had it).

Rows marked "weaker source" could not be confirmed as well as the others (a newspaper, a compilation, a copy of the document, a
summary). Each of those days was announced 40 days or more before it, so only a forecast that far ahead depends on the exact
date.

A one-off date that is a regular holiday of the calendar anyway (31 October in Saxony) is known in advance like any other
regular day: `announcements` leaves it out. A date the package lists that is not here (a newer release of `holidays`) gets the
`None` fallback and a warning once.
"""

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import holidays as holidays_lib

from epftoolbox2.logging import get_logger

logger = get_logger(__name__)

# The holidays release the table was checked against.
PACKAGE_VERSION = "0.87"
# First year of the one-off dates the table covers (the library's data starts around then).
FIRST_YEAR = 2015

# (country, region or None, "YYYY-MM-DD") -> (announced "YYYY-MM-DD" or None, source). `region` is the subdivision whose
# calendar holds the day (None: nationwide).
ANNOUNCED: Dict[Tuple[str, Optional[str], str], Tuple[Optional[str], str]] = {
    # Poland: act of 7 Nov 2018, Dz.U. 2018 poz. 2117, published the same day (the Sejm had passed it on 23-24 Oct; the
    # later date is kept).
    ("PL", None, "2018-11-12"): ("2018-11-07", "https://eli.gov.pl/eli/DU/2018/2117/ogl"),
    # Germany, Reformationstag 2017: each state where the day is no yearly holiday legislated on its own (Hamburg by an
    # ordinance of 2013-04-30, NRW by a law of 2015-06-25, Bavaria of 2016-04-12). A bound: the German Wikipedia article as of
    # 2016-12-30 says all of them had passed a law or an ordinance by then, and cites each. In Brandenburg,
    # Mecklenburg-Vorpommern, Saxony, Saxony-Anhalt and Thuringia it is a holiday every year, so `announcements` leaves it out.
    ("DE", None, "2017-10-31"): (
        "2016-12-30",
        "https://de.wikipedia.org/w/index.php?title=Reformationstag&oldid=161117990",
    ),
    # Berlin: 8 May 2020 by the law of 30 Jan 2019 (GVBl. 6 Feb 2019); 8 May 2025 and 17 Jun 2028 by the law of 10 Jul 2024
    # (GVBl. 20 Jul 2024).
    ("DE", "BE", "2020-05-08"): (
        "2019-02-06",
        "https://umwelt-online.de/recht/arbeitss/arbeitsrecht/laender/bln/z19_0022.htm",
    ),
    ("DE", "BE", "2025-05-08"): (
        "2024-07-20",
        "https://umwelt-online.de/recht/arbeitss/arbeitsrecht/laender/bln/z24_0460.htm",
    ),
    ("DE", "BE", "2028-06-17"): (
        "2024-07-20",
        "https://umwelt-online.de/recht/arbeitss/arbeitsrecht/laender/bln/z24_0460.htm",
    ),
    # Barcelona's local holiday: when it was published could not be established, so it counts as known on the day itself.
    ("ES", "Barcelona", "2016-02-12"): (None, "no source read"),
    # Spain, regional calendars: Galicia's 2015 day appears in the national compilation (BOE 24 Oct 2014; the Galician
    # decree itself was not found, so this is the latest of what is known: weaker source); the Basque 2016 (a copy of the
    # calendar, weaker source) and 2022 calendars by decree.
    ("ES", "GA", "2015-03-20"): ("2014-10-24", "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2014-10823"),
    ("ES", "PV", "2016-10-07"): (
        "2015-07-08",
        "https://studylib.es/doc/6085729/calendario-laboral-2016--comunidad-aut%C3%B3noma-de",
    ),
    ("ES", "PV", "2022-09-06"): (
        "2021-05-20",
        "https://www.euskadi.eus/y22-bopv/es/bopv2/datos/2021/05/2102878a.shtml",
    ),
    # Slovakia: Act 281/2018 Z. z. (passed 12 Sep 2018), promulgated 11 Oct 2018.
    ("SK", None, "2018-10-30"): (
        "2018-10-11",
        "https://static.slov-lex.sk/static/SK/ZZ/2018/281/vyhlasene_znenie.html",
    ),
    # Hungary: the days off that swap with a working Saturday are set once a year by a ministerial decree on the year's work
    # schedule ("a ... évi munkaszüneti napok körüli munkarendről"), dated by its publication in Magyar Közlöny.
    # 2015: 28/2014. (IX. 24.) NGM rendelet.
    ("HU", None, "2015-01-02"): ("2014-09-24", "https://njt.jog.gov.hu/eli/R/2014/NGM/28"),
    ("HU", None, "2015-08-21"): ("2014-09-24", "https://njt.jog.gov.hu/eli/R/2014/NGM/28"),
    ("HU", None, "2015-12-24"): ("2014-09-24", "https://njt.jog.gov.hu/eli/R/2014/NGM/28"),
    # 2016: 18/2015. (VI. 29.) NGM rendelet.
    ("HU", None, "2016-03-14"): ("2015-06-29", "https://njt.jog.gov.hu/eli/R/2015/NGM/18"),
    ("HU", None, "2016-10-31"): ("2015-06-29", "https://njt.jog.gov.hu/eli/R/2015/NGM/18"),
    # 2018: 9/2017. (V. 19.) NGM rendelet.
    ("HU", None, "2018-03-16"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    ("HU", None, "2018-04-30"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    ("HU", None, "2018-10-22"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    ("HU", None, "2018-11-02"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    ("HU", None, "2018-12-24"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    ("HU", None, "2018-12-31"): ("2017-05-19", "https://njt.jog.gov.hu/jogszabaly/2017-9-20-2X"),
    # 2019: 6/2018. (VIII. 23.) PM rendelet.
    ("HU", None, "2019-08-19"): ("2018-08-23", "https://njt.jog.gov.hu/jogszabaly/2018-6-20-53"),
    ("HU", None, "2019-12-24"): ("2018-08-23", "https://njt.jog.gov.hu/jogszabaly/2018-6-20-53"),
    ("HU", None, "2019-12-27"): ("2018-08-23", "https://njt.jog.gov.hu/jogszabaly/2018-6-20-53"),
    # 2020: 7/2019. (VI. 25.) PM rendelet.
    ("HU", None, "2020-08-21"): ("2019-06-25", "https://njt.jog.gov.hu/eli/R/2019/PM/7"),
    ("HU", None, "2020-12-24"): ("2019-06-25", "https://njt.jog.gov.hu/eli/R/2019/PM/7"),
    # 2021: 14/2020. (V. 13.) ITM rendelet (Magyar Közlöny 2020/107).
    ("HU", None, "2021-12-24"): ("2020-05-13", "https://eduline.hu/kozoktatas/20200514_2021es_szombati_munkanapok"),
    # 2022: 23/2021. (VI. 1.) ITM rendelet.
    ("HU", None, "2022-03-14"): ("2021-06-01", "https://njt.jog.gov.hu/jogszabaly/2021-23-20-7Q"),
    ("HU", None, "2022-10-31"): ("2021-06-01", "https://njt.jog.gov.hu/jogszabaly/2021-23-20-7Q"),
    # 2024: 15/2023. (VII. 13.) GFM rendelet.
    ("HU", None, "2024-08-19"): ("2023-07-13", "https://njt.jog.gov.hu/eli/R/2023/GFM/15"),
    ("HU", None, "2024-12-24"): ("2023-07-13", "https://njt.jog.gov.hu/eli/R/2023/GFM/15"),
    ("HU", None, "2024-12-27"): ("2023-07-13", "https://njt.jog.gov.hu/eli/R/2023/GFM/15"),
    # 2025: 11/2024. (IV. 8.) NGM rendelet.
    ("HU", None, "2025-05-02"): ("2024-04-08", "https://njt.jog.gov.hu/eli/R/2024/NGM/11"),
    ("HU", None, "2025-10-24"): ("2024-04-08", "https://njt.jog.gov.hu/eli/R/2024/NGM/11"),
    ("HU", None, "2025-12-24"): ("2024-04-08", "https://njt.jog.gov.hu/eli/R/2024/NGM/11"),
    # 2026: 10/2025. (IV. 30.) NGM rendelet. 24 Dec 2026 was later made a statutory holiday (law promulgated 2026-11-13, and
    # struck from the decree); it was a day off since the decree, so the decree's date stands (weaker source: the part of the
    # decree on 24 Dec was read through a search summary, not the page).
    ("HU", None, "2026-01-02"): ("2025-04-30", "https://njt.jog.gov.hu/eli/R/2025/NGM/10"),
    ("HU", None, "2026-08-21"): ("2025-04-30", "https://njt.jog.gov.hu/eli/R/2025/NGM/10"),
    ("HU", None, "2026-12-24"): ("2025-04-30", "https://njt.jog.gov.hu/eli/R/2025/NGM/10"),
    # Bulgaria: swaps of working days by Council of Ministers decision. 2015: Decision 748 of 5 Nov 2014, State Gazette issue
    # 94 of 2014; the source doesn't give the issue's day, so the last day of 2014 is the bound. 2016: Decision 935 of 30 Nov
    # 2015, State Gazette 94 of 4 Dec 2015. 2025-12-31 and 2026-01-02: Decision 808 of 19 Nov 2025, State Gazette 21 Nov 2025
    # (weaker source).
    ("BG", None, "2015-01-02"): (
        "2014-12-31",
        "https://trudipravo.bg/izbrani-statii/otnosno-razmestvaneto-na-pochivnite-dni-prez-2015-godina-i-zaplashtaneto-na-truda-polozhen-po-vreme-na-praznitsite/",
    ),
    ("BG", None, "2015-03-02"): (
        "2014-12-31",
        "https://trudipravo.bg/izbrani-statii/otnosno-razmestvaneto-na-pochivnite-dni-prez-2015-godina-i-zaplashtaneto-na-truda-polozhen-po-vreme-na-praznitsite/",
    ),
    ("BG", None, "2015-09-21"): (
        "2014-12-31",
        "https://trudipravo.bg/izbrani-statii/otnosno-razmestvaneto-na-pochivnite-dni-prez-2015-godina-i-zaplashtaneto-na-truda-polozhen-po-vreme-na-praznitsite/",
    ),
    ("BG", None, "2015-12-31"): (
        "2014-12-31",
        "https://trudipravo.bg/izbrani-statii/otnosno-razmestvaneto-na-pochivnite-dni-prez-2015-godina-i-zaplashtaneto-na-truda-polozhen-po-vreme-na-praznitsite/",
    ),
    ("BG", None, "2016-03-04"): (
        "2015-12-04",
        "https://trudipravo.bg/izbrani-statii/reshenie-935-na-ms-ot-30-11-2015-g-za-razmestvane-na-pochivni-dni-prez-2016-g/",
    ),
    ("BG", None, "2016-05-23"): (
        "2015-12-04",
        "https://trudipravo.bg/izbrani-statii/reshenie-935-na-ms-ot-30-11-2015-g-za-razmestvane-na-pochivni-dni-prez-2016-g/",
    ),
    ("BG", None, "2016-09-05"): (
        "2015-12-04",
        "https://trudipravo.bg/izbrani-statii/reshenie-935-na-ms-ot-30-11-2015-g-za-razmestvane-na-pochivni-dni-prez-2016-g/",
    ),
    ("BG", None, "2016-09-23"): (
        "2015-12-04",
        "https://trudipravo.bg/izbrani-statii/reshenie-935-na-ms-ot-30-11-2015-g-za-razmestvane-na-pochivni-dni-prez-2016-g/",
    ),
    ("BG", None, "2025-12-31"): ("2025-11-21", "https://dv.parliament.bg/DVWeb/showMaterialDV.jsp?idMat=239075"),
    ("BG", None, "2026-01-02"): ("2025-11-21", "https://dv.parliament.bg/DVWeb/showMaterialDV.jsp?idMat=239075"),
    # United Kingdom: officially announced (the Royal Proclamation under the Banking and Financial Dealings Act 1971 follows;
    # its Gazette dates could not be read).
    ("GB", None, "2022-06-03"): (
        "2020-11-12",
        "https://www.gov.uk/government/news/extra-bank-holiday-to-mark-the-queens-platinum-jubilee-in-2022",
    ),
    ("GB", None, "2022-09-19"): (
        "2022-09-10",
        "https://www.gov.uk/government/news/bank-holiday-announced-for-her-majesty-queen-elizabeth-iis-state-funeral-on-monday-19-september",
    ),
    ("GB", None, "2023-05-08"): (
        "2022-11-06",
        "https://www.gov.uk/government/news/bank-holiday-proclaimed-in-honour-of-the-coronation-of-his-majesty-king-charles-iii",
    ),
    # Scotland only: confirmed by the Scottish Government on 5 Feb 2026 (proposed on 5 Jan; the Royal Proclamation is of 3 Feb,
    # and when that was first public could not be established, so the later date is kept).
    ("GB", "SCT", "2026-06-15"): ("2026-02-05", "https://www.gov.scot/news/world-cup-bank-holiday-confirmed/"),
    # Ireland: announced by the government on 19 Jan 2022 (a newspaper, weaker source), S.I. 50/2022 signed 7 Feb 2022.
    ("IE", None, "2022-03-18"): (
        "2022-01-19",
        "https://www.irishpost.com/news/government-e1000-recognition-payment-bank-holiday-228302",
    ),
}

_warned: set = set()


def package_one_offs(calendar: holidays_lib.HolidayBase) -> List[date]:
    """The dates of `calendar` (a `holidays` object of the configuration) that come from the package's `special_*_holidays`
    tables, from `FIRST_YEAR`: its one-off days. A table of a subdivision the calendar is not for adds no date, because the
    date is looked up in the calendar itself."""
    out = set()
    for name, table in vars(calendar).items():
        if not (name.startswith("special_") and name.endswith("_holidays") and isinstance(table, dict)):
            continue
        for year, entries in table.items():
            if year < FIRST_YEAR:
                continue
            if entries and isinstance(entries[0], int):  # one entry, not a tuple of them
                entries = (entries,)
            for entry in entries:
                if len(entry) >= 2:
                    out.add(date(year, entry[0], entry[1]))
    return sorted(day for day in out if day in calendar)


def _regular_calendar(calendar: holidays_lib.HolidayBase) -> holidays_lib.HolidayBase:
    """`calendar` without the package's `special_*_holidays` tables: its regular days alone, filled in as a date is looked up."""
    regular = calendar.copy()
    regular.clear()
    regular.years = set()
    regular.has_special_holidays = False
    return regular


def announcements(country: str, region: Optional[str], build_calendar: Any) -> Dict[str, Optional[str]]:
    """`{date: announcement date or None}` of the one-off holidays of a calendar configuration. `build_calendar(years)` makes
    its `holidays` object. A day the package lists and the table lacks is None (the fallback) and warns once. A day the calendar
    has under the same name without the one-off tables (31 October 2017 in Saxony) is a regular holiday, so it is left out."""
    probe = build_calendar([FIRST_YEAR])
    years = sorted(
        {
            year
            for name, table in vars(probe).items()
            if name.startswith("special_") and isinstance(table, dict)
            for year in table
            if year >= FIRST_YEAR
        }
    )
    if not years:
        return {}
    out: Dict[str, Optional[str]] = {}
    calendar = build_calendar(years)
    regular = _regular_calendar(calendar)
    for day in package_one_offs(calendar):
        if day in regular and regular.get_list(day) == calendar.get_list(day):
            continue
        iso = day.isoformat()
        known = ANNOUNCED.get((country, region, iso))
        if known is None:
            known = ANNOUNCED.get((country, None, iso))
        if known is None:
            key = (country, region, iso)
            if key not in _warned:
                _warned.add(key)
                logger.warning(
                    f"CalendarSource: the holidays package ({holidays_lib.__version__}) lists a one-off holiday on {iso} for "
                    f"{country}{'/' + region if region else ''} with no announcement date in epftoolbox2 (table checked against "
                    f"holidays {PACKAGE_VERSION}); the information set treats it as known only on the day itself"
                )
        out[iso] = known[0] if known else None
    return out
