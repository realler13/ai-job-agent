"""LinkedIn job pages for new jobs only (linkedin_details.py).

The pipeline used to let jobspy read every LinkedIn result's job page, nearly
all of them jobs already saved. When LinkedIn refuses those pages with 429,
jobspy's retries run whole searches into the 120 s limit and the circuit
breaker skips LinkedIn. These tests pin the new
behaviour: same records as jobspy, pages only for new links, paced, a
cooldown after a refusal, bounded tries and a bounded drain.

No test reaches LinkedIn: requests.Session.request is replaced, or the page
reader is a script (conftest also stubs the default reader)."""
import logging
import math

import pandas as pd
import pytest
import requests

import job_agent.main as main_mod
from job_agent import linkedin_details as ld
# The real reader, kept before conftest's autouse stub replaces it per test.
from job_agent.linkedin_details import fetch_job_page as REAL_FETCH
from job_agent.linkedin_details import LinkedInDetails

# ---------------------------------------------------------------- fixtures --

SEARCH_HTML = """<ul>
<li><div class="base-card relative w-full base-search-card base-search-card--link job-search-card">
  <a class="base-card__full-link" href="https://www.linkedin.com/jobs/view/video-producer-at-acme-media-4400000001?position=1&amp;pageNum=0"></a>
  <span class="sr-only">Video Producer</span>
  <div class="base-search-card__info">
    <h4 class="base-search-card__subtitle"><a href="https://www.linkedin.com/company/acme-media?trk=x">Acme Media</a></h4>
    <div class="base-search-card__metadata">
      <span class="job-search-card__location">Seattle, WA</span>
      <time class="job-search-card__listdate" datetime="2026-12-01">3 days ago</time>
    </div>
  </div>
</div></li>
<li><div class="base-card relative w-full base-search-card base-search-card--link job-search-card">
  <a class="base-card__full-link" href="https://www.linkedin.com/jobs/view/post-producer-at-bright-pictures-4400000002?position=2&amp;pageNum=0"></a>
  <span class="sr-only">Post Producer</span>
  <div class="base-search-card__info">
    <h4 class="base-search-card__subtitle"><a href="https://www.linkedin.com/company/bright-pictures">Bright Pictures</a></h4>
    <div class="base-search-card__metadata">
      <span class="job-search-card__salary-info">$90,000 - $110,000</span>
      <span class="job-search-card__location">Portland, OR</span>
      <time class="job-search-card__listdate" datetime="2026-11-30">4 days ago</time>
    </div>
  </div>
</div></li>
</ul>"""


def _criteria(level, kind, function, industry):
    rows = (("Seniority level", level), ("Employment type", kind),
            ("Job function", function), ("Industries", industry))
    return "".join(
        f'<li><h3 class="description__job-criteria-subheader">{h}</h3>'
        f'<span class="description__job-criteria-text description__job-criteria-text--criteria">{v}</span></li>'
        for h, v in rows)


JOB_HTML = {
    "4400000001": f"""<html><body>
<img class="artdeco-entity-image" data-delayed-url="https://media.example/acme.png"/>
<div class="description__text"><section class="show-more-less-html"><div class="show-more-less-html__markup">
<p>Acme Media is hiring a Video Producer. This role is remote-friendly.</p>
<p>Pay: $95,000 - $120,000 a year. Questions: jobs@acme.example</p>
</div></section></div>
<ul class="description__job-criteria-list">{_criteria("Mid-Senior level", "Full-time", "Marketing", "Media Production")}</ul>
<code id="applyUrl" style="display: none"><!--"https://www.linkedin.com/jobs/view/externalApply/4400000001?url=https%3A%2F%2Fjobs%2Eexample%2Facme%2F123&urlHash=Ab1"--></code>
</body></html>""",
    "4400000002": f"""<html><body>
<div class="description__text"><section class="show-more-less-html"><div class="show-more-less-html__markup">
<p>Bright Pictures needs a Post Producer for an unscripted series in Tacoma.</p>
</div></section></div>
<ul class="description__job-criteria-list">{_criteria("Associate", "Contract", "Production", "Entertainment Providers")}</ul>
</body></html>""",
}


def _response(url, status, body):
    r = requests.Response()
    r.status_code = status
    r._content = body.encode()
    r.url = url
    r.encoding = "utf-8"
    r.headers["Content-Type"] = "text/html; charset=utf-8"
    return r


@pytest.fixture
def fake_linkedin(monkeypatch):
    """Every requests.Session request answered from the fixtures above.
    page_status maps a job id to the status its job page answers."""
    state = {"page_status": {}, "page_requests": [], "search_requests": 0}

    def fake_request(self, method, url, params=None, **kwargs):
        if "seeMoreJobPostings" in url:
            state["search_requests"] += 1
            start = int((params or {}).get("start", 0) or 0)
            return _response(url, 200, SEARCH_HTML if start == 0 else "")
        for job_id, html in JOB_HTML.items():
            if url.endswith(f"/jobs/view/{job_id}"):
                state["page_requests"].append(job_id)
                status = state["page_status"].get(job_id, 200)
                return _response(url, status, html if status == 200 else "<html>refused</html>")
        return _response(url, 404, "")

    monkeypatch.setattr(requests.Session, "request", fake_request)
    return state


def _search(fetch_description):
    from jobspy import scrape_jobs
    return scrape_jobs(site_name=["linkedin"], search_term="Video Producer",
                       location="Seattle, WA", results_wanted=2,
                       country_indeed="USA", linkedin_fetch_description=fetch_description)


def _same(a, b) -> bool:
    def blank(v):
        return v is None or (isinstance(v, float) and math.isnan(v))
    if blank(a) or blank(b):
        return blank(a) and blank(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    return a == b

# ------------------------------------------------------------ parity --------


def test_records_match_jobspy_reading_every_page(fake_linkedin):
    """Search-only records + this module's page read == jobspy's own records
    with linkedin_fetch_description=True, field for field."""
    expected = _search(True)
    assert sorted(fake_linkedin["page_requests"]) == ["4400000001", "4400000002"]
    fake_linkedin["page_requests"].clear()

    search_only = _search(False)
    assert fake_linkedin["page_requests"] == []          # the search reads no page
    assert search_only["description"].isna().all()

    details = LinkedInDetails(set(), fetch=REAL_FETCH, sleep=lambda s: None)
    got = {r["job_url"]: r for r, _cat in details.take(search_only.to_dict("records"), "cat")}
    assert sorted(fake_linkedin["page_requests"]) == ["4400000001", "4400000002"]

    assert len(got) == len(expected) == 2
    for exp in expected.to_dict("records"):
        rec = got[exp["job_url"]]
        diffs = [c for c in expected.columns if not _same(rec.get(c), exp.get(c))]
        assert diffs == [], {c: (rec.get(c), exp.get(c)) for c in diffs}

    # The fixtures really exercised every field.
    one = got["https://www.linkedin.com/jobs/view/4400000001"]
    assert "remote-friendly" in one["description"]
    assert one["job_level"] == "mid-senior level" and one["job_type"] == "fulltime"
    assert one["company_industry"] == "Media Production" and one["job_function"] == "Marketing"
    assert one["job_url_direct"].startswith("https://jobs.example/acme/123")
    assert one["is_remote"] is True and one["emails"] == "jobs@acme.example"
    assert one["min_amount"] == 95000 and one["salary_source"] == "description"
    two = got["https://www.linkedin.com/jobs/view/4400000002"]
    assert two["min_amount"] == 90000 and two["salary_source"] == "direct_data"
    assert two["job_type"] == "contract" and not two["is_remote"]


def test_reader_reports_refusals_and_failures(fake_linkedin):
    fake_linkedin["page_status"] = {"4400000001": 429, "4400000002": 999}
    assert REAL_FETCH("4400000001") == ("refused", {})
    assert REAL_FETCH("4400000002") == ("refused", {})
    fake_linkedin["page_status"] = {"4400000001": 500}
    assert REAL_FETCH("4400000001") == ("failed", {})
    assert REAL_FETCH("4499999999") == ("gone", {})       # 404: a closed job
    status, details = REAL_FETCH("4400000002")
    assert status == "ok" and "Tacoma" in details["description"]


def test_reader_makes_one_request_per_page(fake_linkedin):
    """No retry adapter: a refusal is one request, not four."""
    fake_linkedin["page_status"] = {"4400000001": 429}
    REAL_FETCH("4400000001")
    assert fake_linkedin["page_requests"] == ["4400000001"]

# ------------------------------------------------------------ policy --------


class _Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


DETAILS = {"description": "Remote role. Pay $100,000 - $130,000.", "job_level": "Associate",
           "job_type": None, "company_industry": "Media", "job_url_direct": "https://jobs.example/1",
           "company_logo": None, "job_function": "Marketing"}


def _rec(n):
    return {"id": f"li-44000000{n:02d}", "job_url": f"https://www.linkedin.com/jobs/view/44000000{n:02d}",
            "title": f"Producer {n}", "company": "Acme", "location": "Seattle, WA",
            "is_remote": False, "min_amount": float("nan"), "description": None}


def _make(script=None, known=()):
    """A LinkedInDetails with the production settings (conftest zeroes the
    module's), a fake clock, and a page reader that plays `script` (then "ok")."""
    clock = _Clock()
    calls = []
    script = list(script or [])

    def fetch(job_id):
        calls.append((job_id, clock.t))
        return script.pop(0) if script else ("ok", dict(DETAILS))

    d = LinkedInDetails(set(known), fetch=fetch, sleep=clock.sleep, clock=clock)
    d.gap_s, d.cooldowns, d.max_tries = 3.0, (30, 60, 120, 240), 3
    d.retries_per_search, d.drain_budget_s, d.max_pages = 2, 600, 400
    d.stop_slice_s = 1.0
    return d, clock, calls


REFUSED = ("refused", {})


def test_known_links_need_no_page():
    d, _clock, calls = _make(known=[_rec(1)["job_url"]])
    out = d.take([_rec(1)], "cat")
    assert [(r["title"], c) for r, c in out] == [("Producer 1", "cat")]
    assert calls == [] and d.known_results == 1 and out[0][0]["description"] is None


def test_new_link_gets_its_page_once_and_repeats_are_dropped():
    d, _clock, calls = _make()
    out = d.take([_rec(1)], "a")
    assert out[0][0]["description"].startswith("Remote role") and out[0][1] == "a"
    assert out[0][0]["is_remote"] is True and out[0][0]["min_amount"] == 100000
    assert d.take([_rec(1)], "b") == []          # same job, later search
    assert len(calls) == 1 and d.repeats == 1 and d.new_jobs == 1


def test_requests_are_paced():
    d, _clock, calls = _make()
    d.take([_rec(1), _rec(2), _rec(3)], "")
    times = [t for _id, t in calls]
    assert all(b - a >= 3.0 for a, b in zip(times, times[1:]))


def test_refusal_holds_the_job_and_starts_a_cooldown():
    d, clock, calls = _make(script=[REFUSED])
    assert d.take([_rec(1)], "cat") == []        # waiting, not saved yet
    assert d.take([_rec(2)], "cat2") == []       # cooling: held without a request
    assert [i for i, _t in calls] == ["4400000001"]
    clock.t += 29
    assert d.retry_waiting() == [] and len(calls) == 1
    clock.t += 2                                  # 31 s after the refusal
    out = d.retry_waiting()                       # fewest tries first: job 2 (0), then job 1 (1)
    assert [(r["title"], c) for r, c, _o in out] == [("Producer 2", "cat2"), ("Producer 1", "cat")]
    assert all(r["description"] for r, _c, _o in out)


def test_failures_cool_down_like_refusals():
    d, clock, calls = _make(script=[("failed", {})])
    d.take([_rec(1)], "")
    assert d._cool_until - clock.t == 30 and d.failures == 1
    assert d.take([_rec(2)], "") == [] and len(calls) == 1


def test_cooldowns_grow_while_refusals_continue_and_reset_after_a_read():
    d, clock, calls = _make(script=[REFUSED] * 3)
    d.max_tries = 5
    d.take([_rec(1)], "")
    waits = [d._cool_until - clock.t]
    for _ in range(2):
        clock.t = d._cool_until
        d.retry_waiting()
        waits.append(d._cool_until - clock.t)
    assert waits == [30, 60, 120]
    clock.t = d._cool_until
    out = d.retry_waiting()                       # read: strikes reset
    assert [r["title"] for r, _c, _o in out] == ["Producer 1"] and out[0][0]["description"]
    assert d._strikes == 0 and d.pages_read == 1 and len(calls) == 4


def test_a_search_retries_each_waiting_job_at_most_once():
    d, clock, calls = _make(script=[("failed", {})] * 2)
    d.take([_rec(1)], "")                         # failed once, waiting
    clock.t = d._cool_until
    d.retry_waiting()                             # one retry, not two
    assert [i for i, _t in calls] == ["4400000001", "4400000001"]
    assert len(d._held) == 1 and d._held[0][2] == 2


def test_a_job_whose_page_keeps_failing_is_left_for_the_next_run():
    """Not saved without its text (save_job only inserts and a saved link is
    never read again): left out, so the next run finds it new."""
    d, clock, calls = _make(script=[REFUSED] * 3)
    assert d.take([_rec(1)], "cat") == []
    for _ in range(2):
        clock.t = d._cool_until
        assert d.retry_waiting() == []
    assert len(calls) == 3 and d.left_out == 1 and d._held == []
    assert d.finish() == []


def test_a_closed_job_is_left_out_at_once():
    d, _clock, calls = _make(script=[("gone", {})])
    assert d.take([_rec(1)], "") == []
    assert len(calls) == 1 and d.gone == 1 and d.left_out == 1 and d._held == []
    assert not d._cooling()                       # a closed job is no refusal


def test_finish_drains_after_the_cooldown():
    d, clock, _calls = _make(script=[REFUSED])
    d.take([_rec(1), _rec(2)], "c")
    out = d.finish()
    assert sorted(r["title"] for r, _c, _o in out) == ["Producer 1", "Producer 2"]
    assert all(r["description"] for r, _c, _o in out)
    assert sum(clock.slept[:30]) == pytest.approx(30)


def test_finish_gives_up_within_its_budget_when_linkedin_refuses_everything():
    d, clock, calls = _make(script=[REFUSED] * 50)
    d.take([_rec(n) for n in range(1, 6)], "c")
    start = clock.t
    out = d.finish()
    assert out == [] and d.left_out == 5
    assert clock.t - start <= 600
    assert len(calls) < 10                         # waited, did not hammer


def test_finish_on_stop_leaves_jobs_at_once():
    d, clock, calls = _make(script=[REFUSED])
    d.take([_rec(1), _rec(2)], "c")
    assert d.finish(should_stop=lambda: True) == []
    assert d.left_out == 2 and clock.slept == [] and len(calls) == 1


def test_a_stop_is_seen_during_a_cooldown_wait():
    d, clock, calls = _make(script=[REFUSED] * 4)
    d.take([_rec(n) for n in range(1, 4)], "c")
    stop_at = clock.t + 45                         # pressed during the 30-240 s waits
    out = d.finish(should_stop=lambda: clock.t >= stop_at)
    assert out == [] and d.left_out == 3
    assert clock.t - stop_at <= 1.0                # seen within one slice
    assert all(t < stop_at for _id, t in calls)    # no request after the stop


def test_take_reads_no_page_once_a_stop_is_requested():
    d, _clock, calls = _make()
    assert d.take([_rec(1), _rec(2)], "c", should_stop=lambda: True) == []
    assert calls == [] and len(d._held) == 2
    assert d.finish(should_stop=lambda: True) == [] and d.left_out == 2


def test_page_budget_caps_requests_per_run(caplog):
    d, _clock, calls = _make()
    d.max_pages = 2
    with caplog.at_level(logging.WARNING, logger="job_agent.linkedin_details"):
        out = d.take([_rec(1), _rec(2), _rec(3)], "")
    assert [r["title"] for r, _c in out] == ["Producer 1", "Producer 2"]
    assert len(calls) == 2 and d.capped and d.left_out == 1
    assert "2 requests this run" in caplog.text


def test_unexpected_fields_count_as_a_failure_and_leave_the_record_untouched():
    d, _clock, _calls = _make(script=[("ok", dict(DETAILS, job_type=[None]))] * 3)
    rec = _rec(1)
    before = dict(rec)
    assert d.take([rec], "") == []
    assert d.failures == 1 and d.pages_read == 0 and len(d._held) == 1
    assert rec == before                           # nothing half-filled


def test_report_is_one_line_with_the_counts(caplog):
    d, _clock, _calls = _make(script=[REFUSED] * 10, known=[_rec(9)["job_url"]])
    d.take([_rec(1), _rec(9), _rec(1)], "")
    d.finish()
    with caplog.at_level(logging.INFO):
        d.report(logging.getLogger("t"))
    lines = [r for r in caplog.records if r.name == "t"]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING
    msg = lines[0].getMessage()
    assert "LinkedIn job pages: 1 new jobs this run — 0 pages read, 1 left for the next run" in msg
    assert "1 results were jobs already saved and 1 repeats" in msg


def test_report_is_silent_when_linkedin_did_not_run(caplog):
    d, _clock, _calls = _make()
    with caplog.at_level(logging.INFO):
        d.report(logging.getLogger("t"))
    assert not [r for r in caplog.records if r.name == "t"]


def test_known_set_is_not_copied():
    known = {"https://www.linkedin.com/jobs/view/4400000001"}
    d = LinkedInDetails(known)
    assert d._known is known


def test_page_session_is_jobspys_session_with_proxies_and_no_retries():
    from jobspy.util import RequestsRotating
    s = ld._page_session(["http://proxy.example:8080"])
    assert isinstance(s, RequestsRotating) and s.proxy_cycle is not None
    assert s.get_adapter("https://www.linkedin.com/jobs/view/1").max_retries.total == 0
    assert ld._page_session(None).proxy_cycle is None


def test_conftest_default_reader_never_reaches_linkedin(fake_linkedin):
    d = LinkedInDetails(set())
    out = d.take([_rec(1)], "c") + d.retry_waiting() + d.finish()
    assert out == [] and fake_linkedin["page_requests"] == []

# ------------------------------------------------------------ wiring --------


class _Session:
    id = "s1"

    def __init__(self, stop=False):
        self.stop = stop

    def check_stop(self):
        return self.stop

    def wait_if_paused(self):
        pass


class _DB:
    def __init__(self):
        self.saved = []

    def save_job(self, rec, session_id=None, keyword_category=None):
        self.saved.append((rec.get("title"), keyword_category))


def _pass(monkeypatch, details, keywords=("Video Producer",), all_jobs=None):
    monkeypatch.setattr(main_mod, "SITE_MIN_GAP_SEC", {})

    def fake_scrape(site_name=None, search_term=None, **kw):
        return pd.DataFrame([{"title": f"{site_name[0]}-{search_term}-{i}",
                              "job_url": f"http://x/{site_name[0]}/{search_term}/{i}"} for i in (1, 2)])
    monkeypatch.setattr(main_mod, "scrape_jobs", fake_scrape)
    db, all_jobs = _DB(), (all_jobs if all_jobs is not None else [])
    main_mod._parallel_jobspy_pass(
        ["linkedin", "indeed"], list(keywords),
        lambda site, keyword: dict(site_name=[site], search_term=keyword),
        session=_Session(), control_flags=None, progress_callback=lambda *a, **k: None,
        db=db, all_jobs=all_jobs, limit=None, label="t", base_pct=0.1,
        logger=logging.getLogger("t"), linkedin_details=details)
    return db, all_jobs


def test_pass_saves_what_linkedin_details_hands_back(monkeypatch):
    class Fake:
        calls = []

        def retry_waiting(self, should_stop=None):
            return []

        def take(self, recs, cat, should_stop=None, origin=""):
            self.calls.append([r["title"] for r in recs])
            return [(recs[0], "from-details")]

        def mark_block_end(self, origin, all_jobs):
            pass

    fake = Fake()
    db, all_jobs = _pass(monkeypatch, fake)
    assert fake.calls == [["linkedin-Video Producer-1", "linkedin-Video Producer-2"]]
    assert ("linkedin-Video Producer-1", "from-details") in db.saved
    assert not any(t == "linkedin-Video Producer-2" for t, _c in db.saved)
    assert sorted(t for t, _c in db.saved if t.startswith("indeed")) == [
        "indeed-Video Producer-1", "indeed-Video Producer-2"]
    assert len(all_jobs) == 3


def _li(n, title, company, location):
    return {"id": f"li-44000000{n:02d}", "job_url": f"https://www.linkedin.com/jobs/view/44000000{n:02d}",
            "title": title, "company": company, "location": location, "site": "linkedin",
            "description": None, "min_amount": float("nan"), "is_remote": False}


def test_late_reads_keep_their_pass_order_through_dedup(monkeypatch):
    """Two passes through the real code. The primary pass finds a home-metro
    job (read at once) and a second job whose page is refused; a text-less
    Glassdoor copy of the second job is scraped between the passes; the
    secondary pass finds a secondary-metro copy of the first job, which waits
    too. After the drain, the dedup step must keep the home-metro copy (not
    the secondary one) and the LinkedIn copy of the second job (not
    Glassdoor's)."""
    from job_agent.utils import dedup_scraped_jobs
    monkeypatch.setattr(main_mod, "SITE_MIN_GAP_SEC", {})
    results = {"k1": [_li(1, "Video Producer", "Acme Media", "Bellevue, WA")],
               "k2": [_li(2, "Podcast Producer", "Bright Pictures", "Seattle, WA")],
               "k3": [_li(3, "Video Producer", "Acme Media", "Portland, OR")]}

    def fake_scrape(site_name=None, search_term=None, **kw):
        return pd.DataFrame(results[search_term] if site_name == ["linkedin"] else [])
    monkeypatch.setattr(main_mod, "scrape_jobs", fake_scrape)
    d, _clock, _calls = _make(script=[("ok", dict(DETAILS)), REFUSED])
    db, all_jobs = _DB(), []

    def one_pass(label, keywords):
        main_mod._parallel_jobspy_pass(
            ["linkedin", "indeed"], keywords,
            lambda site, keyword: dict(site_name=[site], search_term=keyword),
            session=_Session(), control_flags=None, progress_callback=lambda *a, **k: None,
            db=db, all_jobs=all_jobs, limit=None, label=label, base_pct=0.1,
            logger=logging.getLogger("t"), linkedin_details=d)

    one_pass("primary", ["k1", "k2"])
    glassdoor = {"title": "Podcast Producer", "company": "Bright Pictures", "location": "Remote",
                 "job_url": "https://www.glassdoor.com/job-listing/1", "site": "glassdoor", "description": ""}
    all_jobs.append(glassdoor)
    one_pass("secondary", ["k3"])
    main_mod._finish_linkedin_pages(d, db=db, session=_Session(), control_flags=None,
                                    all_jobs=all_jobs, logger=logging.getLogger("t"))
    order = [(r["title"], r["location"]) for r in all_jobs]
    assert order == [("Video Producer", "Bellevue, WA"), ("Podcast Producer", "Seattle, WA"),
                     ("Podcast Producer", "Remote"), ("Video Producer", "Portland, OR")]
    kept = {(r["title"], r["location"]) for r in dedup_scraped_jobs(all_jobs, set(), {})}
    assert ("Video Producer", "Bellevue, WA") in kept
    assert ("Video Producer", "Portland, OR") not in kept
    assert ("Podcast Producer", "Seattle, WA") in kept
    assert ("Podcast Producer", "Remote") not in kept


def test_a_late_read_from_the_same_pass_joins_the_end_of_that_pass(monkeypatch):
    class Fake:
        def __init__(self):
            self.n = 0

        def retry_waiting(self, should_stop=None):
            self.n += 1
            return [({"title": "read-late", "job_url": "http://x/late"}, "c", "t")] if self.n == 2 else []

        def take(self, recs, cat, should_stop=None, origin=""):
            return [(r, cat) for r in recs]

        def mark_block_end(self, origin, all_jobs):
            self.block_end = all_jobs[-1]

    fake = Fake()
    earlier = {"title": "from-an-earlier-phase", "job_url": "http://gd/1"}
    db, all_jobs = _pass(monkeypatch, fake, keywords=("A", "B"), all_jobs=[earlier])
    assert all_jobs[0] is earlier                  # never ahead of earlier phases
    assert any(r["title"] == "read-late" for r in all_jobs) and ("read-late", "c") in db.saved
    assert fake.block_end is all_jobs[-1]


def test_place_keeps_late_reads_in_order_at_the_end_of_their_pass():
    d, _clock, _calls = _make()
    home, gd = {"title": "home"}, {"title": "glassdoor"}
    all_jobs = [home]
    d.mark_block_end("primary", all_jobs)
    all_jobs.append(gd)
    d.place(all_jobs, {"title": "late-1"}, "primary")
    d.place(all_jobs, {"title": "late-2"}, "primary")
    d.place(all_jobs, {"title": "unknown-pass"}, "elsewhere")
    assert [r["title"] for r in all_jobs] == ["home", "late-1", "late-2", "glassdoor", "unknown-pass"]


def test_place_into_an_empty_first_block_goes_first():
    d, _clock, _calls = _make()
    all_jobs = []
    d.mark_block_end("primary", all_jobs)
    all_jobs.append({"title": "glassdoor"})
    d.place(all_jobs, {"title": "late"}, "primary")
    assert [r["title"] for r in all_jobs] == ["late", "glassdoor"]


def test_place_keeps_pass_order_when_a_later_block_is_empty():
    """Remote collected nothing, so its block ends where the primary pass's
    does: a primary late read placed first must not let the remote late read
    jump ahead."""
    d, _clock, _calls = _make()
    known = {"title": "home-known"}
    all_jobs = [known]
    d.mark_block_end("primary", all_jobs)
    d.mark_block_end("remote", all_jobs)            # empty block: same anchor
    d.mark_block_end("secondary", all_jobs)                # empty too
    d.place(all_jobs, {"title": "home-late"}, "primary")
    d.place(all_jobs, {"title": "secondary-late"}, "secondary")
    d.place(all_jobs, {"title": "remote-late"}, "remote")
    assert [r["title"] for r in all_jobs] == ["home-known", "home-late", "remote-late", "secondary-late"]


def test_place_keeps_pass_order_with_empty_blocks_in_an_empty_run():
    d, _clock, _calls = _make()
    all_jobs = []
    d.mark_block_end("primary", all_jobs)
    d.mark_block_end("remote", all_jobs)
    d.place(all_jobs, {"title": "remote-late"}, "remote")
    d.place(all_jobs, {"title": "home-late"}, "primary")
    assert [r["title"] for r in all_jobs] == ["home-late", "remote-late"]


def test_finish_places_the_jobs_it_reads_at_the_end_of_their_pass():
    d, _clock, _calls = _make(script=[REFUSED])
    home = {"title": "home-on-time"}
    all_jobs = [home]
    d.take([_rec(1), _rec(2)], "kw-cat", origin="primary")
    d.mark_block_end("primary", all_jobs)
    all_jobs.append({"title": "glassdoor-copy"})
    db = _DB()
    main_mod._finish_linkedin_pages(d, db=db, session=_Session(), control_flags=None,
                                    all_jobs=all_jobs, logger=logging.getLogger("t"))
    assert sorted(db.saved) == [("Producer 1", "kw-cat"), ("Producer 2", "kw-cat")]
    # read order within the block: job 2 (never tried) before job 1 (refused once)
    assert [r["title"] for r in all_jobs] == ["home-on-time", "Producer 2", "Producer 1", "glassdoor-copy"]


def test_jobs_from_a_later_pass_get_their_first_try_before_an_earlier_backlog():
    d, clock, calls = _make(script=[REFUSED, REFUSED])
    d.take([_rec(1)], "", origin="primary")             # primary job: refused (1 try)
    clock.t = d._cool_until
    d.retry_waiting()                              # refused again (2 tries)
    d.take([_rec(2)], "", origin="secondary")             # cooling: secondary job waits (0 tries)
    clock.t = d._cool_until
    out = d.retry_waiting()
    assert [i for i, _t in calls][2] == "4400000002"   # the secondary job went first
    assert [o for _r, _c, o in out] == ["secondary", "primary"]


def test_known_check_spares_a_page_and_adds_the_link_to_the_baseline():
    """A link the database has (saved by another writer during the run, or
    any saved job when the baseline failed) joins the baseline set, which in
    the pipeline is the dedup step's: the job is then dropped as saved."""
    from job_agent.utils import dedup_scraped_jobs
    clock = _Clock()
    calls = []
    baseline: set = set()
    d = LinkedInDetails(baseline, known_check=lambda link: link.endswith("01"),
                        fetch=lambda job_id: calls.append(job_id) or ("ok", dict(DETAILS)),
                        sleep=clock.sleep, clock=clock)
    out = d.take([_rec(1), _rec(2), _rec(1)], "")
    assert calls == ["4400000002"] and d.known_results == 2 and len(out) == 3
    assert baseline == {_rec(1)["job_url"]}
    kept = dedup_scraped_jobs([r for r, _c in out], baseline, {})
    assert [r["title"] for r in kept] == ["Producer 2"]


def test_repeats_need_no_database_lookup():
    looked = []
    d = LinkedInDetails(set(), known_check=lambda link: looked.append(link) or False,
                        fetch=lambda job_id: ("ok", dict(DETAILS)), sleep=lambda s: None)
    d.take([_rec(1)], "")
    d.take([_rec(1)], "")
    assert len(looked) == 1 and d.repeats == 1


def test_finish_ends_at_once_when_the_page_budget_is_used():
    d, clock, _calls = _make(script=[REFUSED])
    d.max_pages = 1
    d.take([_rec(1), _rec(2)], "", origin="primary")    # 1 request (refused), then capped
    start = clock.t
    assert d.finish() == [] and clock.t == start and d.left_out == 2


def test_report_counts_the_jobs_left_by_pass(caplog):
    d, _clock, _calls = _make(script=[REFUSED] * 50)
    d.take([_rec(1)], "", origin="primary")
    d.take([_rec(2), _rec(3)], "", origin="secondary")
    d.finish()
    with caplog.at_level(logging.INFO):
        d.report(logging.getLogger("t"))
    msg = [r for r in caplog.records if r.name == "t"][0].getMessage()
    assert "3 left for the next run (page not read, not saved; by pass: primary 1, secondary 2)" in msg


def test_finish_leaves_unread_jobs_out_of_the_run_and_the_database():
    d, _clock, _calls = _make(script=[REFUSED] * 50)
    d.take([_rec(1), _rec(2)], "kw-cat")
    db, all_jobs = _DB(), []
    main_mod._finish_linkedin_pages(d, db=db, session=_Session(), control_flags=None,
                                    all_jobs=all_jobs, logger=logging.getLogger("t"))
    assert db.saved == [] and all_jobs == [] and d.left_out == 2


def test_finish_honours_the_stop_flag():
    d, clock, _calls = _make(script=[REFUSED])
    d.take([_rec(1)], "c")
    db, all_jobs = _DB(), []
    main_mod._finish_linkedin_pages(d, db=db, session=_Session(), control_flags={"stop": True},
                                    all_jobs=all_jobs, logger=logging.getLogger("t"))
    assert db.saved == [] and clock.slept == [] and d.left_out == 1


def test_pipeline_never_asks_jobspy_for_linkedin_pages():
    import inspect
    src = inspect.getsource(main_mod)
    assert "linkedin_fetch_description=True" not in src
    assert src.count("linkedin_fetch_description=False") == 3
    assert src.count("linkedin_details=li_details") == 3
    assert "existing_links, proxies=proxies," in src
    assert "known_check=lambda link: db.get_job_id_by_link(link) is not None" in src
