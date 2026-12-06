"""Workday postings saved on an earlier run are not downloaded again. The
record of a saved posting keeps the SAVED link, so save_job and the dedup see
a link they already hold, even when this run would build another link for it
(site-name case, another Workday host, another data center).

Hermetic: a fake board answers session.post (list) and session.get (detail)."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from job_agent import scraper_workday as wd
from job_agent.utils import dedup_scraped_jobs

KEYWORDS = ["Video Producer"]


def _posting(path, title="Video Producer"):
    return {"title": title, "externalPath": path,
            "locationsText": "Seattle, WA", "postedOn": "Posted Today"}


def _scrape(base, postings, known=None, company="Acme"):
    """The first seed lists `postings`; other seeds list nothing.
    Returns (rows, detail urls requested)."""
    gets = []
    host = base.split("/", 3)
    public = f"{host[0]}//{host[2]}/{host[3]}"

    def post(url, json, timeout):
        found = postings if json["searchText"] == wd.WORKDAY_SEARCH_SEEDS[0] else []
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"jobPostings": found[json["offset"]:json["offset"] + json["limit"]],
                                  "total": len(found) if json["offset"] == 0 else 0}
        return resp

    def get(url, headers, timeout):
        gets.append(url)
        path = url[url.index("/job/"):]
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "jobPostingInfo": {"jobDescription": "<p>Full text</p>",
                               "externalUrl": f"{public}{path}", "startDate": "2026-12-01"},
            "hiringOrganization": {"name": company},
        }
        return resp

    with patch("job_agent.scraper_workday.requests.Session") as cls, \
            patch("job_agent.scraper_workday.time.sleep"):
        sess = MagicMock()
        sess.post.side_effect = post
        sess.get.side_effect = get
        cls.return_value = sess
        rows = wd.scrape_workday(base, company, KEYWORDS, known=known)
    return rows, gets


def test_known_links_are_keyed_by_company_and_posting_path():
    links = {
        "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Producer_R1",
        "https://wd1.myworkdaysite.com/recruiting/initech/initech_jobs/job/Seattle/Producer_R2",
        "https://umbrella.wd1.myworkdayjobs.com/UmbrellaCareers/job/Producer_R3?utm_source=x",
        "https://www.linkedin.com/jobs/view/123",
        "https://acme.wd5.myworkdayjobs.com/External/details/Producer_R4",  # no /job/ part
        None,
    }
    assert wd.known_workday_links(links) == {
        ("globex", "/job/portland/producer_r1"):
            "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Producer_R1",
        ("initech", "/job/seattle/producer_r2"):
            "https://wd1.myworkdaysite.com/recruiting/initech/initech_jobs/job/Seattle/Producer_R2",
        ("umbrella", "/job/producer_r3"):
            "https://umbrella.wd1.myworkdayjobs.com/UmbrellaCareers/job/Producer_R3?utm_source=x",
    }


def test_two_saved_links_for_one_posting_keep_the_smallest():
    a = "https://globex.wd5.myworkdayjobs.com/GlobexCareers/job/Portland/Producer_R1"
    b = "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Producer_R1"
    assert wd.known_workday_links([b, a]) == {("globex", "/job/portland/producer_r1"): min(a, b)}


def test_a_saved_posting_is_not_downloaded_and_keeps_its_saved_link(caplog):
    # Saved under the lower-case site name; the board token says GlobexCareers.
    base = "https://globex.wd5.myworkdayjobs.com/GlobexCareers"
    saved = "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Video-Producer_R1"
    postings = [_posting("/job/Portland/Video-Producer_R1"), _posting("/job/Portland/Video-Producer_R2")]
    caplog.set_level("INFO", logger="job_agent.scraper_workday")
    rows, gets = _scrape(base, postings, known=wd.known_workday_links({saved}), company="Globex")
    assert len(gets) == 1 and gets[0].endswith("/job/Portland/Video-Producer_R2")
    assert [r["job_url"] for r in rows] == [
        saved, "https://globex.wd5.myworkdayjobs.com/GlobexCareers/job/Portland/Video-Producer_R2"]
    assert rows[0]["description"] == "" and rows[1]["description"] == "Full text"
    assert [r["title"] for r in rows] == ["Video Producer", "Video Producer"]
    assert "1 postings downloaded, 1 already saved" in caplog.text


def test_a_posting_saved_on_the_other_workday_host_is_not_downloaded():
    base = "https://initech.wd1.myworkdayjobs.com/initech_jobs"
    saved = "https://wd1.myworkdaysite.com/recruiting/initech/initech_jobs/job/Seattle/Video-Producer_R9"
    rows, gets = _scrape(base, [_posting("/job/Seattle/Video-Producer_R9")],
                         known=wd.known_workday_links({saved}), company="Initech")
    assert gets == [] and [r["job_url"] for r in rows] == [saved]


def test_the_same_path_at_another_company_is_not_saved():
    other = "https://other.wd5.myworkdayjobs.com/X/job/Portland/Video-Producer_R1"
    rows, gets = _scrape("https://acme.wd5.myworkdayjobs.com/External",
                         [_posting("/job/Portland/Video-Producer_R1")],
                         known=wd.known_workday_links({other}))
    assert len(gets) == 1 and rows[0]["description"] == "Full text"


def test_without_saved_links_every_match_is_downloaded():
    rows, gets = _scrape("https://acme.wd5.myworkdayjobs.com/External",
                         [_posting("/job/A_R1"), _posting("/job/B_R2"), _posting("/job/C_R3", title="Analyst")])
    assert len(gets) == 2  # the title filter still comes first
    assert all(r["description"] == "Full text" for r in rows)


def test_a_saved_posting_is_dropped_by_the_dedup_and_a_new_one_is_kept():
    saved = "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Video-Producer_R1"
    baseline = {saved, "https://www.linkedin.com/jobs/view/1"}
    rows, _ = _scrape("https://globex.wd5.myworkdayjobs.com/GlobexCareers",
                      [_posting("/job/Portland/Video-Producer_R1"),
                       _posting("/job/Portland/Video-Producer_R2", title="Senior Video Producer")],
                      known=wd.known_workday_links(baseline), company="Globex")
    kept = dedup_scraped_jobs(rows, baseline, {})
    assert [r["title"] for r in kept] == ["Senior Video Producer"]
    assert kept[0]["description"] == "Full text"


def test_scrape_ats_boards_hands_the_saved_links_to_workday_only(monkeypatch):
    from job_agent.ats_scraper import scrape_ats_boards

    seen = []
    monkeypatch.setattr("job_agent.scraper_workday.scrape_workday",
                        lambda t, c, k, known=None: seen.append(known) or [])
    known = {("acme", "/job/a_r1"): "https://acme.wd5.myworkdayjobs.com/External/job/A_R1"}
    scrape_ats_boards([{"company": "Acme", "ats": "workday",
                        "token": "https://acme.wd5.myworkdayjobs.com/External"}],
                      KEYWORDS, workday_known=known)
    assert seen == [known]


def test_the_session_builds_the_saved_links_from_its_baseline(monkeypatch):
    from job_agent import config, main

    saved = "https://globex.wd5.myworkdayjobs.com/globexcareers/job/Portland/Producer_R1"
    monkeypatch.setattr(config, "ATS_COMPANIES", [
        {"company": "GHCo", "ats": "greenhouse", "token": "ghco"},
        {"company": "Globex", "ats": "workday",
         "token": "https://globex.wd5.myworkdayjobs.com/GlobexCareers"},
    ])
    monkeypatch.setattr(main, "dedup_baseline", lambda db: ({saved, "https://gh/1"}, {}))
    calls = []

    def fake_timeout(func, args=(), kwargs=None, timeout_sec=120, label="", **kw):
        calls.append((label, kwargs))
        return pd.DataFrame()

    monkeypatch.setattr(main, "_run_with_timeout", fake_timeout)
    monkeypatch.setattr(main, "load_profile_text", lambda p: "profile")
    monkeypatch.setattr(main, "load_proxies", lambda: None)
    monkeypatch.setattr(main, "REMOTE_SECOND_PASS", False)
    monkeypatch.setattr(main, "SECONDARY_SECOND_PASS", False)
    monkeypatch.setattr(main, "_parallel_jobspy_pass",
                        lambda *a, **kw: pytest.fail("no jobspy pass in this test"))

    class _Stop(Exception):
        pass

    def stop(*a, **kw):
        raise _Stop

    monkeypatch.setattr(main, "_refresh_listing_status", stop)
    with pytest.raises(_Stop):
        main.run_search_session("r.pdf", "cv.docx", "m", "g", site_list=["ats_boards"],
                                send_email=False, session=main.SessionManager(), db=MagicMock())
    assert "workday_known" not in calls[0][1]
    assert calls[1][1]["workday_known"] == {("globex", "/job/portland/producer_r1"): saved}
