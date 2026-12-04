"""LinkedIn job pages, read only for jobs the database does not have yet.

Why: jobspy's LinkedIn scraper can download every search result's job page
(``linkedin_fetch_description=True``): 20 pages a search, for every keyword,
every run. Nearly all of them are jobs saved by an earlier run. LinkedIn
throttles logged-out clients on those pages (429) while its search pages keep
answering; jobspy retries every refusal with 10 s and 20 s waits, so whole
searches run into the pipeline's 120 s limit, their abandoned threads keep
retrying, and the circuit breaker ends up skipping LinkedIn.

Here the searches ask for no job pages, and this module reads the page of a
result only when its link was not in the database before the run, once per
run, at least GAP_S seconds apart, one request each (no retry adapter). A
refusal (429, LinkedIn's 999) or a failure (timeout, 5xx, login wall, a page
without a description) starts a cooldown that grows while they continue;
the job waits, is retried after later searches (``retry_waiting``, fewest
tries first) and in a drain after the last LinkedIn pass (``finish``,
DRAIN_BUDGET_S at most). A job read late goes to the end of the block of the
pass that found it (``place``), never ahead of the earlier passes' jobs.

A job whose page could not be read (MAX_TRIES used, the drain's time up, a
stop, or the run's MAX_PAGES used) is LEFT OUT of the run: not saved, not
graded. The next run finds its link new and tries again. Saving it without its
text would be for good (save_job only inserts, and a saved link is never read
again), and a job graded on its title alone is usually rejected. A closed job
(404/410) is left out at once.

The page is parsed by jobspy's own parser, on jobspy's own session class with
the run's proxies, and the record gets the fields jobspy's DataFrame would
have had (description, level, type, industry, function, apply link, emails,
remote flag, pay read from the description); tests/test_linkedin_details.py
checks that against jobspy itself. jobspy is pinned (requirements.txt).
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time

logger = logging.getLogger(__name__)

# Seconds between two job-page requests (search pages come every ~10 s too).
GAP_S = 3.0
# Wait after the 1st, 2nd, 3rd and later bad answers in a row (a page read resets
# it), requests per job page before the job is left for the next run, and
# waiting pages retried after each LinkedIn search when no cooldown runs.
# Calibrated on a simulated run of three passes against pages refused at
# random half the time: 30/60/120/240 s, 3 tries, 2 retries and oldest-first
# retries left about half of the later passes' new jobs unread; these values,
# with fewest-tries-first, leave about a fifth. When refusals come in long
# spells (a real block) every setting leaves most jobs for the next run.
COOLDOWNS_S = (5, 15, 60, 240)
MAX_TRIES = 5
RETRIES_PER_SEARCH = 3
# Longest the drain after the last LinkedIn pass may take, waits included.
DRAIN_BUDGET_S = 600
# Job-page requests per run: a backstop (only new jobs need a page). Without the
# database's links (dedup baseline failed) every result would look new.
MAX_PAGES = 400
# Waits are slept in slices this long, so a stop request is seen quickly.
STOP_SLICE_S = 1.0
# LinkedIn's refusals: 429, and 999 (its bot block). A closed job: 404/410.
REFUSED = (429, 999)
GONE = (404, 410)

_JOB_ID = re.compile(r"/jobs/view/(?:[^/?#]*-)?(\d{6,})")
_REMOTE_WORDS = ("remote", "work from home", "wfh")  # jobspy's is_job_remote words

_local = threading.local()


def _page_session(proxies=None):
    """jobspy's own LinkedIn session class (proxy rotation, cookies cleared
    before each request) without its retry adapter, keeping the last status:
    jobspy's parser returns {} on every failure, refusals included."""
    from jobspy.linkedin.constant import headers
    from jobspy.util import RequestsRotating

    class _PageSession(RequestsRotating):
        last_status = None

        def request(self, method, url, **kwargs):
            self.last_status = None
            response = super().request(method, url, **kwargs)
            self.last_status = response.status_code
            return response

    session = _PageSession(proxies=proxies or None, has_retry=False, clear_cookies=True)
    session.headers.update(headers)
    return session


def _scraper(proxies=None):
    """One jobspy LinkedIn scraper per thread and proxy list, on a _PageSession."""
    cache = getattr(_local, "scrapers", None)
    if cache is None:
        cache = _local.scrapers = {}
    key = tuple(proxies or ())
    scraper = cache.get(key)
    if scraper is None:
        from jobspy.linkedin import LinkedIn
        from jobspy.model import DescriptionFormat, ScraperInput, Site
        scraper = LinkedIn()
        scraper.session = _page_session(proxies)
        scraper.scraper_input = ScraperInput(
            site_type=[Site.LINKEDIN], description_format=DescriptionFormat.MARKDOWN)
        cache[key] = scraper
    return scraper


def fetch_job_page(job_id: str, proxies=None):
    """Read one job page. Returns ("ok", details), ("refused", {}),
    ("gone", {}) or ("failed", {}). Never raises. Tests stub this
    (tests/conftest.py)."""
    try:
        scraper = _scraper(proxies)
        details = scraper._get_job_details(job_id)
        status = scraper.session.last_status
    except Exception as e:
        logger.debug(f"LinkedIn job page {job_id}: {type(e).__name__}: {e}")
        return "failed", {}
    if status in REFUSED:
        return "refused", {}
    if status in GONE:
        return "gone", {}
    if details and details.get("description"):
        return "ok", details
    return "failed", {}


def _blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()


def _link(rec: dict) -> str:
    return str(rec.get("job_url") or rec.get("link") or "")


def _job_id(rec: dict) -> str:
    rid = str(rec.get("id") or "")
    if rid.startswith("li-") and rid[3:].isdigit():
        return rid[3:]
    m = _JOB_ID.search(_link(rec))
    return m.group(1) if m else ""


def fill_record(rec: dict, details: dict) -> None:
    """Give a search-only record what jobspy's DataFrame would have had with
    the job page read (jobspy/__init__.py scrape_jobs, LinkedIn._process_job)."""
    from jobspy.model import SalarySource
    from jobspy.util import extract_emails_from_text, extract_salary
    desc = details.get("description")
    job_type = details.get("job_type")
    job_type = ", ".join(t.value[0] for t in job_type) if job_type else None
    emails = extract_emails_from_text(desc)
    pay = None
    # Pay: with no salary on the search card, jobspy reads it from the description.
    if _blank(rec.get("min_amount")):
        interval, lo, hi, currency = extract_salary(desc)
        pay = (interval, lo, hi, currency,
               SalarySource.DESCRIPTION.value if lo else None)
    # Everything computed: now change the record (no half-filled record on an error).
    rec["description"] = desc
    rec["job_level"] = (details.get("job_level") or "").lower()
    rec["company_industry"] = details.get("company_industry")
    rec["job_url_direct"] = details.get("job_url_direct")
    rec["company_logo"] = details.get("company_logo")
    rec["job_function"] = details.get("job_function")
    rec["job_type"] = job_type
    rec["emails"] = ", ".join(emails) if emails else None
    if not rec.get("is_remote") and desc and any(w in desc.lower() for w in _REMOTE_WORDS):
        rec["is_remote"] = True
    if pay is not None:
        (rec["interval"], rec["min_amount"], rec["max_amount"], rec["currency"],
         rec["salary_source"]) = pay


class LinkedInDetails:
    """Job pages for one run's new LinkedIn jobs. On the LinkedIn worker
    thread, after each search: ``retry_waiting`` (jobs read late) and
    ``take`` (this search's results); once after the last LinkedIn pass:
    ``finish``. A job whose page was not read is never handed back.
    ``take`` returns (record, keyword_category) pairs; ``retry_waiting`` and
    ``finish`` return (record, keyword_category, origin) where origin is the
    label of the pass that found the job: ``place`` puts such a record at the
    end of that pass's block in the run's job list (see main), and the pass
    calls ``mark_block_end`` when its records are in. Constants are read when
    the object is made, so tests can change them."""

    def __init__(self, known_links=None, *, proxies=None, known_check=None, fetch=None,
                 sleep=time.sleep, clock=time.monotonic):
        # The dedup baseline is a large set: keep the reference, never copy it.
        if isinstance(known_links, (set, frozenset)):
            self._known = known_links
        else:
            self._known = set(known_links or ())
        # A link missing from the set is looked up before a page is spent on it.
        # A link the database has is ADDED to the set: in the pipeline the set is
        # the run's dedup baseline itself (existing_links), so the dedup step
        # then drops that job like any job saved before the run, instead of
        # grading a copy without its text (a job saved by another writer during
        # the run, or every saved job when the baseline failed to load).
        self._known_check = known_check
        self._proxies = list(proxies or [])
        self._fetch = fetch
        self._sleep = sleep
        self._clock = clock
        self.gap_s = GAP_S
        self.cooldowns = tuple(COOLDOWNS_S) or (0,)
        self.max_tries = MAX_TRIES
        self.retries_per_search = RETRIES_PER_SEARCH
        self.drain_budget_s = DRAIN_BUDGET_S
        self.max_pages = MAX_PAGES
        self.stop_slice_s = STOP_SLICE_S
        self._lock = threading.Lock()
        self._seen: set = set()
        self._held: list = []        # [record, keyword_category, tries, origin]
        self._block_end: dict = {}   # pass label -> last record of its block
        self._block_order: list = [] # pass labels in the order their blocks ended
        self._next_at = 0.0          # pacing: no request before this
        self._cool_until = 0.0       # cooldown after a bad answer
        self._strikes = 0            # bad answers in a row
        self.known_results = 0       # results already in the database
        self.repeats = 0             # same job again later in the run
        self.new_jobs = 0            # distinct new links
        self.pages_read = 0
        self.requests = 0
        self.refusals = 0            # 429 / 999
        self.failures = 0            # timeouts, 5xx, login walls, pages without text
        self.gone = 0                # 404 / 410: closed jobs
        self.left_out = 0            # page not read: left for the next run
        self.left_by_pass: dict = {} # origin -> jobs left for the next run
        self._passes: list = []      # pass labels in the order they were seen
        self.drain_s = 0.0
        self.capped = False

    # -- waiting and one request ------------------------------------------
    def _cooling(self) -> bool:
        return self._clock() < self._cool_until

    def _is_known(self, link: str) -> bool:
        if link in self._known:
            return True
        if self._known_check is None:
            return False
        try:
            known = bool(self._known_check(link))
        except Exception as e:
            logger.debug(f"LinkedIn known-link lookup failed: {type(e).__name__}: {e}")
            return False
        if known:
            self._known.add(link)
        return known

    def _wait(self, seconds: float, should_stop=None) -> bool:
        """Sleep `seconds` in short slices. False as soon as a stop is requested."""
        end = self._clock() + max(0.0, seconds)
        while True:
            if should_stop and should_stop():
                return False
            left = end - self._clock()
            if left <= 0:
                return True
            self._sleep(min(left, self.stop_slice_s))

    def _try(self, entry, should_stop=None) -> str:
        """One request for entry = [record, category, tries, origin]: "ok",
        "bad" (refused or failed: wait and try again), "gone", "capped" (no
        request: the run's page budget is used up) or "stopped" (no request)."""
        if self.requests >= self.max_pages:
            if not self.capped:
                self.capped = True
                logger.warning(f"LinkedIn job pages: {self.max_pages} requests this run — "
                               f"the rest wait for the next run")
            return "capped"
        if not self._wait(self._next_at - self._clock(), should_stop):
            return "stopped"
        entry[2] += 1
        self.requests += 1
        try:
            if self._fetch is not None:
                status, details = self._fetch(_job_id(entry[0]))
            else:
                status, details = fetch_job_page(_job_id(entry[0]), self._proxies)
        except Exception as e:
            logger.debug(f"LinkedIn job page reader raised {type(e).__name__}: {e}")
            status, details = "failed", {}
        self._next_at = self._clock() + self.gap_s
        if status == "ok":
            try:
                fill_record(entry[0], details)
            except Exception as e:
                logger.warning(f"LinkedIn job page {_job_id(entry[0])}: unexpected fields "
                               f"({type(e).__name__}: {e})")
                status = "failed"
            else:
                self.pages_read += 1
                self._strikes = 0
                return "ok"
        if status == "gone":
            self.gone += 1
            return "gone"
        if status == "refused":
            self.refusals += 1
        else:
            self.failures += 1
        self._strikes += 1
        pause = self.cooldowns[min(self._strikes, len(self.cooldowns)) - 1]
        self._cool_until = self._clock() + pause
        return "bad"

    def _settle(self, entry, status, out, requeue) -> bool:
        """Route an entry after _try: into out (read), requeue (try again
        later), or left for the next run (closed, out of tries, page budget
        used). True when the entry went to out."""
        if status == "ok":
            out.append(entry)
            return True
        if status == "stopped" or (status == "bad" and entry[2] < self.max_tries):
            requeue.append(entry)
        else:
            self._leave(entry)
        return False

    def _leave(self, entry) -> None:
        self.left_out += 1
        self.left_by_pass[entry[3]] = self.left_by_pass.get(entry[3], 0) + 1

    def _pop_least_tried(self):
        """The waiting job with the fewest tries (the oldest among equals), so
        jobs found in a later pass get their first try before an earlier
        pass's backlog gets its third."""
        i = min(range(len(self._held)), key=lambda k: self._held[k][2])
        return self._held.pop(i)

    # -- the worker's calls -------------------------------------------------
    def retry_waiting(self, should_stop=None) -> list:
        """After a LinkedIn search: retry up to RETRIES_PER_SEARCH waiting
        pages, each at most once, when no cooldown is running. Returns
        (record, category, origin) for the pages read now."""
        out: list = []
        with self._lock:
            again: list = []
            for _ in range(self.retries_per_search):
                if not self._held or self._cooling() or (should_stop and should_stop()):
                    break
                entry = self._pop_least_tried()
                self._settle(entry, self._try(entry, should_stop), out, again)
            self._held.extend(again)
        return [(e[0], e[1], e[3]) for e in out]

    def take(self, records, keyword_category: str = "", should_stop=None, origin: str = "") -> list:
        """One LinkedIn search's results (found by the pass labelled `origin`):
        jobs already saved pass through, repeats are dropped, a new job's page
        is read (or the job waits). Returns the pairs to save now."""
        out: list = []
        with self._lock:
            for rec in records:
                link = _link(rec)
                if link and link in self._seen:
                    self.repeats += 1
                    continue
                if not link or not _job_id(rec) or self._is_known(link):
                    self.known_results += bool(link and _job_id(rec))
                    out.append((rec, keyword_category))
                    continue
                self._seen.add(link)
                self.new_jobs += 1
                if origin not in self._passes:
                    self._passes.append(origin)
                entry = [rec, keyword_category, 0, origin]
                if self._cooling() or (should_stop and should_stop()):
                    self._held.append(entry)
                    continue
                read: list = []
                if self._settle(entry, self._try(entry, should_stop), read, self._held):
                    out.append((rec, keyword_category))
        return out

    def finish(self, should_stop=None) -> list:
        """After the last LinkedIn pass: read the waiting pages (cooldowns
        honoured, DRAIN_BUDGET_S at most). Returns (record, category, origin)
        for the pages read; the jobs still waiting are left for the next run.
        A stop, or the run's page budget used up, ends it at once."""
        out: list = []
        with self._lock:
            start = self._clock()
            if self._held and self.requests >= self.max_pages and not self.capped:
                self.capped = True
                logger.warning(f"LinkedIn job pages: {self.max_pages} requests this run — "
                               f"the rest wait for the next run")
            while self._held and self.requests < self.max_pages:
                if should_stop and should_stop():
                    break
                now = self._clock()
                wait = max(0.0, self._cool_until - now, self._next_at - now)
                if (now - start) + wait > self.drain_budget_s:
                    break
                if not self._wait(wait, should_stop):
                    break
                entry = self._pop_least_tried()
                self._settle(entry, self._try(entry, should_stop), out, self._held)
            for entry in self._held:
                self._leave(entry)
            self._held = []
            self.drain_s = self._clock() - start
        return [(e[0], e[1], e[3]) for e in out]

    # -- where a late record goes ---------------------------------------------
    def mark_block_end(self, origin: str, all_jobs: list) -> None:
        """A pass's records are in all_jobs: remember where its block ends."""
        self._block_end[origin] = all_jobs[-1] if all_jobs else None
        if origin not in self._block_order:
            self._block_order.append(origin)

    def place(self, all_jobs: list, rec: dict, origin: str) -> None:
        """Insert a record read late at the end of its pass's block, as if it
        had come with that pass: the dedup step keeps the first copy of a job,
        so a copy from the home-location pass must stay ahead of a secondary-metro
        or remote copy, and a LinkedIn copy ahead of a text-less Glassdoor/ZipRecruiter
        copy scraped after its pass. Unknown origin: the end of the list."""
        if origin not in self._block_end:
            all_jobs.append(rec)
            return
        anchor = self._block_end[origin]
        at = 0
        if anchor is not None:
            at = next((i + 1 for i, r in enumerate(all_jobs) if r is anchor), len(all_jobs))
        all_jobs.insert(at, rec)
        self._block_end[origin] = rec
        # A later pass whose block was empty ended at the same place: its
        # block now ends after this record, so its own late reads stay behind.
        for later in self._block_order[self._block_order.index(origin) + 1:]:
            if self._block_end.get(later) is anchor:
                self._block_end[later] = rec

    def report(self, log=None) -> None:
        """One summary line per run (after finish)."""
        log = log or logger
        if not (self.new_jobs or self.known_results or self.repeats):
            return
        by_pass = ""
        if self.left_by_pass:
            names = [k for k in self._passes if k in self.left_by_pass]
            names += [k for k in self.left_by_pass if k not in names]
            by_pass = "; by pass: " + ", ".join(f"{k or '?'} {self.left_by_pass[k]}" for k in names)
        line = (f"LinkedIn job pages: {self.new_jobs} new jobs this run — {self.pages_read} pages read, "
                f"{self.left_out} left for the next run (page not read, not saved{by_pass}); "
                f"{self.requests} requests, {self.refusals} refused (429/999), "
                f"{self.failures} other failures, {self.gone} closed (404); drain {self.drain_s:.0f}s. "
                f"{self.known_results} results were jobs already saved and {self.repeats} repeats "
                f"(no page needed).")
        if self.left_out and self.left_out * 4 >= max(self.new_jobs, 1):
            log.warning(line)
        else:
            log.info(line)
