"""Verify that references exist and match their registered metadata (Crossref).

CLAUDE.md requires every reference to be a real, verified paper. The format
checks in :mod:`utils.reference_utils` cannot catch an invented or mistyped
DOI, so this module resolves each DOI at the Crossref REST API and compares
the registered metadata with what the reference says:

* :func:`verify_references` / :func:`verify_reference` -- one status per
  reference: ``verified``, ``mismatch`` (title, first author, year, volume or
  pages differ from the registered record, or the work is retracted), ``not_found`` (the DOI is not
  registered anywhere), ``no_doi``, ``error`` (Crossref could not be reached)
  or ``skipped`` (offline and nothing cached).  A reference without a DOI, or
  with a DOI that does not exist or belongs to another paper, gets a
  ``suggestion``: the best Crossref bibliographic match for its text.
* :func:`reference_from_doi` -- format a registered record as a reference in
  the ``numbered``, ``author_date`` or ``apa`` style of
  :mod:`utils.citation_converter`, so references never have to be hand-typed.
* :func:`crossref_lookup` / :func:`crossref_search` -- the underlying lookups,
  returning normalised record dicts.
* :class:`CrossrefCache` -- an on-disk JSON cache (``$PAPERFACTORY_CACHE_DIR``
  or ``~/.cache/paperfactory``) that also remembers DOIs that do not exist.

Only the standard library is used for HTTP (``urllib``, which honours the
usual proxy environment variables).  Requests carry a generic User-Agent
naming the tool, never user data, and are throttled below Crossref's
public-pool limit (5 requests/s, one at a time).  Every network function
takes ``fetch``: a callable ``fetch(url) -> (status_code, parsed_json_or_None)``
that tests replace with recorded responses.

A DOI that Crossref does not know is checked at doi.org before it is
reported as ``not_found``: DOIs registered with DataCite (Zenodo, DesignSafe
and other data repositories) or another agency are verified against the
metadata doi.org returns, or DataCite's own API when doi.org serves none.

Journals such as the ACI ones register no authors with Crossref; their author
lists, and the published version of a preprint, are read from OpenAlex.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import html
import http.client
import json
import os
import re
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable
from pathlib import Path

from utils.citation_converter import (
    _STYLE_ALIASES,
    _parse_ref,
    _to_apa,
    _to_author_date,
    _to_numbered,
)
from utils.guidelines import UnknownJournalError
from utils.journal_abbrev import _OMIT, same_journal
from utils.journal_abbrev import expand as _expand_journal
from utils.reference_model import (
    _ORGANISATION_RE,
    _SUFFIX,
    Author,
    Reference,
    _full_name,
    full_name_authors,
    reference_from_fields,
)
from utils.reference_styles import StyleSpec, render, style_for_journal
from utils.reference_utils import (
    _indexed_references,
    extract_doi,
    extract_year,
    remove_identifiers,
    strip_numbering,
)

__all__ = [
    "STATUSES",
    "CrossrefCache",
    "CrossrefUnavailable",
    "DOINotFound",
    "InvalidDOI",
    "ReferenceWarning",
    "crossref_lookup",
    "crossref_search",
    "default_cache_dir",
    "format_record",
    "normalize_doi",
    "record_reference",
    "reference_from_doi",
    "title_similarity",
    "user_agent",
    "verify_reference",
    "verify_references",
]


CROSSREF_API = "https://api.crossref.org"
DOI_RESOLVER = "https://doi.org"
DATACITE_CSL = "https://api.datacite.org/application/vnd.citationstyles.csl+json"
OPENALEX_API = "https://api.openalex.org"

TIMEOUT = 15.0
MIN_REQUEST_INTERVAL = 0.25
LIST_REQUEST_INTERVAL = 1.0
PREFETCH_ROWS = 50
RETRY_STATUSES = frozenset({500, 502, 503, 504})
RATE_LIMIT_RETRIES = 3
RATE_LIMIT_BACKOFF = 1.0
MAX_CONSECUTIVE_FAILURES = 3

TITLE_VERIFIED = 0.85
TITLE_MISMATCH = 0.60
PREFIX_MIN_WORDS = 4
SUGGESTION_ROWS = 5

NEGATIVE_TTL = 7 * 24 * 3600
POSITIVE_TTL = 30 * 24 * 3600

STATUSES = ("verified", "mismatch", "not_found", "no_doi", "error", "skipped")

_SEARCH_FIELDS = (
    "DOI,title,subtitle,original-title,author,issued,published-print,published-online,"
    "container-title,volume,issue,page,article-number,type,publisher,score,updated-by,update-to"
)
_CSL_ACCEPT = "application/vnd.citationstyles.csl+json"
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.|www\.)?doi\.org/|doi\.org/|info:doi/|doi\s*:\s*|doi\s+)",
    re.IGNORECASE,
)
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_TAG_RE = re.compile(r"<[^>]{1,200}>")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+\*?")
_TRANSLIT = str.maketrans("øØłŁđĐðı", "oOlLdDdi") | str.maketrans(
    {"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "þ": "th"}
)
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})
_MAX_FORMATTED_AUTHORS = 20

Fetch = Callable[[str], tuple]


class CrossrefUnavailable(RuntimeError):
    """Crossref (or doi.org) could not be reached or gave an unusable answer.

    Raised for network errors, timeouts, rate limiting and 5xx responses, so
    that callers can report "could not check" instead of "does not exist".
    """


class ReferenceWarning(UserWarning):
    """A reference was written from a record that leaves something out."""


class DOINotFound(LookupError):
    """The DOI is not registered with Crossref (HTTP 404)."""


class InvalidDOI(ValueError, LookupError):
    """The text is not a DOI.

    A :class:`ValueError`, and also a :class:`LookupError` so that callers
    handling "no such DOI" catch malformed input too.
    """


def normalize_doi(doi: str) -> str:
    """Return the bare DOI (``10.xxxx/...``) from a DOI, ``doi:`` label or doi.org URL.

    Percent-encoding and trailing punctuation are removed.  Raises
    :class:`InvalidDOI` (a :class:`ValueError`) when the input is not a DOI.
    """
    text = str(doi or "").strip()
    text = _DOI_PREFIX_RE.sub("", text, count=1).strip()
    if "%" in text:
        text = urllib.parse.unquote(text)
    text = text.rstrip(".,;")
    if not _DOI_RE.match(text):
        raise InvalidDOI(f"not a DOI: {doi!r}")
    return text


_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-"})


def _clean_text(value) -> str:
    """Plain text from a Crossref field: entities decoded, tags dropped, spaces collapsed."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = next((v for v in value if v), "")
    text = html.unescape(str(value))
    text = re.sub(r"\s+", " ", _TAG_RE.sub("", text).translate(_HYPHENS)).strip()
    return re.sub("(?<=\u201c) | (?=\u201d)", "", text)


def _fold(text: str) -> str:
    """Lower-case, transliterate and strip accents (NFKD without combining marks)."""
    text = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def _norm_title(text: str) -> str:
    """Normalise a title for comparison (case, accents, punctuation, markup, LaTeX)."""
    text = _clean_text(text)
    text = _LATEX_CMD_RE.sub(" ", text).replace("{", "").replace("}", "").replace("$", "")
    text = _fold(text).replace("&", " and ")
    text = re.sub(r"[\W_]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _is_prefix_match(a: str, b: str) -> bool:
    """True when the shorter normalised title starts the longer one at a word boundary."""
    short, long_ = sorted((a, b), key=len)
    if len(short.split()) < PREFIX_MIN_WORDS:
        return False
    return long_ == short or long_.startswith(short + " ")


def title_similarity(a: str, b: str) -> float:
    """Similarity (0-1) of two titles after normalisation.

    Uses ``difflib.SequenceMatcher(autojunk=False).ratio()`` on titles
    normalised for case, accents, punctuation, HTML/MathML tags and LaTeX
    markup.
    """
    na, nb = _norm_title(a), _norm_title(b)
    if not na or not nb:
        return 0.0
    return _ratio(na, nb)


def _partial_similarity(title_norm: str, text_norm: str) -> float:
    """Best similarity of *title_norm* to any run of words of about its length in *text_norm*."""
    if not title_norm or not text_norm:
        return 0.0
    if title_norm in text_norm:
        return 1.0
    words = text_norm.split()
    n = len(title_norm.split())
    matcher = difflib.SequenceMatcher(None, autojunk=False)
    matcher.set_seq2(title_norm)
    best = 0.0
    for size in sorted({max(n - 1, 1), n, n + 1}):
        for start in range(max(len(words) - size + 1, 1)):
            matcher.set_seq1(" ".join(words[start : start + size]))
            if matcher.real_quick_ratio() > best and matcher.quick_ratio() > best:
                best = max(best, matcher.ratio())
    return best


def _has_hangul(text: str) -> bool:
    return bool(_HANGUL_RE.search(text or ""))


def _name_forms(name: str) -> set[str]:
    """Compact comparison keys for a (family) name: accents folded, umlauts expanded."""
    forms = set()
    for variant in (name, (name or "").translate(_UMLAUTS)):
        compact = re.sub(r"[\W_]+", "", _fold(variant))
        if compact:
            forms.add(compact)
    return forms


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[\W_]+", _fold(name or "")) if t}


def _family_matches(ref_family: str, rec_family: str) -> bool:
    """Case/accent-insensitive family-name match; compound names may be shortened."""
    if not ref_family or not rec_family:
        return False
    if _name_forms(ref_family) & _name_forms(rec_family):
        return True
    a, b = _name_tokens(ref_family), _name_tokens(rec_family)
    return bool(a and b and (a <= b or b <= a))


def _author_matches(ref_author: dict, rec_author: dict) -> str | None:
    """Compare a parsed reference author with a record author.

    Returns ``"match"``, ``"swapped"`` (family and given names exchanged, a
    common problem with East Asian names), ``"script"`` (one name is in
    Hangul and the other romanised, so they cannot be compared) or ``None``.
    """
    ref_name = ref_author.get("family") or ref_author.get("literal") or ""
    rec_family = rec_author.get("family") or ""
    rec_given = rec_author.get("given") or ""
    rec_literal = rec_author.get("literal") or ""
    if not ref_name:
        return None
    if rec_literal:
        return "match" if _family_matches(ref_name, rec_literal) else None
    if _has_hangul(ref_name) != _has_hangul(rec_family):
        return "script"
    if _has_hangul(ref_name):
        compact = re.sub(r"\s+", "", ref_name)
        if compact in {rec_family + rec_given, rec_given + rec_family, rec_family}:
            return "match"
        if 1 <= len(rec_family) <= 2 and compact.startswith(rec_family):
            return "match"
        return None
    if _family_matches(ref_name, rec_family):
        return "match"
    given_forms = _name_forms(rec_given)
    if given_forms and len(rec_given.replace(".", "").strip()) > 2:
        if _name_forms(ref_name) & given_forms:
            return "swapped"
    return None


def _first_page(pages) -> str | None:
    m = re.search(r"[A-Za-z]?\d+", str(pages or ""))
    if not m:
        return None
    token = m.group().lower()
    prefix = token[0] if token[0].isalpha() else ""
    digits = token[len(prefix) :].lstrip("0") or "0"
    return prefix + digits


def _norm_volume(volume) -> str:
    return re.sub(r"[\W_]+", "", str(volume or "")).lower().lstrip("0")


def _date_year(value) -> int | None:
    try:
        year = value["date-parts"][0][0]
    except (KeyError, IndexError, TypeError):
        return None
    try:
        return int(year)
    except (TypeError, ValueError):
        return None


_MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _date_month(value) -> str | None:
    """'Aug' for a Crossref date with a month (``{"date-parts": [[2019, 8]]}``)."""
    try:
        month = int(value["date-parts"][0][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return _MONTH_ABBR[month - 1] if 1 <= month <= 12 else None


def _initials(given: str) -> str:
    """'Juan M.' -> 'J.M.', 'Jong-Su' -> 'J.-S.', 'C. Allin' -> 'C.A.'."""
    out = []
    for part in given.replace(".", ". ").split():
        letters = [re.search(r"[^\W\d_]", piece) for piece in part.split("-")]
        group = "-".join(f"{m.group().upper()}." for m in letters if m)
        if group:
            out.append(group)
    return "".join(out)


def _author_label(author: dict) -> str:
    """'Family, G.' (or the literal / Hangul full name)."""
    if "literal" in author:
        return author["literal"]
    family, given = author["family"], author.get("given", "")
    if _has_hangul(family) or _has_hangul(given):
        return family + given
    initials = _initials(given)
    return f"{family}, {initials}" if initials else family


_AFFILIATION_RE = re.compile(
    r"\b(?:University|Department|Dept\.|Institute|Research Team|Laboratory|Graduate Student|"
    r"Professor|School of|College of|Division of|Center for|Centre for)\b"
    r"|대학교|연구소|연구원|연구센터|교수|박사|사장|대표|학생|㈜|\(주\)",
    re.IGNORECASE,
)


_PERSON_WORD = r"[^\W\d_](?:\.|[\w'\u2019-]*[a-z][\w'\u2019-]*)"
_PERSON_RE = re.compile(
    rf"(?P<given>{_PERSON_WORD}(?:\s{_PERSON_WORD})?)\s(?P<family>[^\W\d_][\w'\u2019-]*[a-z])"
)


def _split_literal(name: str) -> dict:
    """A DataCite person ("Family, Given", "J. Family", "I-Cheng Yeh") as parts; else the literal.

    "Jane Smith" stays literal: nothing tells it from "World Bank".
    """
    if _AFFILIATION_RE.search(name) or _ORGANISATION_RE.search(name):
        return {"literal": name}
    family, comma, given = name.partition(", ")
    if comma and given and "," not in given and len(name.split()) <= 5:
        return {"family": family, "given": given}
    m = _PERSON_RE.fullmatch(name)
    if (
        m
        and re.search(r"\b[A-Z][.-]", m["given"])
        and all(word[0].isupper() for word in name.split())
    ):
        return m.groupdict()
    return {"literal": name}


def _names(people, source: str) -> list[dict]:
    """``{"family", "given"}`` or ``{"literal"}`` dicts of a Crossref/CSL contributor list."""
    details = []
    for person in people or []:
        if not isinstance(person, dict):
            continue
        family = _clean_text(person.get("family"))
        given = _clean_text(person.get("given"))
        literal = _clean_text(person.get("name") or person.get("literal"))
        if family:
            details.append({"family": family, "given": given})
        elif literal and source != "crossref":
            details.append(_split_literal(literal))
        elif literal or given:
            details.append({"literal": literal or given})
    if any("family" in d for d in details):
        details = [d for d in details if "family" in d or not _AFFILIATION_RE.search(d["literal"])]
    return details


def _updates(msg: dict, field: str) -> list[dict]:
    """Distinct ``{"type", "doi"}`` pairs of a Crossref ``updated-by``/``update-to`` list."""
    out = []
    for item in msg.get(field) or []:
        if isinstance(item, dict) and item.get("type"):
            update = {"type": str(item["type"]).lower(), "doi": str(item.get("DOI") or "")}
            if update not in out:
                out.append(update)
    return out


def _normalise_record(msg: dict, source: str = "crossref") -> dict:
    """Map a Crossref ``message`` (or doi.org CSL-JSON) onto a flat record dict."""
    details = _names(msg.get("author"), source)
    issue = msg.get("journal-issue") if isinstance(msg.get("journal-issue"), dict) else {}
    dated = [
        issue.get("published-print"),
        msg.get("published-print"),
        msg.get("issued"),
        issue.get("published-online"),
        msg.get("published-online"),
        msg.get("published"),
    ]
    years = []
    for value in dated:
        year = _date_year(value)
        if year and year not in years:
            years.append(year)
    month = None
    for value in dated:
        month = _date_month(value) if _date_year(value) == (years[0] if years else None) else None
        if month:
            break
    page = _clean_text(msg.get("page")).replace("\u2013", "-") or None
    article_number = _clean_text(msg.get("article-number")) or None
    first = details[0] if details else {}
    record = {
        "doi": html.unescape(str(msg.get("DOI") or "")).strip() or None,
        "title": _clean_text(msg.get("title")) or None,
        "subtitle": _clean_text(msg.get("subtitle")) or None,
        "original_title": _clean_text(msg.get("original-title")) or None,
        "authors": [_author_label(a) for a in details],
        "first_author_family": first.get("family") or first.get("literal"),
        "year": years[0] if years else None,
        "years": years,
        "month": month,
        "journal": _clean_text(msg.get("container-title")) or None,
        "volume": _clean_text(msg.get("volume")) or None,
        "issue": _clean_text(msg.get("issue")) or None,
        "pages": page or article_number,
        "article_number": article_number,
        "type": _clean_text(msg.get("type")) or None,
        "publisher": _clean_text(msg.get("publisher")) or None,
        "author_details": details,
        "editor_details": _names(msg.get("editor"), source),
        "updated_by": _updates(msg, "updated-by"),
        "update_to": _updates(msg, "update-to"),
        "source": source,
    }
    if msg.get("score") is not None:
        try:
            record["score"] = float(msg["score"])
        except (TypeError, ValueError):
            record["score"] = None
    return record


@functools.lru_cache(maxsize=1)
def _version() -> str:
    try:
        from cli import __version__

        return str(__version__)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version("paperfactory")
    except Exception:
        return "dev"


def user_agent() -> str:
    """The User-Agent sent with every request.

    The default identifies only the tool and its version — no user, project or
    repository data leaves the machine.  ``$PAPERFACTORY_USER_AGENT`` replaces it,
    e.g. ``"PaperFactory/1.2 (mailto:you@example.org)"`` to join Crossref's polite
    pool; that is an explicit opt-in by whoever sets it.
    """
    override = os.environ.get("PAPERFACTORY_USER_AGENT", "").strip()
    return override or f"PaperFactory/{_version()}"


_REQUEST_LOCK = threading.Lock()
_last_request = 0.0
_last_list_request = 0.0


def _should_retry(status: int, attempt: int) -> bool:
    if status == 429:
        return attempt <= RATE_LIMIT_RETRIES
    return status in RETRY_STATUSES and attempt == 1


def _retry_delay(status: int | None, retry_after: str | None, attempt: int) -> float:
    """Seconds to wait before retrying: Retry-After if given, else a (growing) backoff."""
    try:
        return min(max(float(retry_after), 0.5), 10.0)
    except (TypeError, ValueError):
        if status == 429:
            return RATE_LIMIT_BACKOFF * 2 ** (attempt - 1)
        return 1.5


def _decode_json(body: bytes):
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def _default_fetch(url: str) -> tuple[int, object]:
    """GET *url* with urllib and return ``(status, parsed JSON or None)``.

    Requests are serialised and spaced by :data:`MIN_REQUEST_INTERVAL`, Crossref
    list queries by :data:`LIST_REQUEST_INTERVAL`.  A 429 answer is retried up to
    :data:`RATE_LIMIT_RETRIES` times with exponential backoff (or as Retry-After
    says), except OpenAlex's, which means that the day's budget is used up; 5xx
    answers and connection failures are
    retried once.  Raises :class:`CrossrefUnavailable` when the host cannot be
    reached; HTTP error statuses are returned, not raised.
    """
    global _last_request, _last_list_request
    parts = urllib.parse.urlsplit(url)
    is_list = parts.hostname == "api.crossref.org" and parts.path == "/works"
    openalex = parts.hostname == "api.openalex.org"
    csl = parts.hostname == "doi.org" and not parts.path.startswith("/api/")
    headers = {
        "User-Agent": user_agent(),
        "Accept": _CSL_ACCEPT if csl else "application/json",
    }
    request = urllib.request.Request(url, headers=headers)
    attempt = 0
    while True:
        attempt += 1
        status, retry_after = None, None
        with _REQUEST_LOCK:
            due = _last_request + MIN_REQUEST_INTERVAL
            if is_list:
                due = max(due, _last_list_request + LIST_REQUEST_INTERVAL)
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_request = time.monotonic()
            if is_list:
                _last_list_request = _last_request
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                    return response.status, _decode_json(response.read())
            except urllib.error.HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    body = exc.read()
                except (OSError, http.client.HTTPException):
                    body = b""
                finally:
                    exc.close()
                if not _should_retry(status, attempt) or (status == 429 and openalex):
                    return status, _decode_json(body)
            except (OSError, http.client.HTTPException) as exc:
                reason = getattr(exc, "reason", None) or exc
                timed_out = isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError)
                if attempt >= 2 or timed_out:
                    raise CrossrefUnavailable(f"cannot reach {parts.hostname}: {reason}") from exc
        time.sleep(_retry_delay(status, retry_after, attempt))


def _get(fetch: Fetch | None, url: str) -> tuple[int, object]:
    """Call *fetch* (or the default fetcher); any transport failure becomes CrossrefUnavailable."""
    try:
        result = (fetch or _default_fetch)(url)
    except CrossrefUnavailable:
        raise
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise CrossrefUnavailable(f"request failed: {exc}") from exc
    try:
        status, payload = result
        return int(status), payload
    except (TypeError, ValueError) as exc:
        raise CrossrefUnavailable(f"fetch returned {result!r}") from exc


class _Fetcher:
    """Wrap a fetch callable: optional extra delay and a consecutive-failure count.

    OpenAlex only adds to Crossref: it is left alone after one failure, which is not counted.
    """

    def __init__(self, fetch: Fetch | None, delay: float = 0.0):
        self.fetch = fetch or _default_fetch
        self.delay = max(float(delay or 0.0), 0.0)
        self.failures = 0
        self.openalex_failed = False
        self._calls = 0

    def _failed(self, url: str) -> None:
        if url.startswith(OPENALEX_API):
            self.openalex_failed = True
        else:
            self.failures += 1

    def __call__(self, url: str):
        openalex = url.startswith(OPENALEX_API)
        if openalex and self.openalex_failed:
            raise CrossrefUnavailable("OpenAlex did not answer an earlier request")
        if self.delay and self._calls:
            time.sleep(self.delay)
        self._calls += 1
        try:
            result = self.fetch(url)
        except Exception:
            self._failed(url)
            raise
        status = result[0] if isinstance(result, tuple) and result else None
        if isinstance(status, int) and (status == 429 or status >= 500):
            self._failed(url)
        elif not openalex:
            self.failures = 0
        return result


def default_cache_dir() -> Path:
    """``$PAPERFACTORY_CACHE_DIR`` if set, else ``~/.cache/paperfactory``."""
    env = os.environ.get("PAPERFACTORY_CACHE_DIR", "").strip()
    return Path(env).expanduser() if env else Path.home() / ".cache" / "paperfactory"


class CrossrefCache:
    """On-disk JSON cache of Crossref answers, including "DOI not found".

    ``CrossrefCache(path_or_dir)``: a directory (default
    :func:`default_cache_dir`) keeps one JSON file per entry under
    ``<dir>/crossref/``; a path ending in ``.json`` (or an existing file) keeps
    every entry in that single file, which is convenient for a committed
    snapshot.  Writes go to a temporary file that is atomically renamed, so
    concurrent readers never see a partial file.  Negative entries (the DOI
    does not exist) expire after ``negative_ttl`` seconds and records after
    ``positive_ttl``, because a paper can be retracted later; offline, an
    expired entry is still used.  Cache errors are never fatal: an unreadable
    entry is a miss and a failed write is ignored.
    """

    def __init__(
        self,
        path_or_dir=None,
        *,
        negative_ttl: float | None = NEGATIVE_TTL,
        positive_ttl: float | None = POSITIVE_TTL,
    ):
        path = Path(path_or_dir).expanduser() if path_or_dir else default_cache_dir()
        self.single_file = path.suffix.lower() == ".json" or path.is_file()
        self.path = path
        self.negative_ttl = negative_ttl
        self.positive_ttl = positive_ttl

    def __repr__(self) -> str:
        return f"CrossrefCache({str(self.path)!r})"

    @staticmethod
    def doi_key(doi: str) -> str:
        """Cache key of a Crossref ``/works/{doi}`` lookup."""
        return "doi:" + normalize_doi(doi).lower()

    @staticmethod
    def search_key(query: str, rows: int) -> str:
        """Cache key of a bibliographic search."""
        return f"search:{int(rows)}:" + " ".join(str(query).split()).lower()

    def _entry_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]
        return self.path / "crossref" / f"{digest}.json"

    def _load_file(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, key: str, *, allow_stale: bool = False) -> dict | None:
        """Return the entry ``{"found": bool, "data": ..., "stored_at": float}`` or ``None``."""
        if self.single_file:
            entry = self._load_file().get(key)
        else:
            try:
                with open(self._entry_path(key), encoding="utf-8") as fh:
                    entry = json.load(fh)
            except (OSError, ValueError):
                return None
            if not isinstance(entry, dict) or entry.get("key") != key:
                return None
        if not isinstance(entry, dict) or "found" not in entry:
            return None
        ttl = self.positive_ttl if entry["found"] else self.negative_ttl
        if not allow_stale and ttl is not None:
            if time.time() - float(entry.get("stored_at", 0)) > ttl:
                return None
        return entry

    def set(self, key: str, data, *, found: bool = True) -> None:
        """Store *data* (a record, a list of records, or ``None`` with ``found=False``)."""
        entry = {"key": key, "found": bool(found), "data": data, "stored_at": time.time()}
        try:
            if self.single_file:
                content = self._load_file()
                content[key] = entry
                self._atomic_write(self.path, content)
            else:
                self._atomic_write(self._entry_path(key), entry)
        except (OSError, TypeError, ValueError):
            pass

    @staticmethod
    def _atomic_write(target: Path, content) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(content, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def clear(self) -> None:
        """Delete every cached entry."""
        if self.single_file:
            try:
                self.path.unlink()
            except OSError:
                pass
            return
        folder = self.path / "crossref"
        for entry in folder.glob("*.json") if folder.is_dir() else ():
            try:
                entry.unlink()
            except OSError:
                pass


class _MemoryCache:
    """In-process stand-in for CrossrefCache (same get/set interface)."""

    def __init__(self):
        self._data: dict[str, dict] = {}

    def get(self, key: str, *, allow_stale: bool = False) -> dict | None:
        return self._data.get(key)

    def set(self, key: str, data, *, found: bool = True) -> None:
        self._data[key] = {"key": key, "found": bool(found), "data": data, "stored_at": time.time()}


def _cache_get(cache, key: str, *, allow_stale: bool = False):
    """The cached entry; records stored before retraction data was kept count as a miss."""
    if cache is None:
        return None
    try:
        entry = cache.get(key, allow_stale=allow_stale)
    except TypeError:
        entry = cache.get(key)
    data = entry.get("data") if entry else None
    records = data if isinstance(data, list) else [data] if data else []
    return entry if all("updated_by" in record for record in records) else None


def crossref_lookup(doi: str, *, fetch: Fetch | None = None, cache=None) -> dict | None:
    """Look up *doi* at ``api.crossref.org/works/{doi}``.

    *doi* may be bare or prefixed (``https://doi.org/...``, ``doi:``).
    Returns the normalised record -- keys ``doi``, ``title``, ``authors``
    (``"Family, G."`` strings), ``first_author_family``, ``year`` (issued,
    else print/online year), ``journal``, ``volume``, ``issue``, ``pages``
    (page range or article number), ``type`` and a few extras (``subtitle``,
    ``years``, ``publisher``, ``author_details``, ``source``) -- or ``None``
    when Crossref answers 404/410.  Raises :class:`CrossrefUnavailable` on
    network errors, timeouts, rate limiting or other unexpected answers, and
    :class:`ValueError` if *doi* is not a DOI.  *cache* is an optional
    :class:`CrossrefCache`.
    """
    bare = normalize_doi(doi)
    key = CrossrefCache.doi_key(bare)
    entry = _cache_get(cache, key)
    if entry is not None:
        return entry["data"] if entry["found"] else None
    status, payload = _get(fetch, f"{CROSSREF_API}/works/{urllib.parse.quote(bare, safe='')}")
    if status == 200:
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, dict):
            raise CrossrefUnavailable(f"unexpected Crossref response for {bare}")
        record = _normalise_record(message)
        record["doi"] = record["doi"] or bare
        if cache is not None:
            cache.set(key, record)
        return record
    if status in (404, 410):
        if cache is not None:
            cache.set(key, None, found=False)
        return None
    raise CrossrefUnavailable(f"Crossref returned HTTP {status} for {bare}")


def crossref_search(
    query: str, *, rows: int = 3, fetch: Fetch | None = None, cache=None
) -> list[dict]:
    """Search Crossref (``query.bibliographic``) for the works best matching *query*.

    *query* is free citation text (authors, title, journal, year).  Returns
    up to *rows* normalised records (see :func:`crossref_lookup`), each with
    Crossref's relevance ``score``.  Raises :class:`CrossrefUnavailable` when
    Crossref cannot be reached.
    """
    query = " ".join(str(query or "").split())[:500]
    rows = max(1, min(int(rows), 20))
    if not query:
        return []
    key = CrossrefCache.search_key(query, rows)
    entry = _cache_get(cache, key)
    if entry is not None and entry["found"]:
        return list(entry["data"] or [])
    params = urllib.parse.urlencode(
        {"query.bibliographic": query, "rows": rows, "select": _SEARCH_FIELDS}
    )
    status, payload = _get(fetch, f"{CROSSREF_API}/works?{params}")
    message = payload.get("message") if isinstance(payload, dict) else None
    if status != 200 or not isinstance(message, dict):
        raise CrossrefUnavailable(f"Crossref search returned HTTP {status}")
    items = [it for it in message.get("items") or [] if isinstance(it, dict)]
    records = [_normalise_record(it) for it in items[:rows]]
    if cache is not None:
        cache.set(key, records)
    return records


def _prefetch(dois, *, fetch, cache) -> None:
    """Cache the Crossref records of *dois*, up to :data:`PREFETCH_ROWS` per request.

    A DOI missing from the answer, or a failed request, is looked up on its own later.
    """
    missing = [
        doi
        for doi in dict.fromkeys(doi.lower() for doi in dois)
        if "," not in doi and _cache_get(cache, CrossrefCache.doi_key(doi)) is None
    ]
    for start in range(0, len(missing), PREFETCH_ROWS):
        part = missing[start : start + PREFETCH_ROWS]
        if len(part) < 2:
            return
        query = {"filter": ",".join(f"doi:{doi}" for doi in part), "rows": len(part)}
        try:
            status, payload = _get(fetch, f"{CROSSREF_API}/works?{urllib.parse.urlencode(query)}")
        except CrossrefUnavailable:
            return
        message = payload.get("message") if isinstance(payload, dict) else None
        if status != 200 or not isinstance(message, dict):
            return
        for item in message.get("items") or []:
            record = _normalise_record(item)
            if str(record["doi"]).lower() in part:
                cache.set(CrossrefCache.doi_key(record["doi"]), record)


def _resolve_elsewhere(doi: str, *, online: bool, fetch, cache):
    """Check doi.org for a DOI that Crossref does not know (DataCite, mEDRA, ...).

    Returns ``(record, "found")``, ``(None, "not_found")`` or ``(None, "skipped")``.
    """
    key = "doiorg:" + doi.lower()
    entry = _cache_get(cache, key, allow_stale=not online)
    if entry is not None:
        return (entry["data"], "found") if entry["found"] else (None, "not_found")
    if not online:
        return None, "skipped"
    quoted = urllib.parse.quote(doi, safe="/")
    status, payload = _get(fetch, f"{DOI_RESOLVER}/api/handles/{quoted}")
    if status == 404 or (isinstance(payload, dict) and payload.get("responseCode") == 100):
        if cache is not None:
            cache.set(key, None, found=False)
        return None, "not_found"
    if status != 200:
        raise CrossrefUnavailable(f"doi.org returned HTTP {status} for {doi}")
    try:
        status, payload = _get(fetch, f"{DOI_RESOLVER}/{quoted}")
    except CrossrefUnavailable:
        status, payload = 503, None
    if status == 429 or status >= 500:
        status, payload = _get(fetch, f"{DATACITE_CSL}/{quoted}")
        if status != 200:
            raise CrossrefUnavailable(f"neither doi.org nor DataCite serves the metadata of {doi}")
    if status == 200 and isinstance(payload, dict) and payload.get("title"):
        record = _normalise_record(payload, source="doi.org")
        record["doi"] = record["doi"] or doi
        if record.get("journal"):
            record["journal"] = _expand_journal(record["journal"])
    else:
        record = _normalise_record({"DOI": doi}, source="doi.org")
    if cache is not None:
        cache.set(key, record)
    return record, "found"


def _openalex_work(doi: str, fields: str, fetch) -> dict:
    """The OpenAlex work of *doi* (a free lookup), ``{}`` when it knows none."""
    url = f"{OPENALEX_API}/works/doi:{urllib.parse.quote(doi, safe='/')}?select={fields}"
    status, payload = _get(fetch, url)
    if status == 429 or status >= 500:
        raise CrossrefUnavailable(f"OpenAlex returned HTTP {status}")
    return payload if status == 200 and isinstance(payload, dict) else {}


def _spelled_names(name: str) -> list[dict]:
    """'James M. Ricles' (or 'A. Kim, and B. Lee') as ``{"family", "given"}`` dicts.

    'ACI Committee 318' is a ``{"literal"}``.  A suffix is dropped: OpenAlex lists the "Jr."
    of 'J. Smith, Jr.' as one more author.
    """
    if _ORGANISATION_RE.search(name):
        return [{"literal": name}]
    name = re.sub(rf"(?:^|,?\s){_SUFFIX}$", "", _clean_text(name))
    listed = full_name_authors(name)
    people = listed[0] if listed else [_full_name(p) for p in re.split(r",?\sand\s", name)]
    if None in people:
        family, comma, given = name.partition(", ")
        if not comma:
            given, _space, family = name.rpartition(" ")
        people = [Author(family=family, given=given)]
    return [{"family": a.family, "given": a.given} for a in people if a.family]


def _with_openalex_authors(doi: str, record: dict, fetch) -> dict:
    """*record* with OpenAlex's author list, for journals that register none (ACI)."""
    names = []
    for item in _openalex_work(doi, "doi,authorships", fetch).get("authorships") or []:
        author = item.get("author") or {}
        names += _spelled_names(item.get("raw_author_name") or author.get("display_name") or "")
    if not names:
        return record
    return {
        **record,
        "author_details": names,
        "authors": [_author_label(a) for a in names],
        "first_author_family": names[0].get("family") or names[0]["literal"],
        "authors_from": "OpenAlex",
    }


def _lacks_authors(record: dict) -> bool:
    """Is it a journal article registered without authors?"""
    return bool(
        record.get("title")
        and not record.get("author_details")
        and record.get("type") in _JOURNAL_TYPES
    )


def _resolve(doi: str, *, online: bool, fetch, cache):
    """The record of *doi* and its state; OpenAlex fills in the authors Crossref lacks."""
    record, state = _resolve_registered(doi, online=online, fetch=fetch, cache=cache)
    if online and record and _lacks_authors(record):
        try:
            record = _with_openalex_authors(doi, record, fetch)
        except CrossrefUnavailable as exc:
            return {**record, "authors_error": str(exc)}, state
        if cache is not None and record["author_details"]:
            cache.set(CrossrefCache.doi_key(doi), record)
    return record, state


def _published_version(doi: str, record: dict, *, fetch, cache) -> dict | None:
    """The Crossref record of the paper that preprint *doi* became, if it is confirmed.

    OpenAlex keeps a preprint and its paper as one work with the paper's DOI.  The link
    counts only when Crossref's title and first author agree.
    """
    key = "published:" + doi.lower()
    entry = _cache_get(cache, key)
    if entry is not None:
        return entry["data"]
    try:
        other = normalize_doi(_openalex_work(doi, "doi,type", fetch).get("doi"))
        found, _state = _resolve(other, online=True, fetch=fetch, cache=cache)
    except (InvalidDOI, CrossrefUnavailable):
        return None
    first = [(r.get("author_details") or [{}])[0] for r in (record, found or {})]
    confirmed = (
        other.lower() != doi.lower()
        and found
        and found.get("type") in ("journal-article", "proceedings-article")
        and title_similarity(record.get("title") or "", found.get("title") or "") >= TITLE_MISMATCH
        and _author_matches(*first) == "match"
    )
    if cache is not None:
        cache.set(key, found if confirmed else None, found=bool(confirmed))
    return found if confirmed else None


def _resolve_registered(doi: str, *, online: bool, fetch, cache):
    """Crossref first, then doi.org.  Returns ``(record | None, state)``."""
    entry = _cache_get(cache, CrossrefCache.doi_key(doi), allow_stale=not online)
    if entry is not None and entry["found"]:
        return entry["data"], "found"
    if entry is None:
        if not online:
            return None, "skipped"
        record = crossref_lookup(doi, fetch=fetch, cache=cache)
        if record is not None:
            return record, "found"
    return _resolve_elsewhere(doi, online=online, fetch=fetch, cache=cache)


def _title_variants(record: dict) -> list[str]:
    title = record.get("title") or ""
    subtitle = record.get("subtitle") or ""
    variants = [title]
    if subtitle and _norm_title(subtitle) not in _norm_title(title):
        variants.append(f"{title} {subtitle}")
    if record.get("original_title"):
        variants.append(record["original_title"])
    return [v for v in (_norm_title(v) for v in variants) if v]


def _compare_title(fields: dict, text_norm: str, record: dict) -> tuple[float | None, str]:
    """Return ``(similarity, verdict)`` with verdict "match", "partial", "mismatch" or "unknown"."""
    variants = _title_variants(record)
    if not variants:
        return None, "unknown"
    ref_title = _norm_title(fields.get("title") or "") if fields.get("_parsed") else ""
    best = max((_ratio(ref_title, v) for v in variants), default=0.0) if ref_title else 0.0
    if ref_title and any(_is_prefix_match(ref_title, v) for v in variants):
        return best, "match"
    if best < TITLE_VERIFIED:
        rescue = max(_partial_similarity(v, text_norm) for v in variants)
        if rescue >= TITLE_VERIFIED:
            return max(best, rescue), "match"
        if not ref_title:
            return rescue, ("partial" if rescue >= TITLE_MISMATCH else "mismatch")
    if best >= TITLE_VERIFIED:
        return best, "match"
    return best, ("partial" if best >= TITLE_MISMATCH else "mismatch")


def _compare_first_author(fields: dict, text: str, record: dict) -> tuple[list, list]:
    """Return ``(hard_issues, warnings)`` for the first author."""
    details = record.get("author_details") or []
    if not details:
        if record.get("title"):
            return [], ["no authors are registered; compare them with the paper by hand"]
        return [], []
    registered = details[0].get("family") or details[0].get("literal") or ""
    ref_authors = fields.get("authors_list") if fields.get("_parsed") else None
    if record.get("authors_from") and ref_authors:
        return _compare_openalex_authors(ref_authors, details, bool(fields.get("et_al")))
    if not ref_authors:
        head = _name_tokens(strip_numbering(text)[:200])
        for author in details if record.get("authors_from") else details[:1]:
            name = author.get("family") or author.get("literal") or ""
            if name and (_name_tokens(name) <= head or _name_forms(name) & head):
                return [], []
        return [f"registered first author '{registered}' not found in the reference"], []
    first = ref_authors[0]
    name = first.get("family") or first.get("literal") or ""
    verdict = _author_matches(first, details[0])
    if verdict == "match":
        return [], _initial_warnings(first, details[0], record) + _coauthor_warnings(
            ref_authors, details, bool(fields.get("et_al"))
        )
    if verdict == "swapped":
        label = f"{details[0].get('family')}, {details[0].get('given')}"
        return [], [f"first author '{name}' matches the registered given name ('{label}')"]
    if verdict == "script":
        return [], [
            f"first author '{name}' not compared with registered first author '{registered}'"
        ]
    for pos, other in enumerate(details[1:], start=2):
        if _author_matches(first, other) == "match":
            return [
                f"first author '{name}' is author #{pos} in the Crossref record; "
                f"registered first author '{registered}'"
            ], []
    return [f"first author '{name}' not found; registered first author '{registered}'"], []


def _compare_openalex_authors(ref_authors: list, details: list, et_al: bool) -> tuple[list, list]:
    """An author list from OpenAlex is no registration: only a list without a match is an error."""
    if not any(_author_matches(a, other) for a in ref_authors for other in details):
        listed = ", ".join(_author_label(a) for a in details[:6])
        return [f"none of the authors is in OpenAlex's list for this DOI: {listed}"], []
    return [], _coauthor_warnings([{}, *ref_authors], details, et_al, "OpenAlex's author list")


def _initial_letter(given: str) -> str:
    match = re.search(r"[^\W\d_]", _fold(given or ""))
    return match.group() if match else ""


def _initial_warnings(ref_author: dict, rec_author: dict, record: dict) -> list[str]:
    """Warn when the first author's first initial differs from the registered one."""
    given, rec_given = ref_author.get("given") or "", rec_author.get("given") or ""
    if not given or not rec_given or _has_hangul(given + rec_given):
        return []
    if _initial_letter(given) == _initial_letter(rec_given):
        return []
    registered = (record.get("authors") or [""])[0]
    return [f"first author initial '{given}' differs from registered '{registered}'"]


def _coauthor_warnings(
    ref_authors: list, details: list, et_al: bool, source: str = "the Crossref record"
) -> list[str]:
    """Warn about co-authors listed but not registered, or registered but left out."""
    extra = []
    for author in ref_authors[1:]:
        name = author.get("family") or author.get("literal")
        if name and not any(_author_matches(author, other) for other in details):
            extra.append(f"'{name}'")
    warnings = [f"author(s) not in {source}: {', '.join(extra)}"] if extra else []
    omitted = [
        f"'{other.get('family') or other.get('literal')}'"
        for other in details
        if not any(_author_matches(author, other) for author in ref_authors)
    ]
    if omitted and not et_al:
        warnings.append(f"registered author(s) missing from the reference: {', '.join(omitted)}")
    return warnings


_JOURNAL_TYPES = {"journal-article", "article-journal"}
_RETRACTION_TYPES = {"retraction", "partial_retraction", "withdrawal", "removal"}
_RETRACTED_TITLE_RE = re.compile(r"(?:RETRACTED|WITHDRAWN)\b")
_NOTICE_TITLE_RE = re.compile(r"(?:RETRACTION\s*:|(?:Retraction|Withdrawal) (?:notice|note)\b)")


def _retraction(record: dict) -> str | None:
    """Why *record* must not be cited as valid work (retracted, or itself a retraction notice)."""
    title = record.get("title") or ""
    for update in record.get("updated_by") or []:
        if update["type"] in _RETRACTION_TYPES:
            kind = update["type"].replace("_", " ")
            notice = f": see https://doi.org/{update['doi']}" if update["doi"] else ""
            return f"RETRACTED: Crossref registers a {kind} of this work{notice}"
    if _RETRACTED_TITLE_RE.match(title):
        return f"RETRACTED: the registered title is '{title}'"
    if _NOTICE_TITLE_RE.match(title) or any(
        update["type"] in _RETRACTION_TYPES for update in record.get("update_to") or []
    ):
        return f"RETRACTED: the DOI belongs to a retraction notice, '{title}'"
    return None


def _abbreviates(a: str, b: str) -> bool:
    """Is every word of one journal name the start of the same word of the other?"""
    words = [[w for w in re.findall(r"\w+", _fold(name)) if w not in _OMIT] for name in (a, b)]
    short, full = sorted(words, key=lambda name: sum(map(len, name)))
    return len(short) == len(full) and all(map(str.startswith, full, short))


def _same_venue(fields: dict, record: dict) -> bool:
    """Do the reference and the record name the same journal?"""
    journal, registered = fields.get("journal"), record.get("journal")
    return bool(
        journal
        and registered
        and (same_journal(journal, registered) or _abbreviates(journal, registered))
    )


def _compare(fields: dict, text: str, record: dict) -> tuple[list, list, float | None]:
    """Compare a parsed reference with a record: ``(hard_issues, warnings, title_score)``."""
    retraction = _retraction(record)
    hard: list[str] = [retraction] if retraction else []
    warn: list[str] = [
        f"expression of concern registered: see https://doi.org/{update['doi']}"
        for update in record.get("updated_by") or []
        if update["type"] == "expression_of_concern"
    ]
    registered_title = record.get("title") or ""
    if record.get("subtitle") and _norm_title(record["subtitle"]) not in _norm_title(
        registered_title
    ):
        registered_title = f"{registered_title}: {record['subtitle']}"

    text_norm = _norm_title(remove_identifiers(text))
    score, verdict = _compare_title(fields, text_norm, record)
    if verdict == "mismatch":
        hard.append(
            f"title differs from Crossref record (similarity {score:.2f}): '{registered_title}'"
        )
    elif verdict == "partial":
        warn.append(
            f"title only partly matches the Crossref record (similarity {score:.2f}): "
            f"'{registered_title}'"
        )

    author_hard, author_warn = _compare_first_author(fields, text, record)
    hard += author_hard
    warn += author_warn

    ref_year = int(fields["year"][:4]) if fields.get("year") else extract_year(text)
    years = [y for y in record.get("years") or [record.get("year")] if y]
    if ref_year and years and ref_year not in years:
        closest = min(years, key=lambda y: (abs(y - ref_year), y))
        if abs(closest - ref_year) == 1:
            warn.append(f"year {ref_year} != {closest} (within one year: online vs issue date)")
        else:
            hard.append(f"year {ref_year} != {closest}")

    journal, rec_journal = fields.get("journal"), record.get("journal")
    if journal and rec_journal and record.get("type") in _JOURNAL_TYPES:
        if not _same_venue(fields, record):
            warn.append(f"journal '{journal}' != '{rec_journal}'")

    ref_volume, rec_volume = fields.get("volume"), record.get("volume")
    if ref_volume and rec_volume and _norm_volume(ref_volume) != _norm_volume(rec_volume):
        hard.append(f"volume {ref_volume} != {rec_volume}")

    ref_page = _first_page(fields.get("pages"))
    candidates = {_first_page(record.get("pages")), _first_page(record.get("article_number"))}
    candidates.discard(None)
    if ref_page and candidates and ref_page not in candidates:
        hard.append(f"pages {fields.get('pages')} != {record.get('pages')}")
    return hard, warn, (round(score, 3) if score is not None else None)


def _search_query(text: str) -> str:
    return " ".join(remove_identifiers(strip_numbering(text)).split())[:300]


def _suggest(text: str, fields: dict, *, online: bool, fetch, cache):
    """Best Crossref bibliographic match for *text*: ``(suggestion | None, issue | None)``."""
    query = _search_query(text)
    if not query:
        return None, None
    if online:
        try:
            candidates = crossref_search(query, rows=SUGGESTION_ROWS, fetch=fetch, cache=cache)
        except CrossrefUnavailable as exc:
            return None, f"Crossref search failed: {exc}"
    else:
        entry = _cache_get(
            cache, CrossrefCache.search_key(query, SUGGESTION_ROWS), allow_stale=True
        )
        candidates = list(entry["data"] or []) if entry and entry["found"] else []
    text_norm = _norm_title(remove_identifiers(text))
    ref_authors = fields.get("authors_list") if fields.get("_parsed") else None
    ref_year = extract_year(text)
    best = None
    for rank, cand in enumerate(candidates):
        if not cand.get("doi") or not cand.get("title") or _retraction(cand):
            continue
        score, verdict = _compare_title(fields, text_norm, cand)
        details = cand.get("author_details") or []
        comparable = bool(ref_authors and details)
        author_ok = comparable and _author_matches(ref_authors[0], details[0]) == "match"
        same_venue = _same_venue(fields, cand)
        years = cand.get("years") or []
        year_ok = not ref_year or not years or min(abs(y - ref_year) for y in years) <= 1
        good = (verdict == "match" and (author_ok or not comparable)) or (
            verdict == "partial" and author_ok and year_ok
        )
        if not good:
            continue
        key = (verdict == "match", author_ok, same_venue, score or 0.0, -rank)
        if best is None or key > best[0]:
            best = (key, cand, score)
    if best is None:
        return None, None
    _key, cand, score = best
    suggestion = {
        "doi": cand["doi"],
        "title": cand.get("title"),
        "score": cand.get("score"),
        "similarity": round(score, 3) if score is not None else None,
        "first_author": cand.get("first_author_family"),
        "year": cand.get("year"),
        "journal": cand.get("journal"),
    }
    issue = f"possible Crossref match: https://doi.org/{cand['doi']} - '{cand.get('title')}'"
    return suggestion, issue


def verify_reference(
    reference: str,
    index: int = 1,
    *,
    online: bool = True,
    fetch: Fetch | None = None,
    cache=None,
    search_missing: bool = True,
) -> dict:
    """Check one reference string against its registered DOI metadata.

    Returns a dict with ``index``, ``reference``, ``doi`` (bare DOI or
    ``None``), ``status`` (one of :data:`STATUSES`), ``issues`` (readable
    strings; a ``verified`` result may still carry warnings), ``record`` (the
    normalised Crossref record or ``None``), ``score`` (title similarity or
    ``None``) and ``suggestion`` (``{doi, title, score, similarity, ...}`` --
    the best Crossref match for a reference without a DOI, or whose DOI does
    not exist or belongs to another title, or ``None``).

    Matching rules: the title must reach :data:`TITLE_VERIFIED` similarity
    (or be a word-boundary prefix of the registered title, i.e. a subtitle
    was dropped or added); between :data:`TITLE_MISMATCH` and that it is
    accepted with a warning; below it is a mismatch.  The first author's
    family name must match the registered first author (case and accent
    insensitive).  The year may differ by one (online-first vs issue year,
    reported as a warning).  A different volume or first page is a mismatch.
    A work that Crossref marks as retracted or withdrawn, and a retraction
    notice, is a mismatch.  A different journal or first initial, co-authors
    missing on either side, an expression of concern and the published version
    of a preprint are reported as warnings.  When Crossref lists no authors
    (ACI journals), OpenAlex's list is used: no common author is a mismatch and
    a partly different list a warning.  Where nobody lists authors (committee
    papers), a warning asks for a check by hand.

    With ``online=False`` nothing is fetched: the result is ``skipped`` unless
    *cache* holds an answer for the DOI.  Network failures give ``error``,
    never ``not_found``.
    """
    text = "" if reference is None else str(reference).strip()
    result = {
        "index": index,
        "reference": text,
        "doi": None,
        "status": "no_doi",
        "issues": [],
        "record": None,
        "score": None,
        "suggestion": None,
    }
    fields = _parse_ref(text)
    raw_doi = extract_doi(text)
    doi = None
    if raw_doi:
        try:
            doi = normalize_doi(raw_doi)
        except ValueError:
            doi = None
    result["doi"] = doi

    if doi is None:
        result["issues"].append("no DOI in reference")
        if search_missing and text:
            suggestion, note = _suggest(text, fields, online=online, fetch=fetch, cache=cache)
            result["suggestion"] = suggestion
            if note:
                result["issues"].append(note)
        return result

    try:
        record, state = _resolve(doi, online=online, fetch=fetch, cache=cache)
    except CrossrefUnavailable as exc:
        result["status"] = "error"
        result["issues"].append(f"Crossref lookup failed: {exc}")
        return result

    if state == "skipped":
        result["status"] = "skipped"
        result["issues"].append("offline: DOI not checked (no cached Crossref answer)")
        return result
    if state == "not_found":
        result["status"] = "not_found"
        result["issues"].append(f"DOI {doi} is not registered (Crossref and doi.org: not found)")
        if search_missing:
            suggestion, note = _suggest(text, fields, online=online, fetch=fetch, cache=cache)
            result["suggestion"] = suggestion
            if note:
                result["issues"].append(note)
        return result

    result["record"] = record
    if not record.get("title") and not record.get("author_details"):
        result["status"] = "error"
        result["issues"].append(
            f"DOI {doi} resolves, but neither Crossref nor doi.org serves its metadata "
            "(e.g. Techno-Press DOIs after 2017); check the reference manually"
        )
        return result
    hard, warn, score = _compare(fields, text, record)
    result["score"] = score
    result["status"] = "mismatch" if hard else "verified"
    result["issues"] = hard + warn
    if record.get("authors_error") and not hard:
        result["status"] = "error"
        result["issues"] = [
            f"Crossref lists no authors and OpenAlex failed ({record['authors_error']}); run again"
        ]
    if online and search_missing and _is_preprint(record):
        published = _published_version(doi, record, fetch=fetch, cache=cache)
        if published:
            result["issues"].append(
                f"published version: https://doi.org/{published['doi']} "
                f"({published.get('journal')}, {published.get('year')}); read it before citing it"
            )
    if hard and search_missing and score is not None and score < TITLE_MISMATCH:
        suggestion, note = _suggest(text, fields, online=online, fetch=fetch, cache=cache)
        if suggestion and suggestion["doi"].lower() != doi.lower():
            result["suggestion"] = suggestion
            result["issues"].append(note)
    return result


def _is_preprint(record: dict) -> bool:
    doi = str(record.get("doi")).lower()
    return record.get("type") == "posted-content" or doi.startswith("10.48550/arxiv.")


def _make_cache(cache_dir, fetch):
    if cache_dir is False:
        return _MemoryCache()
    if cache_dir is None:
        return CrossrefCache() if fetch is None else _MemoryCache()
    if hasattr(cache_dir, "get") and hasattr(cache_dir, "set"):
        return cache_dir
    return CrossrefCache(cache_dir)


def verify_references(
    references,
    *,
    online: bool = True,
    cache_dir=None,
    fetch: Fetch | None = None,
    search_missing: bool = True,
    delay: float = 0.0,
) -> dict:
    """Verify every reference (see :func:`verify_reference`).

    *references* is a list (``None``/blank entries are skipped but keep their
    position, so ``index`` is the 1-based position in the list as written) or
    a newline-separated string (``index`` counts the non-blank lines).

    *cache_dir*: a directory or ``.json`` file for :class:`CrossrefCache`, a
    cache object, ``False`` for no on-disk cache, or ``None`` for the default
    cache directory (used only with the built-in network fetcher; with an
    injected *fetch* an in-memory cache is used).  *delay* adds a pause
    between network requests.  After :data:`MAX_CONSECUTIVE_FAILURES`
    consecutive failed requests the remaining references are checked from
    unexpired cache entries only and otherwise reported as ``error``.

    Returns ``{"results": [...], "counts": {status: n}, "ok": bool,
    "online": bool, "summary": str}``; ``ok`` is True only when every result
    is ``verified``.
    """
    cache = _make_cache(cache_dir, fetch)
    fetcher = _Fetcher(fetch, delay)
    results = []
    if online:
        listed = [extract_doi(ref) for _position, ref in _indexed_references(references)]
        _prefetch([doi for doi in listed if doi], fetch=fetcher, cache=cache)
    for position, ref in _indexed_references(references):
        index = position + 1
        if online and fetcher.failures >= MAX_CONSECUTIVE_FAILURES:
            res = verify_reference(ref, index, online=False, cache=cache, search_missing=False)
            expired = res["doi"] and _cache_get(cache, CrossrefCache.doi_key(res["doi"])) is None
            if res["status"] == "skipped" or expired:
                res["status"] = "error"
                res["issues"] = [
                    "not checked: Crossref unavailable "
                    f"({fetcher.failures} failed requests in a row)"
                ]
        else:
            res = verify_reference(
                ref,
                index,
                online=online,
                fetch=fetcher,
                cache=cache,
                search_missing=search_missing,
            )
        results.append(res)
    counts = dict.fromkeys(STATUSES, 0)
    for res in results:
        counts[res["status"]] += 1
    summary = ", ".join(f"{n} {status}" for status, n in counts.items() if n) or "no references"
    return {
        "results": results,
        "counts": counts,
        "ok": all(r["status"] == "verified" for r in results),
        "online": bool(online),
        "summary": summary,
    }


_CONTAINER_TYPES = {
    "book-chapter",
    "book-part",
    "book-section",
    "proceedings-article",
    "reference-entry",
}
_BOOK_TYPES = {"book", "edited-book", "monograph", "reference-book", "book-set", "book-series"}


def _record_fields(record: dict) -> dict:
    """Build the field dict the citation_converter renderers expect."""
    details = record.get("author_details")
    if details is None:
        details = []
        for label in record.get("authors") or []:
            family, _sep, given = str(label).partition(", ")
            details.append({"family": family, "given": given} if given else {"literal": family})
    rtype = record.get("type") or ""
    edited = not details and rtype in _BOOK_TYPES and bool(record.get("editor_details"))
    if edited:
        details = record["editor_details"]
    elif not details and record.get("publisher") and rtype not in _JOURNAL_TYPES:
        details = [{"literal": record["publisher"]}]
    authors_list = []
    for author in details[:_MAX_FORMATTED_AUTHORS]:
        if "literal" in author:
            authors_list.append({"literal": author["literal"]})
        elif _has_hangul(author["family"]) or _has_hangul(author.get("given", "")):
            authors_list.append({"literal": author["family"] + author.get("given", "")})
        else:
            authors_list.append(
                {"given": _initials(author.get("given") or ""), "family": author["family"]}
            )
    if edited and "family" in authors_list[-1]:
        authors_list[-1]["suffix"] = "(Eds.)" if len(authors_list) > 1 else "(Ed.)"
    title = record.get("title") or ""
    subtitle = record.get("subtitle") or ""
    if subtitle and _norm_title(subtitle) not in _norm_title(title):
        title = f"{title}: {subtitle}"
    fields = {
        "raw": "",
        "clean": "",
        "_parsed": True,
        "authors": ", ".join(
            a.get("literal") or f"{a['given']} {a['family']}".strip() for a in authors_list
        ),
        "authors_list": authors_list,
        "et_al": len(details) > _MAX_FORMATTED_AUTHORS,
        "title": title,
    }
    if record.get("year"):
        fields["year"] = str(record["year"])
    if record.get("month"):
        fields["month"] = record["month"]
    if record.get("doi"):
        fields["doi"] = "https://doi.org/" + record["doi"]
    journal = record.get("journal")
    pages = (record.get("pages") or "").replace("\u2013", "-")
    if journal and rtype not in _CONTAINER_TYPES and rtype not in _BOOK_TYPES:
        fields["journal"] = journal
        for key in ("volume", "issue"):
            if record.get(key):
                fields[key] = record[key]
        if pages:
            fields["pages"] = pages
    else:
        rest = []
        if journal and rtype in _CONTAINER_TYPES:
            rest.append(f"in: {journal}")
        if record.get("publisher"):
            rest.append(record["publisher"])
        if pages:
            rest.append(f"pp. {pages}")
        if rest:
            fields["rest"] = ", ".join(rest)
    return fields


def _record_gaps(record: dict) -> list[str]:
    """What a journal article's record leaves to the author to check or to add."""
    if record.get("type") not in _JOURNAL_TYPES or _is_preprint(record):
        return []
    gaps = []
    if record.get("authors_from"):
        gaps.append("authors taken from OpenAlex, Crossref lists none; compare them with the paper")
    elif not record.get("author_details"):
        gaps.append("no authors registered; add them by hand")
    if not record.get("pages"):
        gaps.append("no pages registered; add them by hand")
    return gaps


def format_record(record: dict, *, style: str = "numbered", index: int = 1) -> str:
    """Render a normalised record as a reference string.

    *style* is ``numbered`` (``[1] F. Bre, ..., Energy and Buildings 158
    (2018) 1429-1441. https://doi.org/...``), ``author_date`` or ``apa``
    (aliases of :func:`utils.citation_converter.convert_style` are accepted),
    or a journal key / renderer name (``"asce_jse"``, ``"elsevier_vancouver"``)
    for that journal's exact format.  The output is exactly what the citation
    converter produces.
    """
    key = _STYLE_ALIASES.get(str(style).strip().lower())
    renderers = {"numbered": _to_numbered, "author_date": _to_author_date, "apa": _to_apa}
    if key in renderers:
        return renderers[key](_record_fields(record), index)
    spec = _journal_style(style)
    return render(record_reference(record, spec), spec, index)


def record_reference(record: dict, spec: StyleSpec) -> Reference:
    """The :class:`Reference` of a normalised record for a journal style."""
    ref = reference_from_fields(_record_fields(record))
    if spec.renderer not in ("nlm", "jkibc"):
        ref.month = ""
    return ref


def _journal_style(style):
    """The journal :class:`StyleSpec` named by *style*; ``ValueError`` when unknown."""
    try:
        return style_for_journal(str(style).strip())
    except UnknownJournalError as exc:
        raise ValueError(
            f"Unknown style '{style}'. Choose: ['numbered', 'author_date', 'apa'] or a journal key"
        ) from exc


def reference_from_doi(
    doi: str,
    *,
    style: str = "numbered",
    index: int = 1,
    fetch: Fetch | None = None,
    cache=None,
) -> str:
    """Fetch *doi* from Crossref (else doi.org) and format it as a reference with its link.

    *style*: ``numbered``, ``author_date`` or ``apa``; *index* is the list
    number used by the numbered style.  What the registered record leaves out
    (authors, pages) is named in a :class:`ReferenceWarning`.  Raises :class:`DOINotFound` (a
    :class:`LookupError`) when Crossref does not know the DOI,
    :class:`CrossrefUnavailable` when Crossref cannot be reached,
    :class:`InvalidDOI` (both a :class:`ValueError` and a :class:`LookupError`)
    for a malformed DOI and :class:`ValueError` for an unknown style.
    """
    key = _STYLE_ALIASES.get(str(style).strip().lower())
    if key is None:
        _journal_style(style)
        key = style
    bare = normalize_doi(doi)
    record, _ = _resolve(bare, online=True, fetch=fetch, cache=cache)
    if record is None or not (record.get("title") or record["source"] == "crossref"):
        raise DOINotFound(
            f"DOI {bare} is not registered with Crossref"
            + (" (doi.org serves no metadata for it)" if record is not None else "")
        )
    gaps = _record_gaps(record)
    if gaps:
        warnings.warn(f"{bare}: {'; '.join(gaps)}", ReferenceWarning, stacklevel=2)
    return format_record(record, style=key, index=index)
