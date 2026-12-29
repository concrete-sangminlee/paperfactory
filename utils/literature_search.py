"""Find real papers for a topic, or papers a reference list leaves out (OpenAlex + Crossref).

OpenAlex (CC0 data) supplies the candidates, their citation counts, abstracts and
citation links.  Crossref confirms every DOI, and each reference is rendered from the
registered record alone (OpenAlex only fills in authors that Crossref lacks).  A work
that Crossref does not know, whose title differs there or that is retracted is left out.

The topic, or the DOIs of a reference list, are sent to OpenAlex and Crossref; nothing
else is.  ``$OPENALEX_API_KEY`` (a free key) raises OpenAlex's daily budget.
"""

from __future__ import annotations

import collections
import datetime
import os
import urllib.parse

from utils.citation_converter import format_references
from utils.quality_checker import RECENT_YEARS
from utils.reference_model import parse_reference
from utils.reference_styles import style_for_journal
from utils.reference_utils import extract_doi, normalize_references
from utils.reference_verifier import (
    MAX_CONSECUTIVE_FAILURES,
    OPENALEX_API,
    TITLE_VERIFIED,
    CrossrefUnavailable,
    _Fetcher,
    _get,
    _make_cache,
    _prefetch,
    _resolve,
    _retraction,
    record_reference,
    title_similarity,
)

__all__ = ["MAX_RESULTS", "find_references", "missing_references"]

MAX_RESULTS = 50
_PAGE = 50
_WORK_TYPES = "article|review|conference-paper|book-chapter"
_SELECT = (
    "id,doi,title,publication_year,cited_by_count,referenced_works,abstract_inverted_index,"
    "primary_location,best_oa_location,is_retracted"
)
_RANK_CONSTANT = 60
_SAME_TITLE = 0.95


def _openalex(query: dict, fetch) -> list[dict]:
    """One page of OpenAlex works for *query*."""
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    query = {"per_page": _PAGE, "select": _SELECT, **query, **({"api_key": key} if key else {})}
    status, payload = _get(fetch, f"{OPENALEX_API}/works?{urllib.parse.urlencode(query)}")
    if status == 429:
        raise CrossrefUnavailable(
            "OpenAlex's free daily budget for this network is used up. Try again tomorrow, or set "
            "OPENALEX_API_KEY to a free key from https://openalex.org/settings/api-key"
        )
    if status != 200 or not isinstance(payload, dict):
        detail = payload.get("message") if isinstance(payload, dict) else ""
        raise CrossrefUnavailable(f"OpenAlex returned HTTP {status}. {detail or ''}".strip())
    return payload.get("results") or []


def _doi(work: dict) -> str:
    return (extract_doi(work.get("doi") or "") or "").lower()


def _fuse(*rankings: list[dict]) -> list[dict]:
    """Several result lists as one, best first (reciprocal rank fusion)."""
    score: collections.Counter = collections.Counter()
    works: dict[str, dict] = {}
    for ranking in rankings:
        for rank, work in enumerate(ranking, 1):
            score[work["id"]] += 1 / (_RANK_CONSTANT + rank)
            works[work["id"]] = {**works.get(work["id"], {}), **work}
    return [works[work_id] for work_id, _score in score.most_common()]


def _search(topic: str, since: int | None, fetch) -> list[dict]:
    """Keyword and semantic hits for *topic*, from the year *since* on."""
    kinds = f"type:{_WORK_TYPES}" + (f",publication_year:{since}-" if since else "")
    keyword = {"search": topic, "rerank": "true", "filter": f"{kinds},has_doi:true"}
    semantic = {"search.semantic": topic, "filter": kinds}
    return _fuse(_openalex(keyword, fetch), _openalex(semantic, fetch))


def _co_cited(works: list[dict], min_links: int, fetch) -> list[dict]:
    """The works that at least *min_links* of *works* cite, the most cited first."""
    links = collections.Counter(r for w in works for r in set(w.get("referenced_works") or []))
    top = [work_id for work_id, n in links.most_common(_PAGE) if n >= min_links]
    if not top:
        return []
    ids = "|".join(work_id.rsplit("/", 1)[-1] for work_id in top)
    found = _openalex({"filter": f"openalex:{ids},has_doi:true"}, fetch)
    found = [{**work, "links": links[work["id"]]} for work in found]
    return sorted(found, key=lambda w: (-w["links"], -(w.get("cited_by_count") or 0)))


def _abstract(work: dict) -> str:
    index = work.get("abstract_inverted_index") or {}
    return " ".join(w for _at, w in sorted((at, w) for w, spots in index.items() for at in spots))


class _Confirmed:
    """Candidates that Crossref confirms, without the ones in *listed* (parsed references)."""

    def __init__(self, listed, fetch, cache):
        self.rows: list[tuple[dict, dict]] = []
        self.left_out: collections.Counter = collections.Counter()
        self.fetch, self.cache = _Fetcher(fetch), cache
        self.seen = {ref.doi.lower() for ref in listed if ref.doi}
        self.titles = [ref.title for ref in listed if ref.title]

    def add(self, works: list[dict], total: int) -> None:
        """Take confirmed *works* in order until there are *total* rows."""
        works = [work for work in works if _doi(work) and _doi(work) not in self.seen]
        likely = works[: 2 * (total - len(self.rows))]
        _prefetch([_doi(work) for work in likely], fetch=self.fetch, cache=self.cache)
        for work in works:
            if len(self.rows) >= total:
                return
            if _doi(work) not in self.seen:
                self.seen.add(_doi(work))
                self._confirm(work)

    def _confirm(self, work: dict) -> None:
        source = (work.get("primary_location") or {}).get("source") or {}
        try:
            record = _resolve(_doi(work), online=True, fetch=self.fetch, cache=self.cache)[0] or {}
        except CrossrefUnavailable:
            if self.fetch.failures >= MAX_CONSECUTIVE_FAILURES:
                raise
            record = {}
        title = record.get("title") or ""
        if not title or not record.get("author_details"):
            reason = "without a usable Crossref record"
        elif work.get("is_retracted") or _retraction(record):
            reason = "retracted"
        elif source.get("is_suspected_hijacked"):
            reason = "from a hijacked journal"
        elif title_similarity(title, work.get("title") or "") < TITLE_VERIFIED:
            reason = "with another title at Crossref"
        elif any(title_similarity(title, other) >= _SAME_TITLE for other in self.titles):
            reason = "listed or found already"
        else:
            self.titles.append(title)
            self.rows.append((work, record))
            return
        self.left_out[reason] += 1


def _result(confirmed: _Confirmed, journal: str) -> dict:
    spec = style_for_journal(journal)
    refs = [record_reference(record, spec) for _work, record in confirmed.rows]
    texts, order = format_references(refs, journal, return_order=True)
    rendered = dict(zip(order, texts, strict=True))
    return {
        "references": texts,
        "reference_records": [refs[i].to_dict() for i in order],
        "found": [
            {
                "reference": rendered[i],
                "doi": record["doi"],
                "title": record["title"],
                "year": record["year"],
                "journal": record.get("journal"),
                "authors_from": record.get("authors_from", "Crossref"),
                "cited_by": work.get("cited_by_count"),
                "links": work.get("links", 0),
                "open_access": (work.get("best_oa_location") or {}).get("landing_page_url"),
                "abstract": _abstract(work),
            }
            for i, (work, record) in enumerate(confirmed.rows)
        ],
        "left_out": dict(confirmed.left_out),
    }


def find_references(topic: str, journal: str, *, limit: int = 25, fetch=None, cache=None) -> dict:
    """Up to *limit* papers on *topic* (in English), as references in the style of *journal*.

    Half come from the last :data:`~utils.quality_checker.RECENT_YEARS` years, the rest from
    all years and the works that the hits cite together.  Relevance to the topic is all the
    ranking says: read a paper before citing it.

    Returns ``references`` (in the journal's format and order), the matching
    ``reference_records``, ``found`` (one dict per paper in rank order: ``reference``,
    ``doi``, ``title``, ``year``, ``journal``, ``authors_from``, ``cited_by``, ``links`` --
    how many of the hits cite it --, ``open_access`` link and ``abstract``, both often
    missing) and ``left_out`` (reason -> number of candidates).  Raises
    :class:`~utils.reference_verifier.CrossrefUnavailable` when OpenAlex or Crossref cannot be
    used.
    """
    recent = _search(topic, datetime.date.today().year - RECENT_YEARS, fetch)
    every = _search(topic, None, fetch)
    hits = list({work["id"]: work for work in recent[:30] + every[:30]}.values())
    core = _co_cited(hits, max(3, len(hits) // 12), fetch)
    confirmed = _Confirmed([], fetch, _make_cache(cache, fetch))
    confirmed.add(recent, (limit + 1) // 2)
    confirmed.add(_fuse(every, core), limit)
    return _result(confirmed, journal)


def missing_references(
    references, journal: str, *, limit: int = 25, fetch=None, cache=None
) -> dict:
    """Papers that several entries of a reference list cite but the list leaves out.

    *references* are reference strings or DOIs.  A paper counts when three entries cite it
    (two in a list of fewer than ten).  The result is that of :func:`find_references`,
    with ``links`` as the number of listed papers that cite it.  It is a hint for the
    literature review, which old and very general works lead by construction.
    """
    listed = [parse_reference(ref) for ref in normalize_references(references)]
    dois = [ref.doi for ref in listed if ref.doi and not set(ref.doi) & {",", "|"}]
    seeds = []
    for start in range(0, len(dois), _PAGE):
        seeds += _openalex({"filter": f"doi:{'|'.join(dois[start : start + _PAGE])}"}, fetch)
    own = {work["id"] for work in seeds}
    core = _co_cited(seeds, 3 if len(seeds) >= 10 else min(len(seeds), 2), fetch)
    confirmed = _Confirmed(listed, fetch, _make_cache(cache, fetch))
    confirmed.add([work for work in core if work["id"] not in own], limit)
    return _result(confirmed, journal)
