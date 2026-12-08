"""Generate or improve paper abstracts from body content.

Extracts key information from each section to compose a structured abstract
following the standard pattern: purpose, methods, results, conclusions.

* Sections are found with the same heading classifier as ``check_paper()``
  (``utils.quality_checker.classify_heading``), so numbered, combined and Korean
  headings ("1. 서론", "2. 연구 방법", "3. 결과 및 고찰", "4. 결론") work.
* Each part gets a share of the word budget (purpose 25 %, methods 25 %, results
  35 %, conclusions 15 %); a quantitative result sentence is chosen first, so
  long purpose/method sentences cannot crowd out the results.
* In-text citations (``[7]``, ``(Kim et al., 2020)``) and figure/table lead-ins
  ("As shown in Fig. 4, ...", "(Table 2)") are removed; sentences that still
  depend on them ("Bre et al. reported ...", "Table 3 summarizes ...") or that
  only make sense after the previous paragraph ("This study addresses these
  gaps ...") are skipped or used only as a last resort.
* The word limit comes from ``max_words``, else from the journal guideline
  (``journal_key`` -> ``manuscript_structure.abstract_word_limit``), else 250.
  Words are whitespace-separated tokens, as in ``check_paper()``; for Korean
  this is the eojeol (어절) count.
"""

import re
import warnings

from utils.paper_analytics import split_sentences
from utils.quality_checker import classify_heading

DEFAULT_MAX_WORDS = 250

#: Share of the word budget reserved for each abstract part.
PART_BUDGETS = {"purpose": 0.25, "method": 0.25, "results": 0.35, "conclusion": 0.15}
_PART_ORDER = ("purpose", "method", "results", "conclusion")
#: Order in which parts claim their budget (results first: an abstract without
#: results is the worst failure) and in which spare words are filled.
_PICK_ORDER = ("results", "purpose", "method", "conclusion")
_FILL_ORDER = ("results", "method", "purpose", "conclusion")
#: Maximum number of sentences per part.
_PART_CAP = {"purpose": 2, "method": 3, "results": 4, "conclusion": 2}

#: Body-section categories (``classify_heading``) feeding each part, in order of
#: preference.
_PART_CATEGORIES = {
    "purpose": ("introduction",),
    "method": ("methodology", "theory"),
    "results": ("results", "discussion"),
    "conclusion": ("conclusions",),
}

# Section headings (upper-cased substrings) searched for each abstract part, in
# order of preference.  Kept as a fallback for headings ``classify_heading``
# does not recognise.
_PURPOSE_HEADINGS = ("INTRODUCTION",)
_METHOD_HEADINGS = (
    "METHOD",
    "EXPERIMENTAL PROGRAM",
    "EXPERIMENTAL SETUP",
    "EXPERIMENTAL PROCEDURE",
    "NUMERICAL MODEL",
    "FINITE ELEMENT MODEL",
    "MATERIALS AND",
)
_RESULT_HEADINGS = ("RESULT", "PARAMETRIC STUDY", "DISCUSSION")
_CONCLUSION_HEADINGS = ("CONCLUSION",)
_PART_HEADINGS = {
    "purpose": _PURPOSE_HEADINGS,
    "method": _METHOD_HEADINGS,
    "results": _RESULT_HEADINGS,
    "conclusion": _CONCLUSION_HEADINGS,
}

_HANGUL_RE = re.compile(r"[가-힣]")

# Word-boundary patterns, so that e.g. "claim" does not match "aim" and
# "foundation" does not match "found".  Korean alternatives are included.
_PURPOSE_STRONG_RE = re.compile(
    r"\b(?:this|the current)\s+(?:study|paper|work|research|article)\b"
    r"|\bthe present\b|\bwe\s+(?:propose|present|develop|investigate)\b"
    r"|본\s*(?:연구|논문)|이\s*연구에서는",
    re.IGNORECASE,
)
_PURPOSE_WEAK_RE = re.compile(
    r"\b(?:objectives?|aims?|aimed|purpose|address(?:es)?)\b|목적|목표|제안(?:한다|하였다|하고자)",
    re.IGNORECASE,
)
_METHOD_SENTENCE_RE = re.compile(
    r"\b(?:model|method|approach|framework|algorithm|trained|compared|cross-validation)"
    r"|모델|방법|기법|알고리즘|학습|교차\s*검증|실험|해석|시뮬레이션|비교",
    re.IGNORECASE,
)
_RESULT_NUMBER_RE = re.compile(r"\d+\.\d+|\d+(?:\.\d+)?\s*(?:%|percent\b)", re.IGNORECASE)
_RESULT_CUE_RE = re.compile(
    r"\b(?:achiev|reduc|improv|outperform|increas|decreas|lowest|highest|accura|r-squared"
    r"|rmse|mae|r2\b|error|exceed|was\b|were\b)|r²"
    r"|나타났|감소|향상|증가|달성|우수|정확도|결정계수|오차|확인",
    re.IGNORECASE,
)
_CONCLUSION_CUE_RE = re.compile(
    r"\b(?:conclud|effective|recommend|practical|useful|provides?|demonstrat|enabl|can\b"
    r"|could\b|suitable|implication|potential|contribut)"
    r"|유용|효과|실무|기여|의의|활용|가능|시사|대체",
    re.IGNORECASE,
)
_FUTURE_WORK_RE = re.compile(
    r"\b(?:future|further (?:work|research|stud)|should be|should\b|next step)|향후|추후",
    re.IGNORECASE,
)

_HAS_PURPOSE_RE = re.compile(
    r"\b(?:this study|this paper|this work|we present|we propose)\b"
    r"|본\s*(?:연구|논문)|이\s*연구|목적|목표|제안",
    re.IGNORECASE,
)
_HAS_METHOD_RE = re.compile(
    r"\b(?:method|approach|model|framework|technique|algorithm)"
    r"|모델|방법|기법|알고리즘|해석|실험|학습|검증|시뮬레이션",
    re.IGNORECASE,
)
_HAS_RESULTS_RE = re.compile(
    r"\b(?:result|found\b|achieved|show|demonstrate|accuracy|r-squared|rmse\b|mae\b|r2\b"
    r"|outperform)|r²|결과|나타났|감소|향상|증가|정확도|결정계수|오차|달성|확인",
    re.IGNORECASE,
)
_HAS_CONCLUSION_RE = re.compile(
    r"\b(?:conclud|significant|effective|practical|implication|potential|recommend|useful"
    r"|suitable|enabl|provides?\b)"
    r"|결론|유용|효과|실무|기여|의의|활용|시사|가능성",
    re.IGNORECASE,
)

# ── Citation / cross-reference clean-up ──────────────────────────────────────

_REF_WORD = r"(?:Figs?\.|Figures?|Tables?|Eqs?\.|Equations?|Sections?|Appendix|그림|표|식)"
_NUMERIC_CITATION_RE = re.compile(r"\s*\[\d+(?:\s*[-–,]\s*\d+)*\]")
_AUTHOR_YEAR_RE = re.compile(
    r"\s*\((?:e\.g\.,?\s*|see\s+|cf\.\s*)?[A-ZÀ-ɏ][\w'’\-]+"
    r"(?:\s+(?:et al\.|and|&)(?:\s+[A-Z][\w'’\-]+)?)?,?\s+(?:19|20)\d{2}[a-z]?"
    r"(?:\s*;\s*[^()]*?)?\)"
)
_PAREN_REF_RE = re.compile(r"\s*\((?:see\s+|cf\.\s*)?" + _REF_WORD + r"\s*[^()]*\)", re.IGNORECASE)
_LEADING_REF_RE = re.compile(
    r"^(?:as\s+(?:shown|illustrated|seen|listed|summari[sz]ed|presented|reported|indicated"
    r"|depicted|given|plotted|shown)\s+in\s+"
    + _REF_WORD
    + r"[^,]*,\s*"
    + r"|(?:그림|표)\s*\d+[^\s,]*\s*(?:에서\s*(?:보듯이|보는\s*바와\s*같이|알\s*수\s*있듯이)"
    r"|와\s*같이|과\s*같이)\s*,?\s*)",
    re.IGNORECASE,
)
#: References that cannot be removed without breaking the sentence.
_REMAINING_REF_RE = re.compile(
    r"\b(?:Figs?\.|Figures?|Tables?|Eqs?\.|Equations?|Sections?)\s*\(?\d"
    r"|\bet al\.|\[\d|(?:그림|표|식)\s*\(?\d",
    re.IGNORECASE,
)
#: Sentences that lean on the previous paragraph ("these gaps", "this limitation").
_ANAPHORA_RE = re.compile(
    r"^(?:these|those|such)\b|\b(?:these|those)\s+\w+"
    r"|\b(?:these|those|such|this|that)\s+(?:gaps?|issues?|limitations?|problems?"
    r"|shortcomings?|challenges?|questions?|purpose|need)\b"
    r"|\b(?:described|mentioned|discussed|explained|defined)\s+(?:above|below|earlier"
    r"|previously)\b|\bfollowing\s+(?:sub)?sections?\b|\bas follows\b"
    r"|^(?:이러한|이와\s*같은|이에|이를)",
    re.IGNORECASE,
)
_METHOD_STRONG_RE = re.compile(
    r"\b(?:trained|compared|cross-validation|evaluated|calibrated|tested|simulated"
    r"|(?:was|were)\s+(?:used|generated|computed|developed|modell?ed|analy[sz]ed))\b"
    r"|학습|비교|교차\s*검증|평가|실험을|해석을",
    re.IGNORECASE,
)


class AbstractWarning(UserWarning):
    """The paper has no section an abstract can be built from."""


def resolve_word_limit(max_words=None, journal_key=None) -> int:
    """``max_words`` if given, else the journal's ``abstract_word_limit``, else 250."""
    if max_words is not None:
        return max_words
    if journal_key:
        from utils.guidelines import load_guideline

        limit = (load_guideline(journal_key).get("manuscript_structure") or {}).get(
            "abstract_word_limit"
        )
        if isinstance(limit, int) and limit > 0:
            return limit
    return DEFAULT_MAX_WORDS


def generate_abstract(
    paper_content: dict, max_words: int | None = None, journal_key: str | None = None
) -> str:
    """Generate an abstract from paper body sections.

    Picks whole, self-contained sentences for purpose, methods, results (at least
    one quantitative sentence when the paper has one) and conclusions within a
    per-part word budget, strips in-text citations and figure/table references,
    and never exceeds the word limit.

    Parameters
    ----------
    paper_content : dict
        Paper content with sections (English or Korean headings).
    max_words : int, optional
        Maximum word count.  Defaults to the journal's ``abstract_word_limit``
        when ``journal_key`` is given, else 250.
    journal_key : str, optional
        Journal whose guideline sets the word limit.

    Returns
    -------
    str
        Generated abstract text ("" with an :class:`AbstractWarning` when no
        usable section is found).
    """
    limit = resolve_word_limit(max_words, journal_key)
    candidates = _part_candidates(paper_content)
    if not any(candidates.values()):
        sections = (paper_content or {}).get("sections") or []
        if any(
            isinstance(s, dict) and (s.get("content") or s.get("subsections")) for s in sections
        ):
            warnings.warn(
                "No Introduction/Methods/Results/Conclusions section with usable sentences "
                "was found; the generated abstract is empty.",
                AbstractWarning,
                stacklevel=2,
            )
        return ""
    return _compose(candidates, limit)


def improve_abstract(
    abstract: str,
    paper_content: dict,
    max_words: int | None = None,
    journal_key: str | None = None,
) -> dict:
    """Analyze and suggest improvements for an existing abstract.

    Returns dict with 'score', 'word_count', 'suggestions', the 'has_*' flags
    and 'improved': a revised abstract (missing components added from the
    paper body, trimmed to ``max_words`` at sentence boundaries), or ``None``
    when no automatic improvement is possible.  English and Korean cue words
    are recognised.  ``max_words`` defaults to the journal limit
    (``journal_key``), else 250.
    """
    max_words = resolve_word_limit(max_words, journal_key)
    abstract = abstract or ""
    suggestions = []
    words = abstract.split()
    sentences = split_sentences(abstract)

    # Length check (the lower target scales down for journals with short limits)
    target_min = min(150, round(max_words * 0.6))
    if len(words) < min(100, target_min):
        suggestions.append(
            f"Abstract is short ({len(words)} words). Aim for {target_min}-{max_words} words."
        )
    elif len(words) > max_words:
        suggestions.append(
            f"Abstract exceeds limit ({len(words)}/{max_words} words). Trim unnecessary details."
        )

    # Structure check
    has_purpose = bool(_HAS_PURPOSE_RE.search(abstract))
    has_method = bool(_HAS_METHOD_RE.search(abstract))
    has_results = bool(_HAS_RESULTS_RE.search(abstract))
    has_conclusion = bool(_HAS_CONCLUSION_RE.search(abstract))

    if not has_purpose:
        suggestions.append(
            "Missing purpose statement. Start with 'This study...' or 'This paper...'"
        )
    if not has_method:
        suggestions.append("Missing methodology description. Mention the approach/models used.")
    if not has_results:
        suggestions.append(
            "Missing quantitative results. Include key metrics (R², accuracy, etc.)."
        )
    if not has_conclusion:
        suggestions.append("Missing conclusion/significance statement.")

    # Specificity check
    numbers = re.findall(r"\d+\.?\d*", abstract)
    if len(numbers) < 2:
        suggestions.append(
            "Add more specific quantitative results (numbers, percentages, metrics)."
        )
    if _REMAINING_REF_RE.search(abstract) or _NUMERIC_CITATION_RE.search(abstract):
        suggestions.append(
            "Remove citations and figure/table references; an abstract must stand alone."
        )

    score = 100 - len(suggestions) * 15
    score = max(score, 0)

    # Build an improved version: add missing parts from the body, then trim.
    candidates = _part_candidates(paper_content)
    revised = list(sentences)

    def first(part):
        return candidates[part][:1]

    if not has_purpose:
        revised = first("purpose") + revised
    if not has_method:
        revised += first("method")
    if not has_results:
        revised += first("results")
    if not has_conclusion:
        revised += first("conclusion")
    improved = _fit_to_word_limit(_dedupe(revised), max_words)
    if not improved or improved == " ".join(sentences):
        improved = None

    return {
        "score": score,
        "word_count": len(words),
        "suggestions": suggestions,
        "has_purpose": has_purpose,
        "has_method": has_method,
        "has_results": has_results,
        "has_conclusion": has_conclusion,
        "improved": improved,
    }


# ── Candidate selection ──────────────────────────────────────────────────────


def _part_candidates(paper_content: dict) -> dict:
    """``{part: [clean sentence, ...]}`` in order of preference."""
    sections = [s for s in (paper_content or {}).get("sections") or [] if isinstance(s, dict)]
    found = {part: _section_for(sections, part) for part in _PART_ORDER}

    intro = _clean_all(found["purpose"])
    # The Conclusions usually restate the aim ("This study developed ...").
    restated = [s for s in _clean_all(found["conclusion"]) if _PURPOSE_STRONG_RE.search(s)]
    purpose = [s for s in intro if _purpose_rank(s, 0) < 2]
    if not purpose and not restated:
        # Fallback: the last Introduction sentence often states the objective.
        purpose = intro[-1:]
    # Stable sort: strong intro cues, restated aim, then weak intro cues.
    purpose = _ranked(purpose + restated, _purpose_rank)
    method = [s for s in _clean_all(found["method"]) if _METHOD_SENTENCE_RE.search(s)]
    if not method:
        method = _clean_all(found["method"])[:1]
    method = _ranked(method, lambda s, i: 0 if _METHOD_STRONG_RE.search(s) else 1)

    result_pool = _clean_all(found["results"]) + [
        s for s in _clean_all(found["conclusion"]) if _RESULT_NUMBER_RE.search(s)
    ]
    results = [s for s in result_pool if _RESULT_NUMBER_RE.search(s)]
    if not results:
        results = _clean_all(found["results"])[:1]
    results = _ranked(results, _result_rank)

    conclusion_pool = [s for s in _clean_all(found["conclusion"]) if s not in results]
    conclusion = [
        s for s in conclusion_pool if _CONCLUSION_CUE_RE.search(s) and not _FUTURE_WORK_RE.search(s)
    ]
    if not conclusion:
        conclusion = [s for s in conclusion_pool if not _FUTURE_WORK_RE.search(s)][:1]
    conclusion = _ranked(conclusion, lambda s, i: 0)

    parts = {"purpose": purpose, "method": method, "results": results, "conclusion": conclusion}
    # Each sentence is used for one part only (first part in abstract order wins).
    seen = set()
    for part in _PART_ORDER:
        parts[part] = [s for s in _dedupe(parts[part]) if not (s in seen or seen.add(s))]
    return parts


def _section_for(sections: list, part: str):
    for category in _PART_CATEGORIES[part]:
        for s in sections:
            if category in classify_heading(s.get("heading")):
                return s
    return _find_section(sections, _PART_HEADINGS[part])


def _clean_all(section) -> list:
    if not section:
        return []
    cleaned = []
    for sentence in _get_sentences(_get_text(section)):
        s = clean_sentence(sentence)
        if s:
            cleaned.append(s)
    return cleaned


def clean_sentence(sentence: str) -> str:
    """Remove citations and figure/table lead-ins; "" if the sentence still needs them.

    ``"As shown in Fig. 4, RF achieved R2 = 0.95 [7]."`` -> ``"RF achieved R2 = 0.95."``;
    ``"Table 3 summarizes the errors."`` -> ``""``.  Sentences ending with a colon
    (the start of a list) are dropped too.
    """
    s = _NUMERIC_CITATION_RE.sub("", sentence)
    s = _AUTHOR_YEAR_RE.sub("", s)
    s = _PAREN_REF_RE.sub("", s)
    stripped = _LEADING_REF_RE.sub("", s, count=1)
    if stripped != s and stripped:
        stripped = stripped[0].upper() + stripped[1:]
    s = re.sub(r"\s+([.,;:!?])", r"\1", stripped).strip()
    if not s or s.endswith(":") or _REMAINING_REF_RE.search(s):
        return ""
    return s


def _ranked(sentences: list, rank) -> list:
    """Stable sort by ``rank(sentence, index)`` (lower first); anaphoric ones go last."""
    keyed = [(bool(_ANAPHORA_RE.search(s)), rank(s, i), i, s) for i, s in enumerate(sentences)]
    return [s for *_k, s in sorted(keyed)]


def _purpose_rank(sentence: str, index: int) -> int:
    if _PURPOSE_STRONG_RE.search(sentence):
        return 0
    if _PURPOSE_WEAK_RE.search(sentence):
        return 1
    return 2


def _result_rank(sentence: str, index: int) -> int:
    cue = 0 if _RESULT_CUE_RE.search(sentence) else 1
    numbers = min(len(_RESULT_NUMBER_RE.findall(sentence)), 2)
    return cue * 3 - numbers


def _compose(candidates: dict, max_words) -> str:
    """Choose sentences per part within their budget and join them in abstract order."""
    if max_words is None or max_words <= 0:
        return ""
    chosen = {part: [] for part in _PART_ORDER}
    used = 0

    def fits(sentence, limit):
        return _words(sentence) <= limit and used + _words(sentence) <= max_words

    for part in _PICK_ORDER:
        pool = [s for s in candidates[part] if not _ANAPHORA_RE.search(s)] or candidates[part]
        budget = PART_BUDGETS[part] * max_words
        # The best-ranked sentence may overrun its share a little.
        pick = pool[0] if pool and fits(pool[0], 1.6 * budget) else None
        if pick is None:
            pick = next((s for s in pool if fits(s, budget)), None)
        if pick is None and part == "results":
            pick = next((s for s in pool if fits(s, 0.5 * max_words)), None)
        if pick is None and part != "results":
            pick = next((s for s in pool if fits(s, max_words)), None)
        if pick is not None:
            chosen[part].append(pick)
            used += _words(pick)

    for part in _FILL_ORDER:
        for s in candidates[part]:
            if len(chosen[part]) >= _PART_CAP[part]:
                break
            if s in chosen[part] or _ANAPHORA_RE.search(s):
                continue
            if used + _words(s) <= max_words:
                chosen[part].append(s)
                used += _words(s)

    ordered = []
    for part in _PART_ORDER:
        rank = {s: i for i, s in enumerate(candidates[part])}
        ordered += sorted(chosen[part], key=rank.get)
    if ordered:
        return " ".join(ordered)
    first = next((candidates[p][0] for p in _PART_ORDER if candidates[p]), "")
    return _fit_to_word_limit([first], max_words) if first else ""


def _words(text: str) -> int:
    return len(text.split())


def _fit_to_word_limit(sentences: list, max_words: int) -> str:
    """Join whole sentences, in order, while the total stays within ``max_words``.

    Sentences that would overflow the limit are skipped (a later, shorter one
    may still fit).  If not even one sentence fits, the first is truncated to
    ``max_words`` words and marked with an ellipsis.
    """
    if max_words is None or max_words <= 0 or not sentences:
        return ""
    kept, count = [], 0
    for sentence in sentences:
        n = len(sentence.split())
        if count + n <= max_words:
            kept.append(sentence)
            count += n
    if kept:
        return " ".join(kept)
    head = sentences[0].split()[:max_words]
    return " ".join(head).rstrip(".,;:!?") + "..."


def _dedupe(sentences: list) -> list:
    seen, unique = set(), []
    for s in sentences:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def _find_section(sections: list, keyword):
    """Return the first section whose heading contains ``keyword``.

    ``keyword`` may be a string or a tuple of strings tried in order of
    preference (all sections are searched for the first keyword before the
    next keyword is tried).
    """
    keywords = (keyword,) if isinstance(keyword, str) else tuple(keyword)
    valid = [s for s in sections or [] if isinstance(s, dict)]
    for kw in keywords:
        for s in valid:
            if kw in str(s.get("heading") or "").upper():
                return s
    return None


def _get_text(section: dict) -> str:
    parts = [section.get("content") or ""]
    for sub in section.get("subsections") or []:
        if isinstance(sub, dict):
            parts.append(_get_text(sub))
    return "\n\n".join(p for p in parts if p)


def _get_sentences(text: str) -> list:
    """Split text into clean sentences (abbreviation/decimal aware, Korean too).

    Korean sentences are dense, so the minimum length is 8 characters for text
    containing Hangul and 21 otherwise.
    """
    out = []
    for s in split_sentences(text):
        minimum = 8 if _HANGUL_RE.search(s) else 21
        if len(s) >= minimum:
            out.append(s)
    return out
