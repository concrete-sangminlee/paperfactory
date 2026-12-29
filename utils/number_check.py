"""Do the numbers in the abstract, the text, the tables and the statistics agree?

:func:`check_numbers` reads the manuscript alone: it traces the numbers of the abstract,
highlights and conclusions to the body, compares results text with the table rows it names,
and recomputes p-values, percentage changes and shares.  :mod:`utils.table_check` tests the
arithmetic of the tables, and :mod:`utils.claim_evidence` compares claims with result files.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import namedtuple
from dataclasses import replace
from functools import lru_cache, partial

from utils.citation_check import (
    _FUNCTION_WORDS,
    _SENTENCE_END_RE,
    _text,
    body_parts,
    extract_table_references,
    numeric_matches,
    place_in,
)
from utils.quality_checker import classify_heading
from utils.table_check import (
    DASH,
    METRIC_RE,
    METRICS,
    SPLIT_RE,
    Printed,
    Report,
    Table,
    check_tables,
    cites,
    compare_p,
    encloses,
    plain,
    printed_numbers,
    read_tables,
)

_GAP = rf"[\s_{DASH}]"
_T = "\ue000-\uf8ff"
_N = "[\ue000-\uf8fe]\uf8ff*(?!\uf8ff)"

_NOT_A_RESULT_RE = re.compile(r"\s*(?:confidence|significance|CI\b|credible|신뢰|유의)", re.I)
_LABEL_BEFORE_RE = re.compile(
    r"(?:\b(?:Figs?|Figures?|Tables?|Tabs?|Sections?|Sects?|Eqs?|Equations?|Steps?|Phase|Stage|"
    r"Chapter|Refs?|Nos?|Appendix|Type|Grade|Class|Group|Case|Model|Version|ISO|ASTM|EN|ACI|ASCE|"
    r"KDS|IEC|GB|BS)\b\.?|그림|표|식|[#(]|[A-Z]-?)\s*$"
)
_LEVEL_BEFORE_RE = re.compile(
    r"(?:(?:confidence|significance)(?: levels?)?(?: of|:| =)?|(?:alpha|α)\s*=|[≥≤<>])\s*$", re.I
)
_BOUND_BEFORE_RE = re.compile(
    r"\b(?:over|(?:more|less|fewer|greater|higher|lower) than|below|above|under|exceed\w*|within)"
    r"\s+(?:the\s+|[\w²]+\s*=\s*)?$",
    re.I,
)
_BOUND_AFTER_RE = re.compile(r"\s*(?:[가-힣]{1,2}\s)?\s*(?:이상|이하|이내|미만|초과)")

_P_RE = re.compile(
    r"(?<![A-Za-z])[pP](?:[- ]?values?)?\s*(?:adj|FDR)?\s*([<>=≤≥])\s*"
    r"(?:\d*\.\d+(?:\s*×\s*10\^?\S\d+)?|0|1)"
)
_DF = r"\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
_TEST_RE = re.compile(
    rf"(?<![A-Za-z])(?:(?P<t>t)\s*\({_DF}\)|(?P<F>F)\s*[(\[]{_DF}[,;]{_DF}[)\]]|(?P<r>r)\s*\({_DF}\)|"
    rf"(?P<chi>χ²|χ2|chi-squared?|X²)\s*(?:\({_DF}(?:[,;]\s*[Nn]\s*=\s*[\d,]+)?\s*\))?|(?P<z>[zZ]))"
    rf"\s*=\s*[{DASH}]?\s?(?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+)"
)
_ONE_TAILED_RE = re.compile(r"\bone[- ](?:tailed|sided)|단측", re.I)
_CORRECTED_RE = re.compile(
    r"\bp[-_ ]?(?:adj|corr)|(?:adjusted|corrected) p|Bonferroni|Holm|FDR|Greenhouse|Huynh|Tukey|"
    r"보정된 p",
    re.I,
)

_CHANGE = (
    r"(?:(?:increas|improv|ris|ros|grow|gr[eo]w|gain|high|larg|great|enhanc|better|decreas|reduc|"
    r"drop|declin|low|small|fell|fall|cut|loss|weak)\w*|more|above|less|below)"
)
_CHANGE_RE = re.compile(
    rf"\b{_CHANGE}\b|증가|감소|향상|저감|개선|상승|하락|높|낮|[+{DASH}]\s*$", re.I
)
_FROM_TO = (
    rf"\bfrom\s[^{_T},;.]{{0,24}}(?P<a>{_N})[^{_T},;.]{{0,30}}\bto\s[^{_T},;.()]{{0,20}}(?P<b>{_N})"
)
_THEN = (
    r"[\w³²·/%]{0,8}\s*\)?(?:[\s,;:(\[+]|i\.e\.|\b(?:which is|that is|representing|yielding|"
    r"corresponding to|equivalent to|or|by|about|approximately|an?|the|overall|relative|total|of|"
    rf"{_CHANGE})\b){{0,24}}?(?P<x>{_N})(?!\s*[{DASH}~]\s*{_N})"
)
_VERSUS = r"\b(?:vs\.?|versus|against|compared (?:to|with)|relative to)"
_BY_THAN = (
    rf"(?P<b>{_N})(?:(?!\b(?:whereas|while|and|with|at|but)\b)[^{_T};]){{0,90}}"
    rf"(?P<x>{_N})\s*(?:{_CHANGE}\s+){{1,2}}"
    rf"(?:in\s+[\w ]{{1,30}}\s+)?(?:than|{_VERSUS})\b[^{_T};,)]{{0,60}}(?P<a>{_N})"
)
_KOREAN_CHANGE = (
    rf"(?P<a>{_N})[^{_T};,.가-힣]{{0,8}}에서\s*[^{_T};,.]{{0,12}}(?P<b>{_N})[^{_T};,.]{{0,8}}?"
    rf"(?:으로|로)\s*(?:약\s*)?(?P<x>{_N})"
)
_TWO_VALUES = rf"(?P<b>{_N})[^{_T};.]{{0,12}}{_VERSUS}[^{_T};.]{{0,25}}(?P<a>{_N})"
_IN_BRACKETS = _TWO_VALUES.replace(";.]", ";.()]")
_CHANGES = [
    (kind, re.compile(pattern, re.I))
    for kind, pattern in (
        ("from", _FROM_TO + _THEN),
        ("from", rf"(?P<x>{_N})\s*[,(]?\s*{_FROM_TO}"),
        ("from", _KOREAN_CHANGE),
        ("versus", _TWO_VALUES + _THEN),
        ("versus", rf"(?P<x>{_N})[^{_T};.()]{{0,60}}\([^{_T};.()]{{0,40}}{_IN_BRACKETS}"),
        ("than", _BY_THAN),
    )
]
_NOT_A_BASE_RE = re.compile(
    r"\s*-?\s*(?:days?|years?|weeks?|months?|hours?|h|min\w*|cycles?|°\w?|일|년|개월)(?![A-Za-z])"
)
_RELATIVE_RE = re.compile(
    rf"\bby\s+(?:about |approximately |up to )?({_N})[^{_T}.;]{{0,20}}(?:{_VERSUS}|over|than)\s+"
)
_PARTITION_RE = re.compile(
    r"\b(?:distribut|compris|consist|account|shares?\b|proportion|divided|compos|breakdown|"
    r"of (?:the )?(?:error|cases|samples|specimens|respondents|participants|data))|"
    r"구성|비율|차지|분포",
    re.I,
)
_INTERVAL_RE = re.compile(
    rf"({_N})[\s(\[;,]+{_N}\s*(?:CI|confidence interval)s?\s*[:=]?\s*[\[(]?\s*({_N})\s*"
    rf"(?:to|,|[{DASH}~])\s*({_N})"
)
_OTHER_BASE_RE = re.compile(r"\s*(?:of|(?:\w+\s+){1,3}than)\b")

_METRIC_VALUE_RE = re.compile(
    rf"(?<![A-Za-z])(?:{'|'.join(f'(?P<{name}>{pattern})' for name, pattern in METRICS.items())})"
    rf"(?:\s+(?:values?|scores?|error|점수))?\s*(?:\([^(){_T}]{{0,20}}\)\s*)?"
    r"(?:[=:≈]|of|was|is|to|reached|이|가|은|는)?\s*(?:about|approximately|only)?\s*\(?\s*"
    rf"(?P<n>{_N})",
    re.I,
)
_REFERENCE_RE = re.compile(
    rf"(?:\b(?:than|over|outperform\w*|exceed\w*)|{_VERSUS})\s+(?:[a-z]+\s+){{0,2}}$", re.I
)
_HAS_VALUE_RE = re.compile(
    r"\s*(?:models?\s+)?(?:ha[sd]|achiev|reach|yield|obtain|show|record|attain|gave|gives|[(:])",
    re.I,
)
_CLAUSE_RE = re.compile(
    r";|\w.*:|,\s+with\b|,\s+and\s+(?!an?\b|the\b|its\b|R|M)|"
    r"\b(?:whereas|while|but|than|outperform\w*|exceed\w*|such as)\b",
    re.I,
)
_ACRONYM_RE = re.compile(r"((?:[A-Za-z]\w*[ \-]){1,6})\(([A-Z][A-Za-z0-9\-]{1,9})s?\)")

_UNIT_SCALES = (
    "Pa kPa MPa GPa|N kN MN|N·mm N·m kN·mm kN·m|mm cm m km|mm² m² km²|mm³ m³ km³|µs ms s|Hz kHz"
)
_FAMILY = {unit: scale for scale in _UNIT_SCALES.split("|") for unit in scale.split()}
_CAPTION_UNIT_RE = re.compile(r"\(([^()\d]{1,6})\)")
_CONTENT_WORD_RE = re.compile(
    r"\b(?!(?:about|from|have|that|than|this|were|with)\b)(?:[a-z]{4,5}|mae|mse)|[가-힣]{2}"
)
_SLIPS = ("two digits are transposed", "one digit differs", "truncated, not rounded")


class Sentence:
    """The sentence ``passage[start:stop]``; ``text`` is its :func:`plain` form.

    ``masked`` replaces each number and its unit by one token of the same length, and
    ``metrics`` lists ``(metric, offset, number)`` of "RMSE = 0.195" and "accuracy of 83.6%".
    """

    def __init__(self, pointer: str, label: str, passage: str, start: int, stop: int, cited=()):
        self.pointer, self.label, self.passage, self.start = pointer, label, passage, start
        self.raw = passage[start:stop]
        self.text = plain(re.sub(r"\s+", " ", self.raw))
        self.numbers = printed_numbers(self.text)
        self.cited = cited
        masked = list(self.text)
        for i, n in enumerate(self.numbers):
            masked[n.start : n.end] = chr(0xE000 + i) + "\uf8ff" * (n.end - n.start - 1)
        self.masked = "".join(masked)
        self.metrics = [
            (next(k for k in METRICS if m[k]), m.start(), self.number(m["n"]))
            for m in _METRIC_VALUE_RE.finditer(self.masked)
        ]

    def number(self, token: str) -> Printed:
        return self.numbers[ord(token[0]) - 0xE000]

    def place(self, number: Printed) -> dict:
        offset = self.start + max(self.raw.find(number.raw), 0)
        return place_in(self.pointer, self.label, self.passage, offset)


def _sentences(pointer: str, label: str, passage: str) -> list[Sentence]:
    found = []
    for paragraph in re.finditer(r"\S.*?(?=\n\s*\n|\Z)", passage, re.DOTALL):
        begin, end = paragraph.span()
        cited = extract_table_references(paragraph[0])
        stops = [m.end() for m in _SENTENCE_END_RE.finditer(passage, begin, end)]
        for span in itertools.pairwise((begin, *stops, end)):
            found.append(Sentence(pointer, label, passage, *span, cited))
    return found


def _summary_parts(paper: dict) -> list[tuple[str, str, str]]:
    labels = {"abstract": "Abstract", "abstract_ko": "Korean abstract"}
    labels |= {"abstract_en": "English abstract", "highlights": "Highlights"}
    parts = [(f"/{key}", label, paper.get(key)) for key, label in labels.items()]
    if isinstance(paper.get("english"), dict):
        parts.append(("/english/abstract", "English abstract", paper["english"].get("abstract")))
    if isinstance(parts[3][2], list):
        items = enumerate(parts.pop(3)[2])
        parts += [(f"/highlights/{i}", f"Highlight {i + 1}", text) for i, text in items]
    return [(pointer, label, _text(text)) for pointer, label, text in parts]


class Manuscript:
    """The tables of a paper and its sentences, split into the summaries and the body."""

    def __init__(self, paper: dict):
        parts = body_parts(paper)
        self.tables = read_tables(paper)
        self.captions = [text for pointer, _l, text in parts if "/figure_captions/" in pointer]
        parts = [(p.split("/")[2], (p, *rest)) for p, *rest in parts if p.startswith("/sections/")]
        ends = [i for i, p in parts if classify_heading(p[1].split(" > ")[0]) == ["conclusions"]]
        summaries = _summary_parts(paper) + [part for i, part in parts if i in ends[-1:]]
        self.summary = [s for part in summaries for s in _sentences(*part)]
        self.body = [s for i, part in parts if i not in ends[-1:] for s in _sentences(*part)]
        self.sentences = self.summary + self.body
        self.text = " ".join(s.text for s in self.sentences)
        cells = (cell for table in self.tables for row in table.rows for cell in row)
        self.cells = [n for cell in cells for n in printed_numbers(cell)]

    def count(self, number: Printed) -> int:
        """How often the manuscript prints *number* with at least as many digits."""
        everywhere = itertools.chain(self.cells, *(s.numbers for s in self.sentences))
        return sum(_agree(number, x) and x.figures >= number.figures for x in everywhere)


def check_numbers(paper: dict) -> dict:
    """Findings about the printed numbers, and how many times each check could be applied.

    Returns ``{"checked": {code: count}, "issues": [{"code", "severity", "message",
    "places"}]}``.  A "warning" is a contradiction, or a summary number that the body never
    prints; "info" is a difference that may have an innocent explanation.  ``places`` holds
    :func:`utils.citation_check.place_in` results, the passage to correct first.
    """
    manuscript, report = Manuscript(paper), Report()
    rows = _Rows(manuscript)
    tails = (1, 0.5) if _ONE_TAILED_RE.search(manuscript.text) else (1,)
    corrected = bool(_CORRECTED_RE.search(manuscript.text))
    for sentence in manuscript.sentences:
        if sentence.numbers:
            _p_values(sentence, tails, corrected, report)
            _changes(sentence, rows, report)
            _shares_and_intervals(sentence, report)
            _against_tables(sentence, manuscript, rows, report)
    check_units(manuscript, report)
    check_tables(manuscript.tables, report)
    _trace_summaries(manuscript, report)
    return {"checked": dict(report.checked), "issues": report.issues}


def _equal(a: Printed, b: Printed) -> bool:
    return abs(abs(a.value) - abs(b.value)) <= max(a.tol, b.tol) * (1 + 1e-9) + 1e-12


def _agree(a: Printed, b: Printed) -> bool:
    """Whether one number rounds to the other, directly or as a fraction and its percentage."""
    if _equal(a, b):
        return True
    part, whole = sorted((a, b), key=lambda n: abs(n.value))
    x, y = abs(part.value), abs(whole.value)
    percent = whole.unit in ("%", "pp") or not whole.unit and y > 1 >= x > 0
    slack = max(100 * part.tol, whole.tol) * (1 + 1e-9)
    return not part.unit and percent and abs(100 * x - y) <= slack


def _p_values(sentence: Sentence, tails, corrected: bool, report: Report) -> None:
    """Recompute p from a printed test statistic and its degrees of freedom."""
    text, unitless = sentence.text, {n.end: n for n in sentence.numbers if not n.unit}
    for m, following in itertools.pairwise([*_TEST_RE.finditer(text), None]):
        stated = _P_RE.search(text, m.end(), following.start() if following else m.end() + 60)
        statistic, p = unitless.get(m.end()), stated and unitless.get(stated.end())
        kind = next(k for k in ("t", "F", "chi", "r", "z") if m[k])
        dfs = [float(g.replace(",", "")) for g in m.groups() if g and g[0].isdigit()]
        if kind == "chi" and not dfs and "McNemar" in sentence.passage:
            dfs = [1.0]
        in_range = re.match(rf"\s*(?:to\b|[{DASH}]\s*\d)", text[m.end() :])
        if not statistic or not p or in_range or 0 in dfs or not dfs and kind != "z":
            continue
        found = compare_p(kind, statistic, dfs, stated[1], p, tails)
        computed, flips = found or (p.value, False)
        close = stated[1] == "=" and abs(p.value - computed) < 0.005 and not flips
        holds = not found or close or corrected and p.value >= computed
        message = f"{m[0]} gives p = {computed:.3g}, but the text states {stated[0]}"
        message += " (this changes significance at 0.05)" if flips else ""
        severity = "warning" if flips else "info"
        report.expect(holds, "p_value", message, sentence.place(statistic), severity=severity)


def _change(a: Printed, b: Printed) -> tuple[float, float]:
    """The range of the change from *a* to *b* in percent that the two rounded values allow."""
    first, last = ((max(abs(n.value) - n.tol, 1e-12), abs(n.value) + n.tol) for n in (a, b))
    values = [100 * abs(y / x - 1) for x in first for y in last]
    return 0 if last[0] <= first[1] and first[0] <= last[1] else min(values), max(values)


def _within(x: Printed, span: tuple[float, float]) -> bool:
    tol = max(x.tol, 0.05 * abs(x.value)) if x.approximate else x.tol
    return span[0] - tol - 1e-9 <= abs(x.value) <= span[1] + tol + 1e-9


def _fits(a: Printed, b: Printed, x: Printed, either_base: bool = False) -> bool:
    """Whether *x* is the change from *a* to *b*, their ratio, or their distance in points."""
    size, base = abs(b.value), abs(a.value)
    scale = 100 if max(size, base) <= 1 else 1
    points, slack = scale * abs(size - base), scale * (a.tol + b.tol)
    in_points = "%" in (a.unit, b.unit) or x.unit == "pp" or scale == 100
    if in_points and _within(x, (points - slack, points + slack)):
        return True
    ratio = 100 * size / base
    spans = [_change(a, b), (ratio - 100 * slack / base, ratio + 100 * slack / base)]
    spans += [_change(b, a)] if either_base else []
    return x.unit != "pp" and any(_within(x, span) for span in spans)


def _changes(sentence: Sentence, rows: _Rows, report: Report) -> None:
    """A printed percentage change against the two values it compares."""
    done = set()
    for kind, pattern in _CHANGES:
        for m in pattern.finditer(sentence.masked):
            a, b, x = (sentence.number(m[k]) for k in "abx")
            near = sentence.text[max(0, m.start() - 45) : m.end() + 25]
            if kind == "versus" and x.start < b.start:
                near = sentence.text[max(0, x.start - 22) : x.end + 8]
            if x.unit in ("%", "pp") and x not in done and _comparable(a, b, kind):
                fits = _fits(a, b, x, kind == "versus")
                other = not fits and kind != "than" and _OTHER_BASE_RE.match(sentence.text, x.end)
                other = other or _NOT_A_RESULT_RE.match(sentence.text, x.end)
                if _CHANGE_RE.search(near) and not _NOT_A_BASE_RE.match(sentence.text, b.end):
                    done.add(x)
                    if not other:
                        _expect_change(sentence, a, b, x, report, fits)
    for m in _RELATIVE_RE.finditer(sentence.masked):
        x, mentions = sentence.number(m[1]), rows.mentions(sentence.text)
        before = [meant for _s, end, meant in mentions if end <= m.start()]
        after = [meant for start, _e, meant in mentions if m.end() <= start < m.end() + 20]
        named = [
            (hit.start(), metric)
            for metric, pattern in METRIC_RE.items()
            for hit in pattern.finditer(sentence.text, 0, m.start())
            if re.fullmatch(r"\W*(?:by\b.*\band\s+)?", sentence.text[hit.end() : m.start()])
        ]
        if named and before and after and not before[0] & after[0] and x.unit == "%":
            pairs = [
                (_fits(a.values[0], b.values[0], x), a, b)
                for b in rows.of(before[0], max(named)[1])
                for a in rows.of(after[0], max(named)[1])
                if (a.table.index, a.column) == (b.table.index, b.column)
                and a.values[0].value * b.values[0].value > 0
            ]
            for fits, a, b in sorted(pairs, key=lambda pair: not pair[0])[:1]:
                places = (a.table.place(a.row), b.table.place(b.row))
                _expect_change(sentence, a.values[0], b.values[0], x, report, fits, *places)


def _comparable(a: Printed, b: Printed, kind: str) -> bool:
    if a.value * b.value <= 0 or "°C" in (a.unit, b.unit):
        return False
    if kind == "than":
        return a.unit == b.unit and a.unit not in ("", "%", "pp")
    if a.unit and b.unit or kind == "versus":
        return a.unit == b.unit and (a.unit != "" or a.decimals == b.decimals > 0)
    return any(n.unit or n.decimals for n in (a, b))


def _expect_change(sentence, a, b, x, report: Report, fits: bool, *places) -> None:
    change, unit = 100 * abs(b.value / a.value - 1), "%"
    if x.unit == "pp":
        change, unit = abs(b.value - a.value), " points"
    reverse = x.unit == "%" and _within(x, _change(b, a))
    small = abs(change - abs(x.value)) <= 2 * x.tol + 0.5 * 10.0**-x.decimals
    stated = sentence.text[x.start : x.end].strip()
    message = f"{a.raw} to {b.raw} is a change of {change:.3g}{unit}, but the text states {stated}"
    message += "; that is relative to the second value" if reverse else ""
    severity = "info" if reverse or small else "warning"
    report.expect(fits, "percent_change", message, sentence.place(x), *places, severity=severity)


def _shares_and_intervals(sentence: Sentence, report: Report) -> None:
    """Shares that nearly, but not exactly, add to 100%; an interval without its estimate.

    Any earlier number of the sentence may be the estimate: "0.88 ± 0.02 (n = 74, 95% CI ...)".
    """
    shares = [n for n in sentence.numbers if n.unit == "%"]
    total = sum(n.value for n in shares)
    if (
        len(shares) >= 3
        and 88 <= total <= 112
        and _PARTITION_RE.search(sentence.text)
        and all(n.value > 0 and not n.approximate for n in shares)
        and len({n.decimals for n in shares}) == 1
        and not _CHANGE_RE.search(sentence.text[max(0, shares[0].start - 60) : shares[0].start])
        and not any(sentence.text[: n.start].endswith("by ") for n in shares)
        and all(2 < b.start - a.end <= 60 for a, b in itertools.pairwise(shares))
    ):
        holds = abs(total - 100) <= sum(n.tol for n in shares) + 1e-9
        message = " + ".join(n.raw for n in shares) + f" = {total:.4g}%"
        severity = "warning" if total > 100 else "info"
        report.expect(holds, "percent_sum", message, sentence.place(shares[0]), severity=severity)
    for m in _INTERVAL_RE.finditer(sentence.masked):
        estimate, low, high = map(sentence.number, m.groups())
        if not re.search(r"\b[pPtFzZnN]\s*[<>=]\s*$", sentence.text[: m.start()]):
            before = (n for n in sentence.numbers if n.start <= estimate.start)
            holds = any(encloses(low, high, n) for n in before)
            message = f'the interval in "{sentence.text[m.start() : high.end]}" misses its estimate'
            report.expect(holds, "interval", message, sentence.place(estimate))


_Result = namedtuple("_Result", "name metric prefix table row column values")


class _Rows:
    """The metric values of all table rows, and the rows that a name in the text means."""

    def __init__(self, manuscript: Manuscript):
        self.results: list[_Result] = []
        self.named: dict[str, set[tuple[int, int]]] = {}
        spellings, acronyms = set(), _acronyms(manuscript.text)
        for table in manuscript.tables:
            for r, row in enumerate(table.rows if table.metrics else ()):
                name = row[0].strip()
                inside = re.fullmatch(r"(.*?)\s*\(([^()]+)\)", name)
                names = {name, *(inside.groups() if inside else ())}
                keys = {_key(n) for n in names}
                names |= {
                    n for pair in acronyms if any(_key(p) in keys for p in pair) for n in pair
                }
                if re.match(r"[^\W\d_](?=.*[^\W\d_])", name):
                    spellings |= {n for n in names if 2 <= len(n) < 60}
                    for key in map(_key, names):
                        self.named.setdefault(key, set()).add((table.index, r))
                for prefix, columns in table.metrics.items():
                    words = tuple(w for w in SPLIT_RE.sub("", prefix).split() if len(w) > 2)
                    for metric, c in columns.items():
                        if values := printed_numbers(row[c]):
                            result = _Result(name, metric, words, table, r, c, values)
                            self.results.append(result)
        patterns = ["(?!)"]
        for name in sorted(spellings, key=len, reverse=True):
            words = re.split(rf"{_GAP}+|(?<=[a-z])(?=[A-Z])", name)
            pattern = f"{_GAP}*".join(map(re.escape, words))
            patterns.append(pattern if _key(name).isupper() else f"(?i:{pattern})")
        names = "|".join(patterns)
        self.pattern = re.compile(rf"(?<![\w\-])(?:{names})(?![A-Za-z0-9_]|-[A-Za-z0-9])")

    def mentions(self, text: str) -> list[tuple[int, int, set]]:
        """``(start, end, {(table index, row)})`` of each row name in *text*.

        "Histogram Gradient Boosting" names something else than the row "Gradient Boosting".
        """
        found = []
        for m in self.pattern.finditer(text):
            before = re.search(r"\b([A-Z][a-z]+) $", text[: m.start()])
            other = before and before[1].lower() not in _FUNCTION_WORDS
            if _key(m[0]) in self.named:
                found.append((m.start(), m.end(), set() if other else self.named[_key(m[0])]))
        return found

    def of(self, rows: set, metric: str | None) -> list[_Result]:
        wanted = (r for r in self.results if metric in (None, r.metric))
        return [r for r in wanted if (r.table.index, r.row) in rows]


@lru_cache(maxsize=4096)
def _key(name: str) -> str:
    """Equal for "RandomForest", "random-forest" and "Random Forest"; "RF" keeps its capitals."""
    name = re.sub(_GAP, "", name)
    return name if name.isupper() and len(name) <= 6 else name.lower()


def _acronyms(text: str) -> list[set[str]]:
    """``[{"Random Forest", "RF"}]`` for each acronym defined in the text."""
    found = []
    for words, short in _ACRONYM_RE.findall(text):
        capitals, parts = re.sub("[^A-Z]", "", short), words.replace("-", " ").split()
        for tail in (parts[-n:] for n in range(2, len(parts) + 1)):
            if capitals.startswith("".join(w[0].upper() for w in tail)):
                found.append({" ".join(tail), short})
    return found


def _owner(sentence: Sentence, mentions: list, offset: int) -> set:
    """The table rows that a metric printed at *offset* belongs to, if the wording is plain."""
    start, end, rows = max((m for m in mentions if m[1] <= offset), default=(0, 0, set()))
    gap = sentence.text[end:offset]
    alone = all(rows & other for _s, _e, other in mentions) or _HAS_VALUE_RE.match(gap)
    unclear = _CLAUSE_RE.search(gap) or "respectively" in sentence.text
    reference = _REFERENCE_RE.search(sentence.text[:start])
    return rows if alone and not unclear and not reference else set()


def _against_tables(sentence: Sentence, manuscript, rows: _Rows, report: Report) -> None:
    """Compare "RF ... RMSE = 0.195" and "RF, 83.4%" with the RF row of the tables.

    A likely slip is a warning: two digits transposed, the value of another row, or one wrong
    digit in a paragraph that cites the table.  A metric without a row name is compared with
    its whole column, for transposed digits and in short tables only.
    """
    mentions = rows.mentions(sentence.text)
    pairs = {n: (metric, _owner(sentence, mentions, at)) for metric, at, n in sentence.metrics}
    for start, end, meant in mentions:
        after = re.compile(rf"\s?[,:(]?\s?({_N})").match(sentence.masked, end)
        before = re.search(rf"({_N})\s?\($", sentence.masked[:start])
        beside = after or sentence.masked[end : end + 1] in (")", ",") and before
        if beside and sentence.number(beside[1]).figures >= 3:
            pairs.setdefault(sentence.number(beside[1]), (None, meant))
    if not pairs or cites(sentence.raw):
        return
    words, cited = sentence.text.lower(), sentence.cited
    for n, (metric, meant) in pairs.items():
        fitting = [r for r in rows.results if all(w in words for w in r.prefix)]
        own = [r for r in rows.of(meant, metric) if r in fitting]
        named = {r.table.index for r in own}
        same = [r for r in fitting if r.metric == metric and r not in own and n.figures >= 3]
        if not named:
            own = [r for r in same if len(r.table.rows) <= 12]
            own = [r for r in own if not cited or r.table.number in cited]
        if not own or n.figures < 2 or n.unit == "pp" or n.approximate:
            continue
        slips = [(_slip(n, x), r, x) for r in own for x in r.values]
        slips = [
            (kind, r, x)
            for kind, r, x in slips
            if kind == 0
            or named
            and (kind == 2 and metric or kind == 1 and r.table.number in cited)
        ]
        kind, r, x = min(slips, key=lambda s: s[0], default=(None, own[0], own[0].values[0]))
        others = [o.name for o in same if o.table.index in named and _agree(n, o.values[0])]
        reason = f"{n.raw} is the value of {', '.join(others[:3])}" if others else ""
        reason = reason if kind is None else _SLIPS[kind]
        near = named and metric and r.table.number in cited
        holds = (
            any(_agree(n, y) for o in own for y in o.values)
            or not (reason or near)
            or any(_agree(m, y) for m in sentence.numbers if m != n for y in r.values)
            or not (others or named and metric and slips)
            and manuscript.count(n) > 1
        )
        message = f"{r.name}, " if named else ""
        message += f"{r.table.headers[r.column]}: the text states {n.raw}, Table {r.table.number} "
        message += f"has {x.raw}" + (f" ({reason})" if reason else "")
        places = (sentence.place(n), r.table.place(r.row))
        severity = "warning" if reason and kind != 2 else "info"
        report.expect(holds, "text_table", message, *places, severity=severity)


def _slip(a: Printed, b: Printed) -> int | None:
    """Which of :data:`_SLIPS` turns *b* into *a*, if one does."""
    if b.unit != "%" and a.unit == "%" and abs(b.value) <= 1:
        b = replace(b, value=100 * b.value, decimals=max(b.decimals - 2, 0))
    if a.decimals > b.decimals or a.figures < 2:
        return None
    scale = 10**a.decimals
    down = math.floor(abs(b.value) * scale + 1e-9)
    if 0 < a.decimals < b.decimals and down == round(abs(a.value) * scale):
        return 2
    x, y = (f"{abs(n.value):.{a.decimals}f}" for n in (a, b))
    wrong = [i for i, (p, q) in enumerate(zip(x, y, strict=False)) if p != q]
    if len(x) != len(y) or not 1 <= len(wrong) <= 2:
        return None
    i, j = wrong[0], wrong[-1]
    adjacent = j - i - x[i:j].count(".") == 1
    return 1 if i == j else 0 if adjacent and (x[i], x[j]) == (y[j], y[i]) else None


def check_units(manuscript: Manuscript, report: Report) -> None:
    """One value of the same thing with two prefixes: "RMSE 4.83 GPa", 4.83 under "RMSE (MPa)"."""

    def usable(item):
        return item[1] in _FAMILY and item[0].figures >= 3 and item[0].decimals

    def words(item):
        return set(_CONTENT_WORD_RE.findall(item[2].lower()))

    printed = []
    for s in manuscript.sentences:
        ends = [0, *(n.end for n in s.numbers)]
        for end, n in zip(ends, s.numbers, strict=False):
            printed.append((n, n.unit, s.text[end : n.start], partial(s.place, n)))
    texts = sum(map(bool, map(usable, printed)))
    for table in manuscript.tables:
        shared = _CAPTION_UNIT_RE.search(table.caption)
        for c, header in enumerate(table.headers):
            unit = table.unit(c) or shared and shared[1].strip()
            for r, n in table.column(c):
                about = f"{header} {table.rows[r][0]} {table.caption}"
                printed.append((n, n.unit or unit, about, partial(table.place, r)))
    known, flagged = [*filter(usable, printed)], set()
    for item in known[:texts]:
        n, unit, _before, place = item
        same = [p for p in known if _FAMILY[p[1]] == _FAMILY[unit] and _equal(p[0], n)]
        others = [p for p in same if p[1] != unit]
        if len(same) - len(others) == 1:
            others = [p for p in others if words(p) & words(item)]
            m, other, _before, there = (others or same)[0]
            holds = not others or m.raw in flagged
            flagged |= set() if holds else {n.raw, m.raw}
            message = f"{n.raw} {unit} here, {m.raw} {other} elsewhere"
            report.expect(holds, "unit", message, place(), there())


def result_numbers(text: str) -> list[Printed]:
    """Numbers that state a result or a count, not a label, year, citation or confidence level."""
    for start, end, *_rest in numeric_matches(text):
        text = text[:start] + " " * (end - start) + text[end:]
    found = []
    for n in printed_numbers(text):
        before = text[max(0, n.start - 24) : n.start]
        label = n.value < 100 or 1800 <= n.value <= 2100 or _LABEL_BEFORE_RE.search(before)
        level = n.unit == "%" and n.value in (0, 5, 95, 99, 100)
        if (
            not (not n.decimals and (level or label and not n.unit))
            and not _NOT_A_RESULT_RE.match(text, n.end)
            and not _LEVEL_BEFORE_RE.search(before)
            and (n.value > 0.05 or not re.search(r"p\s*=\s*$", before))
        ):
            found.append(n)
    return found


def _trace_summaries(manuscript: Manuscript, report: Report) -> None:
    """Abstract, highlight and conclusion numbers that no body passage or table prints."""
    if not manuscript.body:
        return
    texts = [plain(caption) for caption in manuscript.captions]
    texts += [text for t in manuscript.tables for text in (t.caption, *t.headers)]
    body = [n for text in texts for n in printed_numbers(text)]
    body += [*manuscript.cells, *(n for s in manuscript.body for n in s.numbers)]
    body = list({(n.raw, n.value, n.unit): n for n in body}.values())
    for sentence in manuscript.summary:
        metrics = {n: metric for metric, _at, n in sentence.metrics if n.figures >= 2}
        for n in result_numbers(sentence.text):
            place, printed = sentence.place(n), sentence.text[n.start : n.end].strip()
            printed += "%" * (n.unit == "%" and printed[-1].isdigit())
            wanted = replace(n, tol=max(n.tol, 0.03 * abs(n.value))) if n.approximate else n
            agreeing = [b for b in body if _agree(wanted, b)]
            coarse = next((b.raw for b in agreeing if _supports(b, wanted, 10)), "")
            traced = any(_supports(b, wanted) for b in agreeing)
            holds = traced or _restated(n, body)
            source, places = ("", ()) if coarse or holds else _derivation(n, manuscript.tables)
            message = f"{printed} is not printed in the body or a table"
            message += f"; the closest value there is {coarse}" if coarse else source
            bound = _BOUND_BEFORE_RE.search(sentence.text[max(0, n.start - 40) : n.start])
            bound = bound or _BOUND_AFTER_RE.match(sentence.text, n.end)
            severity = "info" if coarse or source or bound else "warning"
            report.expect(holds, "untraced", message, place, *places, severity=severity)
            named = _metric_numbers(manuscript, metrics.get(n)) if traced else []
            if len(named) >= 3:
                message = f"no body passage or table gives {printed} as {metrics[n]}"
                holds = any(_agree(wanted, b) for b in named)
                report.expect(holds, "untraced_metric", message, place)


def _supports(source: Printed, number: Printed, slack: float = 1) -> bool:
    """Whether *source* is printed as precisely as *number*, or up to *slack* times coarser."""
    percent = number.unit == "%" and source.unit != "%" and not _equal(source, number)
    excess = source.tol * (100 if percent else 1) / number.tol
    return excess <= 1 + 1e-9 or source.figures >= 2 and excess <= slack * (1 + 1e-9)


def _restated(n: Printed, body: list[Printed]) -> bool:
    """8.35 GPa for 8353 MPa, and 12% for the rest of 88%."""
    if n.unit == "%":
        shares = (b for b in body if b.unit == "%")
        return any(abs(100 - abs(b.value) - abs(n.value)) <= max(b.tol, n.tol) for b in shares)
    precise = [abs(b.value) for b in body if n.unit in _FAMILY and b.figures >= n.figures]
    return any(abs(x * scale - abs(n.value)) <= n.tol for x in precise for scale in (1e-3, 1e3))


def _derivation(n: Printed, tables: list[Table]) -> tuple[str, tuple]:
    """The two cells of a table column whose change in percent rounds to *n*."""
    for table in tables if n.unit in ("%", "pp") else ():
        for column, header in enumerate(table.headers[1:], 1):
            cells = [(r, x) for r, x in table.column(column)[:12] if x.value > 0]
            for (r, a), (q, b) in itertools.permutations(cells, 2):
                span = _change(a, b)
                if span[1] - span[0] <= 4 * n.tol and _within(n, span):
                    message = f"; it equals the change from {a.raw} to {b.raw} in {header}"
                    return message, (table.place(r), table.place(q))
    return "", ()


def _metric_numbers(manuscript: Manuscript, metric: str | None) -> list[Printed]:
    """Numbers of the body sentences and of the table columns and cells that name *metric*."""
    named = METRIC_RE.get(metric, re.compile("(?!)"))
    found = [n for s in manuscript.body if named.search(s.text) for n in s.numbers]
    for table in manuscript.tables:
        whole = named.search(" ".join([table.caption, *(row[0] for row in table.rows if row)]))
        columns = {c for c, header in enumerate(table.headers) if whole or named.search(header)}
        cells = (
            cell
            for row in table.rows
            for c, cell in enumerate(row)
            if c in columns or named.search(cell)
        )
        found += [n for cell in cells for n in printed_numbers(cell)]
    return found
