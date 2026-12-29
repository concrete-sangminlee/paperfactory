"""Printed numbers, and relations that hold between the cells of any correct results table.

A :class:`Printed` number stands for the interval that rounds to its digits, and every
comparison uses that interval, so rounding is never reported.  :func:`check_tables` needs no
input from the author: headers tell metric, interval, share and ANOVA columns apart.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

from utils.citation_check import (
    _JWEIK_CITE_RE,
    extract_author_date_citations,
    numeric_matches,
    place_in,
)
from utils.manuscript_model import caption_label_number

DASH = r"\-‐-―−"
_SUPERSCRIPTS = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
_SYMBOLS = {"chi": "χ", "times": "×", "cdot": "×", "pm": "±", "approx": "≈", "sim": "≈"}
_SYMBOLS |= {"le": "≤", "leq": "≤", "ge": "≥", "geq": "≥"}
_MARKUP = [
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"https?://\S+|\b10\.\d{4,9}/\S+", " "),
        (r"\\(?:mathrm|text|mathit|mathbf)\s*\{([^{}]*)\}", r"\1"),
        (r"(?<=\d)(?:\{,\}|\\,|[\u2009\u202f])(?=\d{3}(?!\d))", ","),
        (r"\\[,;:! ]|[\u2009\u202f\xa0\ue000-\uf8ff]", " "),
        (rf"\\({'|'.join(_SYMBOLS)})\b", lambda m: _SYMBOLS[m[1]]),
        (r"\+\s?/\s?[-−]", "±"),
        (r"[$*]|\\(?=%)", ""),
        (r"(?<=10)[⁺⁻]?[⁰¹²³⁴-⁹]+", lambda m: "^" + m[0].translate(_SUPERSCRIPTS)),
        (r"(?<=\b10)\s*\^\s*\{\s*([^{}]*?)\s*\}", r"^\1"),
        (r"(?<!\b10)\s*\^\s*\{?\s*([23])\s*\}?(?!\d)", lambda m: "²³"[m[1] == "3"]),
        (r"\^\{[^{}]*\}", ""),
        (r"_\{([^{}]*)\}", r"\1"),
        (r"\b0\. (?=\d{2,4}\b)", "0."),
    )
]
_UNIT_RE = re.compile(
    r"(?!(?<=\b(?:19|20)\d0)s\b)\s*"
    r"(?:(?P<points>%p|percentage points?|pp\b)|(?P<percent>%|percent(?:age)?\b)|"
    r"(?:[GMk]?Pa|[kM]?N(?:[·.\-/]?m{1,2}[²2]?)?|[mck]?m[²³]?|kg/m[³3]|[mµμ]?s|k?Hz|°C|kg|MJ|kJ|"
    r"kWh?|psi|ksi|kips?|in\.|ft)(?![A-Za-z가]))"
)
_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z_\d.^])(?<!\d,(?=\d{{3}}(?!\d)))(?:(?<!/)|(?=\d*\.\d))(?P<sign>[{DASH}]\s?)?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,15}(?:\.\d+)?|\.\d+)(?:\s*[×·x]\s*10\^?"
    rf"(?P<power>(?<=\^)\d\d?|[{DASH}]\d\d?)|[eE](?P<exp>[-+]?\d\d?))?(?!\d|,\d{{3}})"
)
_APPROXIMATE_RE = re.compile(
    r"(?:\b(?:about|approximately|around|nearly|almost|roughly|over|more than|less than|up to|"
    r"at least|at most|below|above|under|exceed(?:s|ed|ing)?|within|than)|[~≈<>≤≥∼]|약)"
    r"\s*(?:the\s+)?$",
    re.IGNORECASE,
)

METRICS = {
    "r2": r"R\s?²|R-?squared|R2|coefficient of determination|결정\s?계수",
    "rmse": r"RMSE|root[- ]mean[- ]squared?[- ]error|평균\s?제곱근\s?오차",
    "mae": r"MAE|mean[- ]absolute[- ]error|평균\s?절대\s?오차",
    "mse": r"MSE|(?<!root[- ])mean[- ]squared?[- ]error|평균\s?제곱\s?오차",
    "accuracy": r"accuracy|정확도",
    "precision": r"precision|정밀도",
    "recall": r"recall|재현율",
    "f1": r"F1(?:[- ]?scores?)?(?:\s*\((?:weighted|macro)\))?|F1 점수",
}
METRIC_RE = {
    name: re.compile(rf"(?<![A-Za-z])(?:{pattern})(?![A-Za-z²])", re.IGNORECASE)
    for name, pattern in METRICS.items()
}
BOUNDED = {"accuracy", "f1", "precision", "r2", "recall"}
_NOT_A_LEVEL_RE = re.compile(
    r"[Δ∆δ]|RMSE\s*/|향상|감소율|변화|\b(?:adeq|adj|change|improv|reduc|increas|decreas|gain|diff|"
    r"ratio|rank|skill|drop|loss|normali[sz]ed|relative|CI\b)|(?<![±(])(?<!± )\b(?:std|SD\b)",
    re.IGNORECASE,
)
_INTERVAL_HEADER_RE = re.compile(r"\bCI\b|confidence interval|신뢰구간", re.IGNORECASE)
_SHARE_RE = re.compile(
    r"^(?!.*(?:passing|cumulative|finer|통과|누적)).*"
    r"(?:share|percentage|proportion|frequency|contribution|비율|구성)",
    re.I,
)
_PERCENT_RE = re.compile(r"%|percent|share|proportion|비율", re.IGNORECASE)
_TOTAL_RE = re.compile(r"\s*(?:Total|Sum|합계|계)\b", re.IGNORECASE)
_HEADER_UNIT_RE = re.compile(r"[(\[,/]\s*([^()\[\]\d]{1,6})\s*[)\]]?\s*$")
_COUNT_SHARE_RE = re.compile(r"\s*([\d,]+)\s*[(\[]\s*(\d+(?:\.\d+)?)\s*%?\s*[)\]]\s*")
SPLIT_RE = re.compile(r"\b(train|test|valid|all data|overall|hold-?out|cv)\w*", re.IGNORECASE)
_ANOVA_COLUMNS = {
    "ss": {"ss", "sumofsquares", "sumofsquare", "adjss", "seqss", "제곱합"},
    "df": {"df", "dof", "degreesoffreedom", "degreeoffreedom", "자유도"},
    "ms": {"ms", "meansquare", "meansquares", "adjms", "평균제곱"},
    "f": {"f", "fvalue", "fratio", "fstatistic"},
    "p": {"p", "pvalue", "probf", "sig", "pvalueprobf", "prob"},
}
_ANOVA_TOTAL_RE = re.compile(r"\btotal\b|합계", re.IGNORECASE)
_ANOVA_ERROR_RE = re.compile(r"\b(?:residuals?|errors?|within)\b|잔차|오차", re.IGNORECASE)
_ANOVA_OTHER_RE = re.compile(r"lack|pure|\bvs\b", re.IGNORECASE)


@dataclass(frozen=True)
class Printed:
    """A number as printed, with half a unit of its last digit as ``tol``."""

    value: float
    tol: float
    decimals: int
    figures: int
    unit: str
    start: int
    end: int
    raw: str
    approximate: bool

    @property
    def low(self) -> float:
        return self.value - self.tol

    @property
    def high(self) -> float:
        return self.value + self.tol


class Report:
    """How often each check could be applied, and its findings."""

    def __init__(self):
        self.checked, self.issues = Counter(), []

    def expect(self, holds, code: str, message: str, *places: dict, severity="warning") -> None:
        self.checked[code] += 1
        issue = {"code": code, "severity": severity, "message": message, "places": list(places)}
        if not holds and issue not in self.issues:
            self.issues.append(issue)


def cites(text: str) -> bool:
    """Whether *text* cites a reference in one of the journals' forms."""
    return (
        "et al." in text
        or bool(numeric_matches(text, own_form=_JWEIK_CITE_RE))
        or bool(extract_author_date_citations(text))
    )


def encloses(low: Printed, high: Printed, estimate: Printed) -> bool:
    """Whether the interval holds the estimate; one of them may be a percentage of the other."""
    scales = (1, 100, 0.01)
    return any(low.low * k <= estimate.high and estimate.low <= high.high * k for k in scales)


def plain(text) -> str:
    """*text* without markup; exponents of ten and the powers in "R²" and "m³" stay readable."""
    text = "" if text is None else str(text)
    for pattern, replacement in _MARKUP:
        text = pattern.sub(replacement, text)
    return text


@lru_cache(maxsize=8192)
def printed_numbers(text: str) -> tuple[Printed, ...]:
    """Every number of *text* (already :func:`plain`); ``end`` includes a known unit."""
    found: list[Printed] = []
    for m in _NUMBER_RE.finditer(text):
        digits = m["digits"].replace(",", "")
        exponent = int(re.sub(rf"[{DASH}]", "-", m["power"] or m["exp"] or "0"))
        decimals = len(digits.partition(".")[2])
        signed = m["sign"] and not re.search(r"[\d%\])]\s*$", text[: m.start()])
        start = m.start() if signed else m.start("digits")
        unit = _UNIT_RE.match(text, m.end())
        name = "" if not unit else "pp" if unit["points"] else "%" if unit["percent"] else unit[0]
        found.append(
            Printed(
                value=float(digits) * 10.0**exponent * (-1 if signed else 1),
                tol=0.5 * 10.0 ** (exponent - decimals),
                decimals=decimals,
                figures=len(digits.replace(".", "").lstrip("0")),
                unit=re.sub(r"[.\-](?=m)", "·", name.strip()).replace("μ", "µ"),
                start=start,
                end=unit.end() if unit else m.end(),
                raw=text[m.start("digits") : m.end()],
                approximate=bool(_APPROXIMATE_RE.search(text[max(0, start - 24) : start])),
            )
        )
    for i in range(len(found) - 2, -1, -1):
        between = text[found[i].end : found[i + 1].start]
        if not found[i].unit and re.fullmatch(rf"\s*(?:[{DASH}~±]|to|and)\s*", between):
            found[i] = replace(found[i], unit=found[i + 1].unit)
    return tuple(found)


def read_cell(text: str) -> Printed | None:
    """The value of a cell that states one: "0.93", "< 0.5%", "0.93 ± 0.01", "12 (30%)"."""
    numbers = printed_numbers(text)
    if numbers and re.match(rf"\s*[<>≈~]?\s*[{DASH}+]?\s*\.?\d", text):
        if len(numbers) == 1 or "±" in text or re.match(r"[^()\[\]]*[(\[]", text):
            return numbers[0]
    return None


@dataclass
class Table:
    index: int
    number: int
    caption: str
    headers: list[str]
    rows: list[list[str]]

    def column(self, column: int) -> list[tuple[int, Printed]]:
        cells = ((r, read_cell(row[column])) for r, row in enumerate(self.rows))
        return [(r, x) for r, x in cells if x]

    def unit(self, column: int) -> str:
        """The unit that ends the header of *column*, or a word in its place such as "test"."""
        stated = _HEADER_UNIT_RE.search(self.headers[column])
        return stated[1].strip() if stated else ""

    def place(self, row: int | None = None) -> dict:
        """Where a finding is: the table, or one of its rows quoted cell by cell."""
        pointer, name = f"/tables/{self.index}", f"Table {self.number}"
        if row is None:
            return place_in(pointer, name, self.caption, 0)
        words = [c.strip() for c in self.rows[row] if c.strip() and not read_cell(c)]
        name = f"{name}, {words[0][:50] if words else f'row {row + 1}'}"
        return place_in(f"{pointer}/rows/{row}", name, " | ".join(self.rows[row]), 0)

    @cached_property
    def metrics(self) -> dict[str, dict[str, int]]:
        """``{"test": {"rmse": 3}}``; a metric repeated under one prefix is left out."""
        groups: dict[str, dict] = {}
        specimens = re.search(r"\bR[13]\b|\w-R2\b", " ".join(self.headers))
        for column, header in enumerate(self.headers):
            hits = [name for name, pattern in METRIC_RE.items() if pattern.search(header)]
            if len(hits) != 1 or _NOT_A_LEVEL_RE.search(header) or "R2" in header and specimens:
                continue
            if hits[0] in BOUNDED and _UNIT_RE.fullmatch(self.unit(column).replace("%", "")):
                continue
            rest = METRIC_RE[hits[0]].sub("", header)
            rest = re.sub(r"\(([^()]*)\)", lambda m: "" if _UNIT_RE.fullmatch(m[1]) else m[1], rest)
            columns = groups.setdefault(" ".join(re.findall(r"[a-z]+", rest.lower())), {})
            columns[hits[0]] = None if hits[0] in columns else column
        return {p: {m: c for m, c in g.items() if c is not None} for p, g in groups.items()}


def read_tables(paper: dict) -> list[Table]:
    """The manuscript's tables as plain text, numbered by their captions or their order."""
    tables = []
    for i, table in enumerate(paper.get("tables") or []):
        if isinstance(table, dict):
            caption = plain(table.get("caption"))
            number = caption_label_number(caption, "table") or i + 1
            headers = [plain(h) for h in table.get("headers") or []]
            rows = [r for r in table.get("rows") or [] if isinstance(r, (list, tuple))]
            rows = [[*map(plain, row), *[""] * (len(headers) - len(row))] for row in rows]
            tables.append(Table(i, number, caption, headers, rows))
    return tables


def check_tables(tables: list[Table], report: Report) -> None:
    for table in tables:
        for check in (_metric_rows, _intervals, _sums, _counts, _anova):
            check(table, report)


def _metric_rows(table: Table, report: Report) -> None:
    """Relations between the metrics of one row, and between the rows of one dataset."""
    for columns in table.metrics.values():
        datasets: dict[str, list] = {}
        for r, row in enumerate(table.rows):
            cells = {m: x for m, c in columns.items() if (x := read_cell(row[c]))}
            place = table.place(r) if cells else {}
            for metric in sorted(BOUNDED & cells.keys()):
                x, name = cells[metric], table.headers[columns[metric]]
                top = 100 if x.value > 1.5 or "%" in name + x.unit else 1
                if x.value <= 110:
                    message = f"{name} {x.raw} exceeds {top}"
                    report.expect(x.low <= top, "metric_range", message, place)
                sd = printed_numbers(row[columns[metric]])[1:]
                if len(sd) == 1 and "±" in row[columns[metric]] and x.value >= top / 2:
                    message = (
                        f"a standard deviation of {sd[0].raw} is impossible for {name} {x.raw}"
                    )
                    limit = math.sqrt(2 * max(x.value * (top - x.value), 0)) + 1e-9
                    report.expect(sd[0].low <= limit, "spread", message, place)
            rmse, mae, mse, r2 = map(cells.get, ("rmse", "mae", "mse", "r2"))
            units = {table.unit(columns[m]) for m in ("rmse", "mae") if m in columns} - {""}
            if rmse and mae and rmse.unit == mae.unit and rmse.value > 0 and len(units) < 2:
                message = f"MAE {mae.raw} cannot exceed RMSE {rmse.raw} for the same predictions"
                report.expect(mae.low <= rmse.high, "mae_rmse", message, place)
            if rmse and mse and rmse.value > 0 and mse.value > 0:
                scale = 10 ** round(math.log10(mse.value / rmse.value**2))
                low, high = mse.low / scale, mse.high / scale
                holds = 0.995 * rmse.low**2 <= high and low <= 1.5 * rmse.high**2
                message = f"RMSE {rmse.raw} squared is {rmse.value**2:.4g}, but MSE is {mse.raw}"
                report.expect(holds, "mse_rmse", message, place)
            f1, p, q = map(cells.get, ("f1", "precision", "recall"))
            if f1 and p and q and p.value and q.value:
                message = f"F1 {f1.raw} exceeds the mean of precision {p.raw} and recall {q.raw}"
                report.expect(f1.low <= (p.high + q.high) / 2, "f1_bound", message, place)
            if rmse and r2 and r2.low < 1 and "±" not in row[columns["rmse"]]:
                words = " ".join(c for c in row if not read_cell(c))
                split = SPLIT_RE.search(words)
                if not cites(words):
                    datasets.setdefault(split and split[1].lower(), []).append((r, rmse, r2))
        for members in datasets.values():
            _shared_variance(table, members, report)


def _shared_variance(table: Table, members: list, report: Report) -> None:
    """RMSE²/(1 - R²) is the variance of the target, so rows scored on one dataset share it.

    A row such as "Ridge | tensile strength" whose words are new beside the agreeing rows may
    have a target of its own and is not reported.
    """
    spans = [
        (max(e.low, 0) ** 2 / (1 - r2.low), e.high**2 / max(1 - r2.high, 1e-9))
        for _r, e, r2 in members
    ]
    best = max((s[0] for s in spans), key=lambda x: sum(low <= x <= high for low, high in spans))
    agreeing = [high for low, high in spans if low <= best <= high]
    pairs = list(zip(spans, members, strict=True))
    known = {cell for (low, high), m in pairs if low <= best <= high for cell in table.rows[m[0]]}
    if len(spans) >= 4 and len(agreeing) >= max(3, 0.75 * len(spans)):
        for (low, high), (r, e, r2) in pairs:
            names = {cell for cell in table.rows[r] if cell[:1].isalpha()}
            holds = low <= 1.21 * min(agreeing) and high >= best / 1.21
            holds = holds or len(names) > 1 and not names <= known
            message = f"RMSE {e.raw} with R² {r2.raw} does not fit the other rows, whose target "
            message += f"standard deviation is {math.sqrt(best):.3g}, or R² is defined differently"
            report.expect(holds, "rmse_r2", message, table.place(r))


def _intervals(table: Table, report: Report) -> None:
    """An interval column contains the estimate printed beside it."""
    points = {c: m for columns in table.metrics.values() for m, c in columns.items()}
    for column, header in enumerate(table.headers):
        of_level = not _NOT_A_LEVEL_RE.search(_INTERVAL_HEADER_RE.sub("", header))
        if _INTERVAL_HEADER_RE.search(header) and of_level:
            sources = [c for c, m in points.items() if METRIC_RE[m].search(header)]
            if not sources and column - 1 in points:
                sources = sorted(c for c in points if c < column)
            for r, _x in table.column(sources[-1]) if sources else ():
                limits = printed_numbers(table.rows[r][column])
                if len(limits) == 2:
                    estimates = (read_cell(table.rows[r][c]) for c in sources)
                    holds = any(e and encloses(*limits, e) for e in estimates)
                    message = f"{header} {table.rows[r][column]} does not contain "
                    message += f"{table.headers[sources[-1]]} {table.rows[r][sources[-1]]}"
                    report.expect(holds, "interval", message, table.place(r))


def _sums(table: Table, report: Report) -> None:
    """Total rows, and share columns that nearly add to 100%."""
    totals = [r for r, row in enumerate(table.rows) if row and _TOTAL_RE.match(row[0])]
    for column, header in enumerate(table.headers[1:], 1):
        cells = dict(table.column(column))
        stated = cells.get(totals[0]) if totals == [len(table.rows) - 1] else None
        cells = [x for r, x in cells.items() if r not in totals]
        if not 3 <= len(cells) == len(table.rows) - len(totals):
            continue
        total, slack = sum(x.value for x in cells), sum(x.tol for x in cells) + 1e-9
        if stated and stated.value and 0.8 < total / stated.value < 1.25:
            holds = abs(total - stated.value) <= slack + stated.tol
            message = f"{header}: the rows add to {total:.6g}, but the total is {stated.raw}"
            report.expect(holds, "column_total", message, table.place(totals[0]))
        elif 90 <= total <= 110 and _SHARE_RE.search(header):
            if _PERCENT_RE.search(header) or all(x.unit == "%" for x in cells):
                holds, message = (
                    abs(total - 100) <= slack,
                    f"{header}: the shares add to {total:.4g}%",
                )
                severity = "warning" if total > 100 else "info"
                report.expect(holds, "percent_sum", message, table.place(), severity=severity)


def _counts(table: Table, report: Report) -> None:
    """Counts and percentages of one group ("12 (30%)", or two columns) imply one group size."""
    for column, header in enumerate(table.headers[1:], 1):
        cells = {r: _COUNT_SHARE_RE.fullmatch(row[column]) for r, row in enumerate(table.rows)}
        rows = [(r, *(printed_numbers(g)[0] for g in m.groups())) for r, m in cells.items() if m]
        if not rows and column >= 2 and _PERCENT_RE.search(header):
            counts, shares = dict(table.column(column - 1)), dict(table.column(column))
            rows = [(r, counts[r], x) for r, x in shares.items() if r in counts]
            rows = [q for q in rows if not _TOTAL_RE.match(table.rows[q[0]][0])]
            whole = all(not n.decimals and not n.unit for _r, n, _x in rows)
            rows = rows if whole and 95 <= sum(x.value for _r, _n, x in rows) <= 105 else []
        rows = [(r, n, x) for r, n, x in rows if n.value > 0 and x.value > 0]
        spans = [(100 * n.value / x.high, 100 * n.value / x.low) for _r, n, x in rows]
        fits = {low: [a <= low <= b for a, b in spans] for low, _high in spans}
        size = max(fits, key=lambda s: sum(fits[s]), default=0)
        if rows and sum(fits[size]) >= max(3, len(rows) - max(1, len(rows) // 5)):
            rows = [(r, n, x) for r, n, x in rows if round(size) != n.value]
            gaps = [abs(100 * n.value / size - x.value) / x.tol for _r, n, x in rows]
            alone = sum(gap > 3 for gap in gaps) == 1
            for (r, n, x), gap in zip(rows, gaps, strict=True):
                message = f"{n.raw} is not {x.raw}% of the {size:.0f} that the other rows imply"
                report.expect(not alone or gap <= 3, "count_share", message, table.place(r))


def _anova(table: Table, report: Report) -> None:
    """MS = SS/df, F = MS/MS(error) and p from F, reported once per table."""
    names = [re.sub(r"[^a-zA-Z가-힣]", "", h).lower() for h in table.headers]
    columns = {
        key: next((c for c, name in enumerate(names) if name in known), None)
        for key, known in _ANOVA_COLUMNS.items()
    }
    if columns["df"] is None or columns["f"] is None:
        return
    wrong, error = [], None
    for r, row in reversed(list(enumerate(table.rows))):
        label = " ".join(c for i, c in enumerate(row) if i not in columns.values())
        ss, df, ms, f, p = (None if c is None else read_cell(row[c]) for c in columns.values())
        if _ANOVA_TOTAL_RE.search(label):
            error = df = None
        if not df or df.value <= 0:
            continue
        if _ANOVA_OTHER_RE.search(label):
            f = None
        elif _ANOVA_ERROR_RE.search(label):
            f, error = None, (df.value, ms)
        noise, tests = error and error[1], []
        if ss and ms:
            mean, slack = ss.value / df.value, max(ms.tol + ss.tol / df.value, 0.02 * ms.value)
            tests += [(abs(ms.value - mean) <= slack + 1e-12, f"SS/df = {mean:.4g}, MS = {ms.raw}")]
        if f and ms and noise and noise.value > 2 * noise.tol:
            holds = 0.98 * ms.low / noise.high <= f.high and f.low <= 1.02 * ms.high / noise.low
            tests += [(holds, f"MS/MS(error) = {ms.value / noise.value:.4g}, F = {f.raw}")]
        if f and p and error:
            text = row[columns["p"]].strip()
            found = compare_p("F", f, (df.value, error[0]), text[0], p)
            computed, flips = found or (p.value, False)
            holds = not flips and abs(computed - p.value) <= max(0.01, computed / 5)
            degrees = f"F({df.value:g}, {error[0]:g})"
            tests += [(holds, f"{degrees} = {f.raw} gives p = {computed:.3g}, not {text}")]
        wrong[:0] = [(r, f"{label.strip()[:40]}: {text}") for holds, text in tests if not holds]
    message = "; ".join(message for _r, message in wrong[:3])
    message += f" (and {len(wrong) - 3} more)" if len(wrong) > 3 else ""
    rows = dict.fromkeys(r for r, _message in wrong)
    report.expect(not wrong, "anova", message, *map(table.place, rows))


def compare_p(kind, statistic, dfs, relation, p, tails=(1,)) -> tuple[float, bool] | None:
    """``(computed p, whether significance at 0.05 changes)`` if the printed *p* cannot follow.

    *kind* is "t", "F", "chi", "r" or "z".  Fractional degrees of freedom are taken as rounded;
    ``tails=(1, 0.5)`` also accepts a one-tailed test.
    """
    from scipy import special

    def p_value(value, k=1.0):
        value, d = max(value, 0.0), [x * k for x in dfs]
        if kind == "r":
            value = value * math.sqrt(d[0] / (1 - value**2)) if value < 1 else math.inf
        if kind in ("F", "chi"):
            return special.fdtrc(*d, value) if kind == "F" else special.chdtrc(*d, value)
        return 2 * (special.stdtr(d[0], -value) if d else special.ndtr(-value))

    size = abs(statistic.value)
    spread = (0.95, 1, 1.05) if any(d % 1 for d in dfs) else (1,)
    low = min(p_value(size + statistic.tol, k) for k in spread)
    high = max(p_value(size - statistic.tol, k) for k in spread)
    below, above = relation in "<≤", relation in ">≥"
    smallest, largest = (0, p.value) if below else (p.value, 1) if above else (p.low, p.high)
    if any(low * k <= largest + 1e-12 and smallest - 1e-12 <= high * k for k in tails):
        return None
    computed = float(p_value(size))
    return computed, (computed < 0.05) != (p.value < 0.05 or below and p.value <= 0.05)
