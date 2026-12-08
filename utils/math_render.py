"""LaTeX math -> Word OMML, reportlab markup and matplotlib mathtext.

The manuscript generators accept LaTeX math in ``paper_content`` text
(``$...$``, ``\\(...\\)``, ``$$...$$``, ``\\[...\\]``).  This module parses the
subset of LaTeX math that engineering papers use -- fractions, roots,
super/subscripts, Greek letters and operators, ``\\left( \\right)`` fences, big
operators with limits, accents, ``\\text``/``\\mathrm``/``\\mathbf`` and function
names -- into a small syntax tree, and emits it as

* **OMML** (Office Math Markup Language): native, editable Word equations
  (:func:`latex_to_omml`), without any third-party converter;
* **reportlab paragraph markup** with ``<i>``, ``<sub>`` and ``<super>``
  (:func:`latex_to_markup`) for inline math in PDF text;
* **mathtext** source (:func:`mathtext_source`) for rendering display
  equations as images with matplotlib.

Anything outside the subset (``\\begin{aligned}``, ``&``, ``\\\\``, unknown
commands) raises :class:`MathParseError`; callers then fall back to an image
or to readable Unicode text (:func:`utils.equation_utils.equations_to_text`).
"""

from __future__ import annotations

import re
from xml.sax.saxutils import escape as _xml_escape

__all__ = [
    "MathParseError",
    "latex_to_markup",
    "latex_to_omml",
    "latex_to_text",
    "math_rows",
    "mathtext_source",
    "parse_math",
    "split_label",
]


class MathParseError(ValueError):
    """The LaTeX math uses a construct outside the supported subset."""


# fmt: off
_SYMBOLS = {
    # Greek
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς",
    "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    # Relations and operators
    "cdot": "·", "times": "×", "div": "÷", "pm": "±", "mp": "∓", "leq": "≤", "le": "≤",
    "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "sim": "∼",
    "simeq": "≃", "cong": "≅", "equiv": "≡", "propto": "∝", "ll": "≪", "gg": "≫",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "Leftarrow": "⇐", "leftrightarrow": "↔", "Leftrightarrow": "⇔", "mapsto": "↦",
    "forall": "∀", "exists": "∃", "partial": "∂", "nabla": "∇", "infty": "∞",
    "circ": "∘", "degree": "°", "prime": "′", "ast": "∗", "star": "⋆", "perp": "⊥",
    "parallel": "∥", "angle": "∠", "ldots": "…", "cdots": "⋯", "dots": "…",
    "vdots": "⋮", "ddots": "⋱", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊",
    "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "vert": "|", "Vert": "‖", "mid": "|",
    "hbar": "ℏ", "ell": "ℓ", "Re": "ℜ", "Im": "ℑ", "emptyset": "∅", "neg": "¬",
    "land": "∧", "lor": "∨", "wedge": "∧", "vee": "∨", "oplus": "⊕", "otimes": "⊗",
    "bullet": "•", "dagger": "†", "checkmark": "✓",
}
_NARY = {"sum": "∑", "prod": "∏", "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮",
         "bigcup": "⋃", "bigcap": "⋂"}
_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh",
    "cosh", "tanh", "coth", "ln", "log", "lg", "exp", "max", "min", "sup", "inf",
    "lim", "limsup", "liminf", "det", "dim", "arg", "deg", "gcd", "Pr", "ker", "mod",
}
_ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "tilde": "\u0303", "widetilde": "\u0303",
            "dot": "\u0307", "ddot": "\u0308", "vec": "\u20d7", "check": "\u030c",
            "breve": "\u0306", "acute": "\u0301", "grave": "\u0300", "bar": "\u0305"}
_SPACES = {",": "\u2009", ";": "\u2005", ":": "\u2005", "!": "", " ": " ",
           "quad": "\u2003", "qquad": "\u2003\u2003", "enspace": "\u2002"}
_IGNORED = {"displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "big", "Big",
            "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "nonumber",
            "notag"}
_UPRIGHT_TEXT = {"text", "textrm", "mathrm", "operatorname", "mbox", "textnormal", "rm"}
_STYLE_ARG = {"mathbf": "b", "boldsymbol": "b", "bm": "b", "textbf": "b", "mathit": "i",
              "textit": "i", "mathsf": "p", "mathtt": "p", "mathcal": "p", "mathbb": "p",
              "mathfrak": "p"}
# fmt: on
_DELIMS = {
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    "|": "|",
    ".": "",
    "\\{": "{",
    "\\}": "}",
    "\\langle": "⟨",
    "\\rangle": "⟩",
    "\\|": "‖",
    "\\vert": "|",
    "\\Vert": "‖",
    "\\lfloor": "⌊",
    "\\rfloor": "⌋",
    "\\lceil": "⌈",
    "\\rceil": "⌉",
}
_BINARY = set("=+−<>≤≥≈≠±∓×÷·∼≃≅≡∝≪≫∈∉⊂⊆→←⇒⇐↔⇔↦")

_ROW_ENVS = {"aligned", "align", "gathered", "gather", "split", "multline", "eqnarray", "alignat"}
_TOKEN_RE = re.compile(r"\\[a-zA-Z]+\*?|\\.|\s+|.", re.DOTALL)
_LABEL_RE = re.compile(r"\\label\s*\{([^{}]*)\}")
_TAG_RE = re.compile(r"\\(?:nonumber|notag)\b")


def split_label(latex: str) -> tuple[str, str | None]:
    """Remove a ``\\label{...}`` from equation source; return ``(latex, label)``."""
    match = _LABEL_RE.search(latex or "")
    if not match:
        return latex or "", None
    return (latex[: match.start()] + latex[match.end() :]).strip(), match.group(1).strip()


# ---------------------------------------------------------------------------
# Parser -> tree of tuples
#   ("row", [nodes])            ("chr", text, kind)  kind: var|num|op|text|b|bi|space
#   ("frac", num, den)          ("sqrt", degree|None, body)
#   ("script", base, sub, sup)  ("delim", open, close, body)
#   ("nary", symbol, sub, sup)  ("acc", combining_char, body)   ("bar", body)
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, latex: str):
        self.tokens = [t for t in _TOKEN_RE.findall(latex)]
        self.pos = 0

    def peek(self, skip_space: bool = True):
        pos = self.pos
        while skip_space and pos < len(self.tokens) and self.tokens[pos].isspace():
            pos += 1
        return self.tokens[pos] if pos < len(self.tokens) else None

    def next(self, skip_space: bool = True):
        while skip_space and self.pos < len(self.tokens) and self.tokens[self.pos].isspace():
            self.pos += 1
        if self.pos >= len(self.tokens):
            raise MathParseError("unexpected end of equation")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        row = self.row(stop=())
        if self.peek() is not None:
            raise MathParseError(f"unexpected {self.peek()!r}")
        return row

    def row(self, stop) -> tuple:
        nodes = []
        while True:
            tok = self.peek()
            if tok is None or tok in stop:
                return ("row", nodes)
            if tok == "}":
                raise MathParseError("unbalanced '}'")
            nodes.extend(self.atom_with_scripts())

    def group(self) -> tuple:
        """A ``{...}`` group or a single token (argument of \\frac, ^, ...)."""
        tok = self.peek()
        if tok == "{":
            self.next()
            row = self.row(stop=("}",))
            self.next()  # "}"
            return row
        nodes = self.atom()
        return nodes[0] if len(nodes) == 1 else ("row", nodes)

    def raw_group(self) -> str:
        """Literal text of a ``{...}`` argument (for \\text)."""
        if self.next() != "{":
            raise MathParseError("expected '{'")
        depth, out = 1, []
        while True:
            tok = self.next(skip_space=False)
            if tok == "{":
                depth += 1
            elif tok == "}":
                depth -= 1
                if depth == 0:
                    return "".join(out)
            out.append(tok)

    def atom_with_scripts(self) -> list:
        nodes = self.atom()
        if not nodes:
            return nodes
        base = nodes[-1]
        sub = sup = None
        while self.peek() in ("^", "_", "'"):
            tok = self.next()
            if tok == "'":
                prime = ("chr", "′", "op")
                sup = prime if sup is None else ("row", [sup, prime])
                continue
            arg = self.group()
            if tok == "^":
                if sup is not None and sup[1] != "′":
                    raise MathParseError("double superscript")
                sup = arg if sup is None else ("row", [sup, arg])
            else:
                if sub is not None:
                    raise MathParseError("double subscript")
                sub = arg
        if sub is None and sup is None:
            return nodes
        if base[0] == "nary":
            return nodes[:-1] + [("nary", base[1], sub, sup)]
        return nodes[:-1] + [("script", base, sub, sup)]

    def atom(self) -> list:
        tok = self.next()
        if tok in ("^", "_"):
            # A script without a base (e.g. "^{2}H"): attach to an empty base.
            self.pos -= 1
            return [("row", [])]
        if tok == "{":
            row = self.row(stop=("}",))
            self.next()
            return [row]
        if tok == "&" or tok == "\\\\":
            raise MathParseError("alignment / line breaks are not supported inline")
        if tok == "'":
            return [("chr", "′", "op")]
        if tok.startswith("\\"):
            return self.command(tok)
        if tok.isdigit() or tok == ".":
            return [("chr", tok, "num")]
        if tok.isalpha():
            return [("chr", tok, "var")]
        if tok == "-":
            return [("chr", "−", "op")]
        if tok == "~":
            return [("chr", " ", "space")]
        return [("chr", tok, "op")]

    def command(self, tok: str) -> list:
        name = tok[1:]
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            return [("frac", self.group(), self.group())]
        if name == "binom":
            num, den = self.group(), self.group()
            return [("delim", "(", ")", ("frac", num, den, "nobar"))]
        if name == "sqrt":
            degree = None
            if self.peek() == "[":
                self.next()
                degree = self.row(stop=("]",))
                self.next()
            return [("sqrt", degree, self.group())]
        if name == "left":
            opening = self.delimiter()
            body = self.row(stop=("\\right",))
            if self.peek() != "\\right":
                raise MathParseError("\\left without \\right")
            self.next()
            closing = self.delimiter()
            return [("delim", opening, closing, body)]
        if name == "right":
            raise MathParseError("\\right without \\left")
        if name in _UPRIGHT_TEXT:
            if name == "operatorname" and self.peek() == "*":
                self.next()
            return [("chr", self.raw_group(), "text")]
        if name in _STYLE_ARG:
            style = _STYLE_ARG[name]
            return [_restyle(self.group(), style)]
        if name in _ACCENTS:
            return [("acc", _ACCENTS[name], self.group())]
        if name in ("overline", "underline"):
            return [("bar", self.group(), "top" if name == "overline" else "bot")]
        if name in _NARY:
            return [("nary", _NARY[name], None, None)]
        if name in _FUNCTIONS:
            return [("chr", name, "text"), ("chr", "\u2009", "space")]
        if name in _SYMBOLS:
            char = _SYMBOLS[name]
            kind = "var" if char.isalpha() and len(char) == 1 and name[0].islower() else "op"
            if char.isalpha() and name[0].isupper():
                kind = "text"  # upright capital Greek (ISO 80000-2)
            return [("chr", char, kind)]
        if name in _SPACES:
            return [("chr", _SPACES[name], "space")] if _SPACES[name] else []
        if name in _IGNORED:
            return []
        if len(name) == 1 and not name.isalpha():  # \{ \} \% \$ \& \# \_ \|
            return [("chr", "‖" if name == "|" else name, "op")]
        if name == "label":
            self.raw_group()
            return []
        if name == "begin":
            return [self.environment()]
        raise MathParseError(f"unsupported command \\{name}")

    def environment(self):
        """aligned/align/gathered/split/multline (rows) and cases."""
        env = self.raw_group().strip()
        base = env.rstrip("*")
        if base not in _ROW_ENVS and base != "cases":
            raise MathParseError(f"unsupported environment {env}")
        rows, current = [], []
        while True:
            current.extend(self.row(stop=("\\\\", "&", "\\end"))[1])
            tok = self.next()
            if tok == "&":
                if base == "cases":
                    current.append(("chr", "\u2003", "space"))
                continue
            if current:
                rows.append(("row", current))
            current = []
            if tok == "\\end":
                if self.raw_group().strip() != env:
                    raise MathParseError(f"\\begin{{{env}}} closed by another environment")
                break
        if base == "cases":
            return ("delim", "{", "", ("rows", rows))
        return ("rows", rows)

    def delimiter(self) -> str:
        tok = self.next()
        if tok in _DELIMS:
            return _DELIMS[tok]
        raise MathParseError(f"unsupported delimiter {tok!r}")


def _restyle(node, style: str):
    """Apply \\mathbf-like styles to the characters of *node*."""
    if node[0] == "chr":
        _, text, kind = node
        if kind == "space":
            return node
        if style == "p":
            return ("chr", text, "text")
        if style == "i":
            return ("chr", text, "var")
        return ("chr", text, "bi" if kind == "var" and not text.isascii() else "b")
    if node[0] == "row":
        return ("row", [_restyle(n, style) for n in node[1]])
    return node


def parse_math(latex: str):
    """Parse LaTeX math (without delimiters) into a tree; raises :class:`MathParseError`."""
    latex, _label = split_label(_TAG_RE.sub("", latex or ""))
    return _Parser(latex).parse()


# ---------------------------------------------------------------------------
# OMML
# ---------------------------------------------------------------------------

_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _omml_run(text: str, kind: str) -> str:
    sty = {"text": "p", "num": "p", "op": "p", "space": "p", "b": "b", "bi": "bi"}.get(kind)
    rpr = f'<m:rPr><m:sty m:val="{sty}"/></m:rPr>' if sty and kind in ("text", "b", "bi") else ""
    wrpr = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
    return f'<m:r>{rpr}{wrpr}<m:t xml:space="preserve">{_xml_escape(text)}</m:t></m:r>'


def _omml(node) -> str:
    kind = node[0]
    if kind == "row":
        out, nodes, i = [], node[1], 0
        while i < len(nodes):
            child = nodes[i]
            if child[0] == "nary":
                operand = nodes[i + 1] if i + 1 < len(nodes) else ("row", [])
                out.append(_omml_nary(child, operand))
                i += 2
                continue
            out.append(_omml(child))
            i += 1
        return "".join(out)
    if kind == "chr":
        return _omml_run(node[1], node[2])
    if kind == "frac":
        fpr = '<m:fPr><m:type m:val="noBar"/></m:fPr>' if len(node) > 3 else ""
        return f"<m:f>{fpr}<m:num>{_omml(node[1])}</m:num><m:den>{_omml(node[2])}</m:den></m:f>"
    if kind == "sqrt":
        if node[1] is None:
            return (
                '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>'
                f"<m:e>{_omml(node[2])}</m:e></m:rad>"
            )
        return f"<m:rad><m:deg>{_omml(node[1])}</m:deg><m:e>{_omml(node[2])}</m:e></m:rad>"
    if kind == "script":
        _, base, sub, sup = node
        e = f"<m:e>{_omml(base)}</m:e>"
        if sub is not None and sup is not None:
            scripts = f"<m:sub>{_omml(sub)}</m:sub><m:sup>{_omml(sup)}</m:sup>"
            return f"<m:sSubSup>{e}{scripts}</m:sSubSup>"
        if sub is not None:
            return f"<m:sSub>{e}<m:sub>{_omml(sub)}</m:sub></m:sSub>"
        return f"<m:sSup>{e}<m:sup>{_omml(sup)}</m:sup></m:sSup>"
    if kind == "delim":
        _, opening, closing, body = node
        dpr = (
            f'<m:dPr><m:begChr m:val="{_xml_escape(opening, {chr(34): "&quot;"})}"/>'
            f'<m:endChr m:val="{_xml_escape(closing, {chr(34): "&quot;"})}"/></m:dPr>'
        )
        return f"<m:d>{dpr}<m:e>{_omml(body)}</m:e></m:d>"
    if kind == "nary":
        return _omml_nary(node, ("row", []))
    if kind == "acc":
        return (
            f'<m:acc><m:accPr><m:chr m:val="{node[1]}"/></m:accPr>'
            f"<m:e>{_omml(node[2])}</m:e></m:acc>"
        )
    if kind == "bar":
        return (
            f'<m:bar><m:barPr><m:pos m:val="{node[2]}"/></m:barPr>'
            f"<m:e>{_omml(node[1])}</m:e></m:bar>"
        )
    if kind == "rows":
        return "<m:eqArr>" + "".join(f"<m:e>{_omml(r)}</m:e>" for r in node[1]) + "</m:eqArr>"
    raise MathParseError(f"cannot emit {kind}")  # pragma: no cover


def _omml_nary(node, operand) -> str:
    _, symbol, sub, sup = node
    loc = "subSup" if symbol in "∫∬∭∮" else "undOvr"
    pr = f'<m:chr m:val="{symbol}"/><m:limLoc m:val="{loc}"/>'
    if sub is None:
        pr += '<m:subHide m:val="1"/>'
    if sup is None:
        pr += '<m:supHide m:val="1"/>'
    sub_xml = _omml(sub) if sub is not None else ""
    sup_xml = _omml(sup) if sup is not None else ""
    return (
        f"<m:nary><m:naryPr>{pr}</m:naryPr><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup>"
        f"<m:e>{_omml(operand)}</m:e></m:nary>"
    )


def latex_to_omml(latex: str, display: bool = False) -> str:
    """OMML XML (a string) for LaTeX math; raises :class:`MathParseError`.

    Returns an ``<m:oMath>`` element, wrapped in ``<m:oMathPara>`` when
    *display* is true.  Namespaces are declared on the root element, so the
    string can be parsed with ``docx.oxml.parse_xml``.
    """
    body = _omml(parse_math(latex))
    ns = f'xmlns:m="{_M}" xmlns:w="{_W}"'
    if display:
        return f"<m:oMathPara {ns}><m:oMath>{body}</m:oMath></m:oMathPara>"
    return f"<m:oMath {ns}>{body}</m:oMath>"


# ---------------------------------------------------------------------------
# reportlab paragraph markup (inline math in PDF text)
# ---------------------------------------------------------------------------


def _is_simple(node) -> bool:
    """True when *node* needs no parentheses as a fraction part ("a", "0.57", "x_i")."""
    if node[0] == "chr":
        return node[2] != "op" or node[1] not in _BINARY
    if node[0] == "row":
        nodes = node[1]
        if len(nodes) <= 1:
            return not nodes or _is_simple(nodes[0])
        return all(n[0] == "chr" and n[2] == "num" for n in nodes)
    return node[0] in ("script", "delim", "acc", "bar")


def _markup(node) -> str:
    kind = node[0]
    if kind == "row":
        out, previous = [], None
        for child in node[1]:
            unary = (
                child[0] == "chr"
                and child[1] in "−+±∓"
                and (previous is None or (previous[0] == "chr" and previous[2] in ("op", "space")))
                and (previous is None or previous[1] not in ")]}|")
            )
            out.append(_xml_escape(child[1]) if unary else _markup(child))
            previous = child
        return "".join(out)
    if kind == "chr":
        _, text, style = node
        text_x = _xml_escape(text)
        if style == "var":
            return f"<i>{text_x}</i>"
        if style == "b":
            return f"<b>{text_x}</b>"
        if style == "bi":
            return f"<b><i>{text_x}</i></b>"
        if style == "op" and text in _BINARY:
            return f" {text_x} "
        return text_x
    if kind == "frac":
        num, den = _markup(node[1]), _markup(node[2])
        num = num if _is_simple(node[1]) else f"({num})"
        den = den if _is_simple(node[2]) else f"({den})"
        return f"{num}/{den}"
    if kind == "sqrt":
        body = _markup(node[2])
        body = body if _is_simple(node[2]) else f"({body})"
        degree = f"<super>{_markup(node[1])}</super>" if node[1] is not None else ""
        return f"{degree}√{body}"
    if kind == "script":
        _, base, sub, sup = node
        out = _markup(base)
        if sub is not None:
            out += f"<sub>{_markup(sub).strip()}</sub>"
        if sup is not None:
            out += f"<super>{_markup(sup).strip()}</super>"
        return out
    if kind == "delim":
        return f"{_xml_escape(node[1])}{_markup(node[3])}{_xml_escape(node[2])}"
    if kind == "nary":
        out = node[1]
        if node[2] is not None:
            out += f"<sub>{_markup(node[2]).strip()}</sub>"
        if node[3] is not None:
            out += f"<super>{_markup(node[3]).strip()}</super>"
        return out
    if kind == "acc":
        return _markup(node[2]) + node[1]
    if kind == "bar":
        return _markup(node[1]) + ("\u0305" if node[2] == "top" else "\u0332")
    if kind == "rows":
        return "; ".join(_markup(r).strip() for r in node[1])
    raise MathParseError(f"cannot emit {kind}")  # pragma: no cover


def latex_to_markup(latex: str) -> str:
    """reportlab ``Paragraph`` markup for LaTeX math; raises :class:`MathParseError`."""
    return re.sub(r" {2,}", " ", _markup(parse_math(latex))).strip()


# ---------------------------------------------------------------------------
# matplotlib mathtext
# ---------------------------------------------------------------------------

_MATHTEXT_REPLACEMENTS = (
    (re.compile(r"\\[dtc]frac(?![a-zA-Z])"), r"\\frac"),
    (re.compile(r"\\(?:textrm|mbox|textnormal)(?![a-zA-Z])"), r"\\text"),
    (re.compile(r"\\(?:boldsymbol|bm|textbf)(?![a-zA-Z])"), r"\\mathbf"),
    (re.compile(r"\\textit(?![a-zA-Z])"), r"\\mathit"),
    (re.compile(r"\\(?:nonumber|notag|displaystyle|textstyle)(?![a-zA-Z])"), ""),
    (re.compile(r"\\(?:bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big|bigg|Bigg)(?![a-zA-Z])"), ""),
    (re.compile(r"\\le(?![a-zA-Z])"), r"\\leq"),
    (re.compile(r"\\ge(?![a-zA-Z])"), r"\\geq"),
)


_ROWS_ENV_RE = re.compile(r"^\s*\\begin\{(\w+\*?)\}(.*)\\end\{\1\}\s*$", re.DOTALL)


def math_rows(latex: str) -> list[str]:
    """Lines of a multi-line display equation (aligned/gathered/split/...).

    Alignment ``&`` markers are dropped; a single-line equation returns
    ``[latex]``.  Used to render each line with matplotlib mathtext, which has
    no multi-line environments.
    """
    latex, _label = split_label(latex or "")
    match = _ROWS_ENV_RE.match(latex)
    if not match or match.group(1).rstrip("*") not in _ROW_ENVS:
        return [latex.strip()]
    rows = [r.replace("&", " ").strip() for r in re.split(r"\\\\", match.group(2))]
    return [r for r in rows if r]


def latex_to_text(latex: str) -> str:
    """Readable Unicode text of LaTeX math (last-resort fallback)."""
    try:
        return (
            re.sub(r"<[^>]+>", "", latex_to_markup(latex))
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
        )
    except MathParseError:
        from utils.equation_utils import _latex_to_readable

        latex, _label = split_label(latex or "")
        latex = re.sub(r"\\(?:begin|end)\{[^{}]*\}", " ", latex)
        latex = re.sub(r"\\\\", "; ", latex).replace("&", " ")
        return _latex_to_readable(latex)


def mathtext_source(latex: str, display: bool = True) -> str:
    """LaTeX math adapted to matplotlib mathtext (labels and unsupported spellings removed).

    With *display*, fractions are typeset in display size (``\\dfrac``), as
    LaTeX does in a displayed equation.
    """
    latex, _label = split_label(latex or "")
    for pattern, repl in _MATHTEXT_REPLACEMENTS:
        latex = pattern.sub(repl, latex)
    if display:
        latex = re.sub(r"\\frac(?![a-zA-Z])", r"\\dfrac", latex)
    return latex.strip()
