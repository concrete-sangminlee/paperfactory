"""Equation rendering utilities for Word and PDF output.

Supports inline LaTeX-style equations in paper content by converting
them to appropriate format for each output type.

Recognised delimiters: display ``$$...$$`` and ``\\[...\\]``; inline ``$...$``
and ``\\(...\\)``.  An escaped dollar (``\\$5``) is a literal dollar sign, never a
delimiter.  Following Pandoc, an inline ``$`` must not be followed by a space
when opening, nor preceded by a space or followed by a digit when closing, so
"costs $5 and $10" contains no equation.  The display environments
``equation``, ``align``, ``gather``, ``multline`` and ``eqnarray`` count as
display equations (:func:`normalize_environments`).
"""

import os
import re
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

from utils.math_render import (
    DELIMITERS,
    MATRIX_DELIMS,
    ROW_SPACING_RE,
    TAG_RE,
    split_cells,
)
from utils.paper_io import OUTPUTS_ROOT

DISPLAY_EQ_PATTERN = re.compile(
    r"(?<!\\)\$\$((?:[^$\\]|\\.)+?)\$\$|(?<!\\)\\\[(.+?)\\\]", re.DOTALL
)
INLINE_EQ_PATTERN = re.compile(
    r"(?<![\\$])\$(?![\s$])((?:[^$\\]|\\.)*?(?:[^$\s\\]|\\.))\$(?![$\d])"
    r"|(?<!\\)\\\((.+?)\\\)",
    re.DOTALL,
)
_NUMBERED_DISPLAY_PATTERN = re.compile(
    rf"(?:{DISPLAY_EQ_PATTERN.pattern})(?:[ \t]*\(\d{{1,3}}\))?", re.DOTALL
)

_ENV_WRAPPERS = {
    "equation": None,
    "align": "aligned",
    "eqnarray": "aligned",
    "gather": "gathered",
    "multline": "gathered",
}
_DISPLAY_OR_ENV_PATTERN = re.compile(
    rf"{DISPLAY_EQ_PATTERN.pattern}"
    rf"|\\begin\{{(?P<env>(?P<base>{'|'.join(_ENV_WRAPPERS)})\*?)\}}(?P<body>.*?)\\end\{{(?P=env)\}}",
    re.DOTALL,
)


def _display_sources(match: re.Match) -> list:
    """LaTeX of the display equation(s) in a ``_DISPLAY_OR_ENV_PATTERN`` match.

    An environment with several ``\\label`` rows gives one equation per label,
    because each row has a number of its own.
    """
    if match.group("env") is None:
        return [_match_latex(match).strip()]
    body = TAG_RE.sub("", match.group("body")).strip()
    wrapper = _ENV_WRAPPERS[match.group("base")]
    if wrapper is None:
        return [body]
    body = ROW_SPACING_RE.sub(r"\\\\", body)
    groups = [[]]
    for cells in split_cells(re.sub(r"&\s*(=|\\\w+)\s*&", r"&\1 ", body)):
        labelled = any("\\label" in cell for row in groups[-1] for cell in row)
        if labelled and any("\\label" in cell for cell in cells):
            groups.append([])
        groups[-1].append(cells)
    return [
        "".join(rows[0]).strip()
        if len(rows) == 1
        else f"\\begin{{{wrapper}}} "
        + r" \\ ".join("&".join(cells).strip() for cells in rows)
        + f" \\end{{{wrapper}}}"
        for rows in groups
    ]


def normalize_environments(text: str) -> str:
    """Rewrite ``\\begin{equation}``, ``align``, ... in *text* as ``\\[...\\]`` equations."""
    if "\\begin{" not in text:
        return text
    return _DISPLAY_OR_ENV_PATTERN.sub(
        lambda m: (
            m.group()
            if m.group("env") is None
            else "\n".join(f"\\[ {latex} \\]" for latex in _display_sources(m))
        ),
        text,
    )


def _match_latex(match: re.Match) -> str:
    """LaTeX source of a DISPLAY/INLINE pattern match (whichever group matched)."""
    latex = match.group(1)
    return latex if latex is not None else (match.group(2) or "")


def _strip_delimiters(latex_str: str) -> str:
    latex = str(latex_str or "").strip()
    for opening, closing in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if len(latex) >= len(opening) + len(closing) and (
            latex.startswith(opening) and latex.endswith(closing)
        ):
            return latex[len(opening) : len(latex) - len(closing)].strip()
    return latex


def render_equation_image(
    latex_str: str, fontsize: int = 14, dpi: int = 300, fontset: str = None
) -> bytes:
    """Render a LaTeX equation string to PNG image bytes.

    Parameters
    ----------
    latex_str : str
        LaTeX math expression (surrounding ``$``/``$$``/``\\[ \\]`` delimiters
        are tolerated and removed).
    fontsize : int
        Font size for rendering.
    dpi : int
        Image resolution.
    fontset : str, optional
        matplotlib ``mathtext.fontset`` to use (e.g. ``"stix"``, Times-like;
        default: the current rcParams setting).

    Returns
    -------
    bytes
        PNG image data.

    Raises
    ------
    ValueError
        If the expression is empty or cannot be parsed by matplotlib mathtext.
    """
    latex = _strip_delimiters(latex_str)
    if not latex:
        raise ValueError("Cannot render an empty equation")
    if fontset:
        with matplotlib.rc_context({"mathtext.fontset": fontset}):
            return render_equation_image(latex, fontsize, dpi)
    if _LAYOUT_RE.search(latex):
        return _render_box(_layout_box(latex, fontsize), dpi)

    fig = Figure(figsize=(0.01, 0.01), layout="none")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.axis("off")
    text = ax.text(
        0,
        0,
        f"${latex}$",
        fontsize=fontsize,
        transform=ax.transAxes,
        verticalalignment="center",
        horizontalalignment="left",
    )

    renderer = fig.canvas.get_renderer()
    bbox = text.get_window_extent(renderer)

    fig.set_size_inches(bbox.width / fig.dpi + 0.1, bbox.height / fig.dpi + 0.1)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02, transparent=True)
    return buf.getvalue()


_LAYOUT_RE = re.compile(r"\\begin\{|\\(?:under|over)brace(?![a-zA-Z])")
_LEFT_RE = re.compile(r"\\left\s*(\\[a-zA-Z]+|\\.|.)\s*$")
_RIGHT_RE = re.compile(r"^\s*\\right\s*(\\[a-zA-Z]+|\\.|.)")
_SCRIPT_RE = re.compile(r"^\s*([\^_])\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\\[a-zA-Z]+|[^\\\s])")
_LAYOUT_TOKEN_RE = re.compile(
    r"\\begin\{(?P<env>\w+\*?)\}|\\(?P<brace>under|over)brace(?![a-zA-Z])\s*(?=\{)|\\[a-zA-Z]+|\\.|.",
    re.DOTALL,
)
_FENCES = {
    "(": [(1, 1), (0.45, 0.88), (0.15, 0.7), (0.05, 0.5), (0.15, 0.3), (0.45, 0.12), (1, 0)],
    "[": [(1, 1), (0, 1), (0, 0), (1, 0)],
    "{": [(1, 1), (0.65, 0.98), (0.5, 0.9), (0.5, 0.58), (0.35, 0.52), (0, 0.5),
          (0.35, 0.48), (0.5, 0.42), (0.5, 0.1), (0.65, 0.02), (1, 0)],
    "|": [(0.5, 1), (0.5, 0)],
    "⌊": [(0, 1), (0, 0), (1, 0)],
    "⌈": [(1, 1), (0, 1), (0, 0)],
    "⟨": [(1, 1), (0, 0.5), (1, 0)],
}  # fmt: skip
_CLOSING_FENCES = {")": "(", "]": "[", "}": "{", "⌋": "⌊", "⌉": "⌈", "⟩": "⟨"}
_measuring_renderer = None


class _Box:
    """Typeset material: size around the baseline (points) and what to draw where."""

    def __init__(self, width=0.0, up=0.0, down=0.0):
        self.width, self.up, self.down = width, up, down
        self.texts: list = []
        self.lines: list = []

    def place(self, other, x: float, y: float = 0.0) -> None:
        """Draw *other* with its origin at (x, y) and grow to contain it."""
        self.texts += [(tx + x, ty + y, tex, size) for tx, ty, tex, size in other.texts]
        self.lines += [[(px + x, py + y) for px, py in line] for line in other.lines]
        self.width = max(self.width, x + other.width)
        self.up = max(self.up, other.up + y)
        self.down = max(self.down, other.down - y)


def _text_box(latex: str, size: float) -> _Box:
    """A mathtext fragment without matrices or braces."""
    global _measuring_renderer
    latex = latex.strip()
    if not latex:
        return _Box()
    if _measuring_renderer is None:
        from matplotlib.backends.backend_agg import RendererAgg

        _measuring_renderer = RendererAgg(10, 10, 720)
    width, height, descent = _measuring_renderer.get_text_width_height_descent(
        f"${latex}$", FontProperties(size=size), ismath=True
    )
    box = _Box(width / 10, (height - descent) / 10, descent / 10)
    box.texts.append((0.0, 0.0, latex, size))
    return box


def _fenced(body: _Box, opening: str, closing: str, size: float) -> _Box:
    """*body* between delimiters of its own height."""
    out, x = _Box(), 0.0
    height = body.up + body.down

    def fence(char: str) -> None:
        nonlocal x
        for one in "||" if char == "‖" else char:
            shape = _FENCES.get(_CLOSING_FENCES.get(one, one))
            if shape is None:
                raise ValueError(f"Cannot draw delimiter {char!r}")
            width = size * 0.35
            bar = _Box(width, body.up, body.down)
            bar.lines.append(
                [
                    ((1 - px if one in _CLOSING_FENCES else px) * width, py * height - body.down)
                    for px, py in shape
                ]
            )
            out.place(bar, x)
            x += width

    fence(opening)
    out.place(body, x + size * 0.15)
    x += body.width + size * 0.3
    fence(closing)
    return out


def _grid_box(rows: list, size: float, left: bool) -> _Box:
    """Cells in columns (centered, or *left*-aligned) around the math axis."""
    grid = [[_layout_box(cell.replace(r"\dfrac", r"\frac"), size) for cell in row] for row in rows]
    widths = [max(row[j].width for row in grid if j < len(row)) for j in range(max(map(len, grid)))]
    ups = [max(size * 0.7, *(cell.up for cell in row)) for row in grid]
    downs = [max(size * 0.25, *(cell.down for cell in row)) for row in grid]
    gap = size * 0.35
    height = sum(ups) + sum(downs) + gap * (len(grid) - 1)
    top = height / 2 + size * 0.25
    out = _Box(0.0, top, height - top)
    y = top
    for row, up, down in zip(grid, ups, downs, strict=True):
        y -= up
        x = 0.0
        for cell, width in zip(row, widths, strict=False):
            out.place(cell, x if left else x + (width - cell.width) / 2, y)
            x += width + size
        y -= down + gap
    return out


def _brace_box(kind: str, body: _Box, label: _Box, size: float) -> _Box:
    """Horizontal brace below or above *body* with its *label*."""
    out = _Box()
    width, depth = max(body.width, label.width), size * 0.35
    out.place(body, (width - body.width) / 2)
    sign = -1 if kind == "under" else 1
    edge = -body.down - size * 0.1 if kind == "under" else body.up + size * 0.1
    left = (width - body.width) / 2
    out.lines.append(
        [(left + py * body.width, edge + sign * (1 - px) * depth) for px, py in _FENCES["{"]]
    )
    tip = edge + sign * (depth + size * 0.1)
    out.up, out.down = max(out.up, tip), max(out.down, -tip)
    out.place(label, (width - label.width) / 2, tip - label.up if sign < 0 else tip + label.down)
    return out


def _closing_index(latex: str, start: int, env: str = None) -> int:
    """Index of the ``}`` or ``\\end{env}`` that closes the group opened before *start*."""
    pattern = rf"\\(begin|end)\{{{re.escape(env)}\}}" if env else r"\\.|([{}])"
    depth = 1
    for match in re.compile(pattern, re.DOTALL).finditer(latex, start):
        if match.group(1):
            depth += 1 if match.group(1) in ("begin", "{") else -1
            if depth == 0:
                return match.start()
    raise ValueError(f"Unbalanced equation: {latex}")


def _take_scripts(rest: str) -> tuple:
    """``({"^": ..., "_": ...}, remaining source)`` of scripts at the start of *rest*."""
    scripts = {}
    while match := _SCRIPT_RE.match(rest):
        arg = match.group(2)
        scripts[match.group(1)] = arg[1:-1] if arg.startswith("{") else arg
        rest = rest[match.end() :]
    return scripts, rest


def _layout_box(latex: str, size: float) -> _Box:
    """Lay out math that contains matrices, ``cases`` or horizontal braces.

    mathtext has none of these, so they are composed from mathtext fragments
    and drawn delimiters.  Raises ``ValueError`` when one of them is nested in a
    construct that only mathtext can typeset (a fraction, a root).
    """
    out = _Box()
    rest = latex
    while True:
        found = next(
            (m for m in _LAYOUT_TOKEN_RE.finditer(rest) if m.group("env") or m.group("brace")),
            None,
        )
        before = rest[: found.start()] if found else rest
        if out.width and before.lstrip()[:1] in ("+", "-"):
            before = r"\," + before
        opening = _LEFT_RE.search(before) if found and found.group("env") else None
        fragment = _text_box(before[: opening.start()] if opening else before, size)
        out.place(fragment, out.width)
        if not found:
            return out
        if found.group("brace"):
            end = _closing_index(rest, found.end() + 1)
            body = _layout_box(rest[found.end() + 1 : end], size)
            scripts, rest = _take_scripts(rest[end + 1 :])
            label = _text_box(scripts.get("_") or scripts.get("^") or "", size * 0.7)
            out.place(_brace_box(found.group("brace"), body, label, size), out.width + size * 0.1)
            continue
        env = found.group("env")
        end = _closing_index(rest, found.end(), env)
        source, rest = rest[found.end() : end], rest[end + len(f"\\end{{{env}}}") :]
        base = env.rstrip("*")
        if base == "array":
            source = source[_closing_index(source, source.index("{") + 1) + 1 :]
        if base != "cases" and base not in MATRIX_DELIMS:
            raise ValueError(f"Unsupported environment {env}")
        grid = _grid_box(split_cells(source), size, left=base == "cases")
        fences = ("{", "") if base == "cases" else MATRIX_DELIMS[base]
        closing = _RIGHT_RE.match(rest)
        if opening and closing:
            fences = tuple(DELIMITERS.get(m.group(1), "?") for m in (opening, closing))
            rest = rest[closing.end() :]
        block = _fenced(grid, *fences, size)
        scripts, rest = _take_scripts(rest)
        width = block.width
        for mark, script in scripts.items():
            box = _text_box(script, size * 0.7)
            block.place(box, width + size * 0.1, block.up - box.up if mark == "^" else -block.down)
        out.place(block, out.width + size * 0.1)


def _render_box(box: _Box, dpi: int) -> bytes:
    """PNG of a laid-out equation."""
    pad = 2.0
    width, height = box.width + 2 * pad, box.up + box.down + 2 * pad
    fig = Figure(figsize=(width / 72, height / 72), layout="none")
    FigureCanvasAgg(fig)
    for x, y, latex, size in box.texts:
        fig.text((x + pad) / width, (y + box.down + pad) / height, f"${latex}$", fontsize=size,
                 va="baseline", ha="left")  # fmt: skip
    for line in box.lines:
        fig.add_artist(
            Line2D(
                [(x + pad) / width for x, _y in line],
                [(y + box.down + pad) / height for _x, y in line],
                color="black",
                linewidth=0.7,
                solid_joinstyle="round",
            )
        )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, transparent=True)
    return buf.getvalue()


def save_equation_image(
    latex_str: str, name: str, output_dir: str = None, fontsize: int = 14, dpi: int = 300
) -> str:
    """Render and save equation as PNG file.

    Returns path to saved image.
    """
    if output_dir is None:
        output_dir = os.path.join(OUTPUTS_ROOT, "figures")

    img_data = render_equation_image(latex_str, fontsize, dpi)
    path = os.path.join(output_dir, f"{name}.png")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(img_data)
    return path


def extract_equations(text: str) -> list:
    """Extract all equations from text.

    Returns list of dicts with 'latex', 'type' (inline/display), 'position',
    'original', sorted by position.
    """
    text = text or ""
    equations = []

    masked = list(text)
    for match in _DISPLAY_OR_ENV_PATTERN.finditer(text):
        for latex in _display_sources(match):
            equations.append(
                {
                    "latex": latex,
                    "type": "display",
                    "position": match.start(),
                    "original": match.group(),
                }
            )
        masked[match.start() : match.end()] = " " * (match.end() - match.start())

    for match in INLINE_EQ_PATTERN.finditer("".join(masked)):
        latex = _match_latex(match).strip()
        if latex:
            equations.append(
                {
                    "latex": latex,
                    "type": "inline",
                    "position": match.start(),
                    "original": text[match.start() : match.end()],
                }
            )

    equations.sort(key=lambda x: x["position"])
    return equations


def number_equations(text: str, start_num: int = 1) -> tuple:
    """Add equation numbers to display equations in text.

    Existing numbers directly after an equation ("$$a=b$$ (3)") are replaced,
    so the function is idempotent and renumbers after edits.  The original
    delimiter style ($$...$$ or \\[...\\]) is preserved.

    Returns (modified_text, equation_count).
    """
    counter = [start_num]

    def replacer(match):
        num = counter[0]
        counter[0] += 1
        if match.group(1) is not None:
            return f"$${match.group(1).strip()}$$ ({num})"
        return f"\\[{match.group(2).strip()}\\] ({num})"

    modified = _NUMBERED_DISPLAY_PATTERN.sub(replacer, text)
    return modified, counter[0] - start_num


def equations_to_text(text: str) -> str:
    """Convert LaTeX equations to plain text representation for non-LaTeX outputs.

    Useful for Word documents where LaTeX rendering is not available.  Escaped
    dollars (``\\$``) outside equations become plain ``$``.
    """

    def display_repl(match):
        readable = _latex_to_readable(_match_latex(match).strip())
        return f"\n    {readable}\n"

    result = DISPLAY_EQ_PATTERN.sub(display_repl, text)

    def inline_repl(match):
        latex = _match_latex(match)
        if latex:
            return _latex_to_readable(latex.strip())
        return match.group()

    result = INLINE_EQ_PATTERN.sub(inline_repl, result)
    return result.replace("\\$", "$")


_COMMANDS = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "cdot": "·",
    "cdots": "⋯",
    "ldots": "…",
    "dots": "…",
    "times": "×",
    "div": "÷",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "sim": "~",
    "simeq": "≃",
    "equiv": "≡",
    "propto": "∝",
    "pm": "±",
    "mp": "∓",
    "infty": "∞",
    "sum": "Σ",
    "prod": "Π",
    "int": "∫",
    "oint": "∮",
    "partial": "∂",
    "nabla": "∇",
    "in": "∈",
    "forall": "∀",
    "exists": "∃",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "leftrightarrow": "↔",
    "Leftrightarrow": "⇔",
    "circ": "∘",
    "degree": "°",
    "prime": "′",
    "quad": " ",
    "qquad": " ",
    "left": "",
    "right": "",
    "big": "",
    "Big": "",
    "bigg": "",
    "Bigg": "",
    "displaystyle": "",
    "limits": "",
    "nolimits": "",
}
_TEXT_COMMANDS = (
    "text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|"
    "boldsymbol|operatorname|mbox"
)
_ACCENTS = {
    "bar": "\u0304",
    "overline": "\u0305",
    "hat": "\u0302",
    "widehat": "\u0302",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "dot": "\u0307",
    "ddot": "\u0308",
    "vec": "\u20d7",
}

_BRACED = r"\{([^{}]*)\}"
_FRAC_RE = re.compile(r"\\[dt]?frac\s*" + _BRACED + r"\s*" + _BRACED)
_SQRT_RE = re.compile(r"\\sqrt\s*(?:\[([^\[\]]*)\])?\s*" + _BRACED)
_TEXT_RE = re.compile(rf"\\(?:{_TEXT_COMMANDS})\s*" + _BRACED)
_ACCENT_RE = re.compile(r"\\(" + "|".join(_ACCENTS) + r")(?![a-zA-Z])\s*(?:" + _BRACED + r"|(\w))")
_SUPERSCRIPT_RE = re.compile(r"\^\s*" + _BRACED)
_SUBSCRIPT_RE = re.compile(r"_\s*" + _BRACED)
_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)")


_ESCAPE_PLACEHOLDERS = {c: chr(0xE000 + i) for i, c in enumerate("{}%$&#_")}
_STRUCTURAL_COMMANDS = frozenset(
    ["frac", "dfrac", "tfrac", "sqrt", *_TEXT_COMMANDS.split("|"), *_ACCENTS]
)


def _resolve_command(match: re.Match) -> str:
    """Map a whole command name (\\cdots is not \\cdot + "s") to readable text.

    Structural commands are left for the brace pass; unknown ones such as
    ``\\sin`` or ``\\log`` keep their name (plus a space before a following letter).
    """
    name = match.group(1)
    if name in _COMMANDS:
        return _COMMANDS[name]
    if name in _STRUCTURAL_COMMANDS:
        return match.group()
    following = match.string[match.end() : match.end() + 1]
    return name + (" " if following.isalpha() or following == "\\" else "")


def _latex_to_readable(latex: str) -> str:
    """Convert common LaTeX math to readable text."""

    def accent(m):
        body = m.group(2) if m.group(2) is not None else m.group(3)
        return body + _ACCENTS[m.group(1)]

    def superscript(m):
        body = m.group(1).strip()
        return f"^{body}" if len(body) <= 1 else f"^({body})"

    def sqrt(m):
        index = (m.group(1) or "").strip()
        return f"{index}√({m.group(2)})"

    result = re.sub(r"\\(?:left|right)\.", "", latex)
    result = _COMMAND_RE.sub(_resolve_command, result)
    for _ in range(50):
        previous = result
        result = _TEXT_RE.sub(r"\1", result)
        result = _ACCENT_RE.sub(accent, result)
        result = _SUPERSCRIPT_RE.sub(superscript, result)
        result = _SUBSCRIPT_RE.sub(r"_\1", result)
        result = _FRAC_RE.sub(r"(\1)/(\2)", result)
        result = _SQRT_RE.sub(sqrt, result)
        if result == previous:
            break

    result = re.sub(r"\\([{}%$&#_])", lambda m: _ESCAPE_PLACEHOLDERS[m.group(1)], result)
    result = re.sub(r"\\[,;:! ]", " ", result)
    result = result.replace("\\\\", " ")
    result = _COMMAND_RE.sub(lambda m: m.group(1), result)
    result = result.replace("{", "").replace("}", "").replace("&", "").replace("~", " ")
    for char, placeholder in _ESCAPE_PLACEHOLDERS.items():
        result = result.replace(placeholder, char)
    return re.sub(r"[ \t]{2,}", " ", result).strip()
